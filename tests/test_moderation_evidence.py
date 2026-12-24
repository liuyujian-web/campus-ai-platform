"""Exact source quotes, offline trigger extraction and retry boundary regression."""
from copy import deepcopy
import json
import unittest
from unittest.mock import Mock, patch

from ml.llm_client import LLMClient, extract_evidence
from ml.moderation_contract import ModerationContractError, locate_moderation_evidence
from ml.moderation_policy import ModerationExecutionError, ModerationPolicy, run_moderation


def decision(quote, label='privacy'):
    return {'label':label,'confidence':.62,'evidence':quote}


def completion(quote, label='privacy'):
    return {'choices':[{'finish_reason':'stop','message':{'content':json.dumps(decision(quote,label))}}]}


class LocationTests(unittest.TestCase):
    def test_offsets_reconstruct_exact_quote_with_unicode_spaces_and_boundaries(self):
        for text,quote,expected in (
            ('手机号在开头','手机号',(0,3)),
            ('😀e\u0301前文\n 手机号\t结尾','\n 手机号\t',(5,11)),
            ('前文手机号','手机号',(2,5)),
            ('字'*2000,'字'*2000,(0,2000)),
            ('<script>引号"\\</script>','引号"\\',(8,12)),
        ):
            value = decision(quote)
            before = deepcopy(value)
            with self.subTest(text=text[:30]):
                start,end = locate_moderation_evidence(text,value)
                self.assertEqual((start,end),expected)
                self.assertEqual(text[start:end],quote)
                self.assertEqual(value,before)

    def test_repeated_and_overlapping_quotes_choose_first_occurrence(self):
        self.assertEqual(locate_moderation_evidence('😀哈哈哈',decision('哈哈')),(1,3))
        self.assertEqual(locate_moderation_evidence('手机号和手机号',decision('手机号')),(0,3))

    def test_normal_has_no_location_even_if_source_contains_rule_words(self):
        self.assertIsNone(locate_moderation_evidence('手机号',decision('','normal')))
        with self.assertRaises(ModerationContractError):
            locate_moderation_evidence('正常内容',decision('正常','normal'))

    def test_no_normalization_fuzzy_matching_stitching_or_silent_quote_repair(self):
        for text,quote in (('é','e\u0301'),('Ａ','A'),('ABC','abc'),('甲 乙','甲乙'),
                           ('甲\n乙','甲乙'),('甲一乙','甲…乙'),('甲，乙','甲,乙'),
                           ('手机号',' 手机号'),('原始文本','private-fabricated-quote')):
            with self.subTest(text=text),self.assertRaisesRegex(ModerationContractError,'^evidence_not_in_text$'):
                locate_moderation_evidence(text,decision(quote))

    def test_invalid_source_fails_before_any_client_call(self):
        for source in ('',' \n',None,True,'字'*2001,'原文\ud800'):
            with self.subTest(kind=type(source).__name__),patch('ml.llm_client._post_json') as post:
                client = LLMClient(backend='local')
                with self.assertRaisesRegex(ModerationContractError,'^invalid_input$'):
                    client.moderate(source)
                self.assertEqual(client.calls,0)
                backend = Mock(backend='local')
                with self.assertRaises(ModerationContractError):
                    run_moderation(backend,source)
                backend.moderate.assert_not_called()
                post.assert_not_called()

    def test_location_still_enforces_the_three_field_contract(self):
        for value in ({},decision(''),decision(' '),{**decision('原文'),'confidence':True},
                      {**decision('原文'),'start':0}):
            with self.subTest(value=value),self.assertRaises(ModerationContractError):
                locate_moderation_evidence('原始原文',value)


class OfflineAndRemoteTests(unittest.TestCase):
    def test_late_triggers_are_returned_instead_of_unrelated_prefix(self):
        for word,label in (('微信','ad'),('代写','ad'),('刷单','ad'),('返利','ad'),('代理','ad'),
                           ('脑子','abuse'),('笑死','abuse'),('滚','abuse'),('丢人','abuse'),('配','abuse'),
                           ('身份证','privacy'),('手机号','privacy'),('住址','privacy'),('钥匙','privacy')):
            text = '中性前文'*30+word+'中性后文'
            with self.subTest(word=word),patch('ml.llm_client._post_json') as post:
                result = LLMClient(backend='mock').moderate(text)
                self.assertEqual(result,decision(word,label))
                self.assertEqual(locate_moderation_evidence(text,result),(120,120+len(word)))
                post.assert_not_called()

    def test_rule_priority_and_first_text_match_are_preserved(self):
        for text,label,quote in (('钥匙和滚和微信','ad','微信'),('代理与微信','ad','代理'),
                                 ('手机号和滚','abuse','滚'),('手机号与住址','privacy','手机号'),
                                 ('图书馆一起自习','normal','')):
            with self.subTest(text=text):
                self.assertEqual(LLMClient(backend='mock').moderate(text),decision(quote,label))

    def test_offline_extractor_does_not_invent_a_prefix_for_unmatched_label(self):
        for label in ('privacy','unknown'):
            with self.assertRaisesRegex(ModerationContractError,'evidence_not_in_text'):
                extract_evidence('中性原文',label)

    def test_remote_literal_quote_is_preserved_without_keyword_semantic_gate(self):
        # Presence is deliberately weaker than whether the label is justified.
        text = '😀 这句话是原文\n并非规则关键词 '
        quote = ' 这句话是原文\n'
        with patch('ml.llm_client._post_json',return_value=completion(quote,'ad')) as post:
            result = LLMClient(backend='local').moderate(text)
        self.assertEqual(result,decision(quote,'ad'))
        self.assertEqual(post.call_args.args[1]['messages'][-1]['content'],text)


class RetryGroundingTests(unittest.TestCase):
    def test_absent_quote_retries_original_source_then_accepts_exact_blocked_quote(self):
        text = '原始手机号不可被模型改写'
        with patch('ml.llm_client._post_json',side_effect=[completion('编造引用'),completion('手机号')]) as post:
            result = run_moderation(LLMClient(backend='local'),text,ModerationPolicy(backoff=0))
        self.assertEqual(result['audit'],decision('手机号'))
        self.assertEqual(result['moderation']['attempts'],2)
        self.assertEqual(result['moderation']['failures'][0]['code'],'evidence_not_in_text')
        for call in post.call_args_list:
            self.assertEqual(call.args[1]['messages'][-1]['content'],text)
            self.assertNotIn('编造引用',json.dumps(call.args[1],ensure_ascii=False))

    def test_replacement_client_cannot_bypass_source_validation_or_leak_quote_in_errors(self):
        backend = Mock(backend='local')
        backend.moderate.return_value=decision('private-fabricated-quote')
        with self.assertRaises(ModerationExecutionError) as error:
            run_moderation(backend,'原始文本',ModerationPolicy(backoff=0))
        self.assertEqual(backend.moderate.call_count,3)
        self.assertEqual(error.exception.status_code,502)
        self.assertEqual([f['code'] for f in error.exception.execution['failures']],['evidence_not_in_text']*3)
        self.assertNotIn('private',str(error.exception)+json.dumps(error.exception.execution))

    def test_direct_mock_invalid_quote_is_not_retried(self):
        backend = Mock(backend='mock')
        backend.moderate.return_value=decision('不存在')
        with self.assertRaises(ModerationExecutionError):
            run_moderation(backend,'原始文本',ModerationPolicy(fallback='mock',backoff=0))
        backend.moderate.assert_called_once()

    def test_explicit_fallback_quote_is_also_independently_validated(self):
        backend = Mock(backend='local')
        backend.moderate.return_value=decision('不存在')
        with patch.object(LLMClient,'moderate',return_value=decision('另一个不存在')), \
                self.assertRaises(ModerationExecutionError) as error:
            run_moderation(backend,'原始文本',ModerationPolicy(max_attempts=1,fallback='mock',backoff=0))
        self.assertEqual(error.exception.execution['fallback_attempts'],1)
        self.assertEqual(error.exception.execution['source'],'none')

    def test_explicit_fallback_late_trigger_stays_review_only(self):
        backend = Mock(backend='local')
        backend.moderate.return_value=decision('不存在')
        text = '中性前文'*30+'手机号'
        result = run_moderation(backend,text,ModerationPolicy(max_attempts=1,fallback='mock',backoff=0))
        self.assertEqual(result['audit'],decision('手机号'))
        self.assertEqual(result['moderation']['source'],'fallback_mock')
        self.assertEqual(result['moderation']['status'],'review_required')


if __name__=='__main__':
    unittest.main()
