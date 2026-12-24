"""Backend preflight, actual loopback HTTP transport and safe diagnostic CLI."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Thread
import unittest
from unittest.mock import patch

from ml.backend_check import check_backend, PROBE_TEXT
from ml.llm_client import LLMClient, PROFILES, MAX_RESPONSE_BYTES
from ml.moderation_contract import ModerationUnavailableError
from ml.moderation_policy import ModerationExecutionError, ModerationPolicy, run_moderation


ROOT = Path(__file__).resolve().parents[1]
ENV = {'LLM_BACKEND':'mock','LLM_BASE_URL':'http://127.0.0.1:8001/v1',
       'LLM_MODEL':'test-model','LLM_API_KEY':'EMPTY'}
NORMAL = {'label':'normal','confidence':.7,'evidence':''}


def envelope(result=None, **choice):
    return json.dumps({'choices':[{'finish_reason':'stop','message':{
        'content':json.dumps(NORMAL if result is None else result)},**choice}]}).encode()


@contextmanager
def endpoint(responses):
    """Real HTTP service on loopback only; no external hosts or real credentials."""
    requests = []
    queue = list(responses)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):
            pass

        def do_POST(self):
            self.respond()

        def do_GET(self):
            self.respond()

        def respond(self):
            body = self.rfile.read(int(self.headers.get('Content-Length','0')))
            requests.append({'path':self.path,'method':self.command,'body':body,'headers':dict(self.headers)})
            status,payload,headers = queue.pop(0) if queue else (500,b'',{})
            self.send_response(status)
            self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(payload)))
            for key,value in headers.items():
                self.send_header(key,value)
            self.end_headers()
            try:
                self.wfile.write(payload)
            except (BrokenPipeError,ConnectionResetError):
                pass

    server = ThreadingHTTPServer(('127.0.0.1',0),Handler)
    thread = Thread(target=server.serve_forever,kwargs={'poll_interval':.01},daemon=True)
    thread.start()
    try:
        with patch.dict(os.environ,{'NO_PROXY':'127.0.0.1,localhost','no_proxy':'127.0.0.1,localhost'}):
            yield f'http://127.0.0.1:{server.server_port}/v1',requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


class ConfigTests(unittest.TestCase):
    def test_profiles_defaults_and_explicit_values_take_priority_over_environment(self):
        for backend,(url,model) in PROFILES.items():
            with self.subTest(backend=backend),patch.dict(os.environ,ENV):
                # None uses environment, including for a named backend.
                client = LLMClient(backend=backend,base_url=url,model=model,api_key='synthetic-key')
                client.validate_config()
                self.assertEqual((client.base_url,client.model),(url,model))
        defaults_env = {key:value for key,value in os.environ.items() if not key.startswith('LLM_')}
        with patch.dict(os.environ,defaults_env,clear=True):
            for backend,(url,model) in PROFILES.items():
                client = LLMClient(backend=backend)
                self.assertEqual((client.base_url,client.model),(url,model))
        with patch.dict(os.environ,ENV):
            client = LLMClient(backend='OLLAMA',base_url='http://localhost:11434/v1/',model='selected',api_key='')
            self.assertEqual((client.backend,client.base_url,client.model,client.api_key),
                             ('ollama','http://localhost:11434/v1','selected',''))
            client.validate_config()

    def test_blank_explicit_and_environment_settings_do_not_silently_select_defaults(self):
        for kwargs in ({'base_url':''},{'model':''},{'model':'  '},{'backend':''}):
            with self.subTest(kwargs=kwargs),patch.dict(os.environ,ENV),patch('ml.llm_client._post_json') as post:
                client = LLMClient(**{'backend':'local',**kwargs})
                with self.assertRaises(ModerationUnavailableError):
                    client.moderate('合成测试用例')
                self.assertEqual(client.calls,0)
                post.assert_not_called()
        with patch.dict(os.environ,{**ENV,'LLM_BACKEND':'local','LLM_MODEL':''}):
            self.assertEqual(check_backend()['reason'],'invalid_backend_config')

    def test_bad_urls_types_model_and_header_injection_fail_before_network_without_value_echo(self):
        bad_urls = ('file:///private-key','https://user:private-key@example.com/v1',
                    'https://example.com/v1?key=private-key','https://example.com/#private-key',
                    'https://example.com/?','https://example.com/#','https://example.com:bad/v1',
                    'http://localhost:0/v1','http://localhost:65536/v1','https:///v1',
                    'https://example.com/\nprivate-key','https://example.com\\private-key',True)
        cases = [{'base_url':v} for v in bad_urls]
        cases += [{'model':v} for v in (True,'bad\nprivate-key',' bad','\ud800')]
        cases += [{'api_key':v} for v in (True,'private-key\r\nInjected:1','含非ASCII')]
        for kwargs in cases:
            with self.subTest(kind=next(iter(kwargs))),patch.dict(os.environ,ENV), \
                    patch('ml.llm_client._post_json') as post:
                client = LLMClient(backend='local',**kwargs)
                with self.assertRaisesRegex(ModerationUnavailableError,'^invalid_backend_config$') as error:
                    client.moderate('合成测试用例')
                self.assertFalse(error.exception.retryable)
                self.assertEqual(client.calls,0)
                post.assert_not_called()
        with self.assertRaisesRegex(ModerationUnavailableError,'^invalid_backend_config$'):
            LLMClient(backend=True)

    def test_cloud_requires_https_and_a_nonplaceholder_key_local_key_is_optional(self):
        for backend in ('dashscope','deepseek','zhipu'):
            for key in ('','EMPTY','sk-xxx'):
                with self.subTest(backend=backend,key=key),patch.dict(os.environ,ENV), \
                        self.assertRaises(ModerationUnavailableError):
                    LLMClient(backend=backend,base_url=PROFILES[backend][0],api_key=key).validate_config()
            with self.assertRaises(ModerationUnavailableError):
                LLMClient(backend=backend,base_url='http://example.com/v1',api_key='synthetic').validate_config()
        for url in ('http://localhost:8001/v1','http://[::1]:11434/v1','https://example.com/custom/v1'):
            with self.subTest(url=url):
                LLMClient(backend='local',base_url=url,api_key='').validate_config()

    def test_invalid_configuration_is_terminal_even_if_fallback_enabled(self):
        client = LLMClient(backend='local',base_url='file:///private-key')
        with patch.object(client,'_mock') as mock,self.assertRaises(ModerationExecutionError) as error:
            run_moderation(client,'合成测试用例',ModerationPolicy(fallback='mock',backoff=0))
        self.assertEqual(error.exception.execution['attempts'],1)
        self.assertEqual(error.exception.execution['failures'][0]['code'],'invalid_backend_config')
        self.assertEqual(client.calls,0)
        mock.assert_not_called()

    def test_mock_ignores_unused_remote_settings_and_makes_no_request(self):
        with patch.dict(os.environ,{**ENV,'LLM_BASE_URL':'bad-url','LLM_MODEL':'','LLM_API_KEY':'bad\nkey'}), \
                patch('ml.llm_client._post_json') as post:
            self.assertEqual(check_backend(connect=True)['status'],'offline_complete')
        post.assert_not_called()


class TransportTests(unittest.TestCase):
    def test_real_local_and_ollama_wire_contract_unicode_path_and_auth(self):
        for backend,key in (('local','synthetic-secret'),('ollama','EMPTY'),('local','')):
            with self.subTest(backend=backend,key=bool(key)),endpoint([(200,envelope(),{})]) as (url,requests):
                result = LLMClient(backend=backend,base_url=url+'/',model='model-模型',api_key=key).moderate('合成中文😀测试')
            self.assertEqual(result,NORMAL)
            self.assertEqual(len(requests),1)
            request = requests[0]
            self.assertEqual((request['method'],request['path']),('POST','/v1/chat/completions'))
            payload = json.loads(request['body'])
            self.assertEqual(payload['model'],'model-模型')
            self.assertEqual(payload['messages'][-1],{'role':'user','content':'合成中文😀测试'})
            self.assertEqual((payload['temperature'],payload['max_tokens']),(0,1024))
            self.assertEqual(request['headers']['Content-Type'],'application/json')
            self.assertEqual(request['headers'].get('Authorization'),
                             'Bearer synthetic-secret' if key=='synthetic-secret' else None)

    def test_each_cloud_profile_builds_expected_openai_compatible_request(self):
        for backend,(url,model) in PROFILES.items():
            with self.subTest(backend=backend),patch.dict(os.environ,ENV), \
                    patch('ml.llm_client._post_json',return_value=json.loads(envelope())) as post:
                client = LLMClient(backend=backend,base_url=url,model=model,api_key='synthetic-secret')
                self.assertEqual(client.moderate('合成测试用例'),NORMAL)
            self.assertEqual(post.call_args.args[0],url+'/chat/completions')
            self.assertEqual(post.call_args.args[1]['model'],model)
            self.assertEqual(post.call_args.args[2],'synthetic-secret')

    def test_redirect_is_terminal_and_never_reaches_destination(self):
        for code in (301,302,303,307,308):
            with self.subTest(code=code),endpoint([(code,b'',{'Location':'/sink'}),(200,envelope(),{})]) as (url,requests):
                with self.assertRaises(ModerationExecutionError) as error:
                    run_moderation(LLMClient(backend='local',base_url=url,api_key='synthetic-secret'),
                                   '合成测试用例',ModerationPolicy(fallback='mock',backoff=0))
            self.assertEqual(len(requests),1)
            self.assertEqual(error.exception.execution['attempts'],1)
            self.assertEqual(error.exception.execution['failures'][0]['code'],'http_terminal')

    def test_actual_http_retry_then_success_and_auth_terminal_failure(self):
        with endpoint([(429,b'private-error',{}),(200,envelope(),{})]) as (url,requests):
            result = run_moderation(LLMClient(backend='local',base_url=url),
                                    '合成测试用例',ModerationPolicy(backoff=0))
        self.assertEqual(len(requests),2)
        self.assertEqual(result['moderation']['attempts'],2)
        self.assertEqual(result['moderation']['failures'][0]['code'],'http_retryable')
        with endpoint([(401,b'private-error',{})]) as (url,requests):
            with self.assertRaises(ModerationExecutionError) as error:
                run_moderation(LLMClient(backend='local',base_url=url),
                               '合成测试用例',ModerationPolicy(fallback='mock',backoff=0))
        self.assertEqual(len(requests),1)
        self.assertNotIn('private-error',str(error.exception)+json.dumps(error.exception.execution))

    def test_response_byte_cap_is_terminal_no_retry_or_offline_fallback(self):
        with endpoint([(200,b' '* (MAX_RESPONSE_BYTES+1),{})]) as (url,requests):
            with self.assertRaises(ModerationExecutionError) as error:
                run_moderation(LLMClient(backend='local',base_url=url),
                               '合成测试用例',ModerationPolicy(fallback='mock',backoff=0))
        self.assertEqual(len(requests),1)
        self.assertEqual(error.exception.execution['failures'][0]['code'],'response_too_large')
        self.assertEqual(error.exception.execution['fallback_attempts'],0)

    def test_exact_byte_limit_accepted_and_invalid_outer_payloads_fail_safely(self):
        raw = envelope()
        with endpoint([(200,raw+b' '*(MAX_RESPONSE_BYTES-len(raw)),{})]) as (url,_):
            self.assertEqual(LLMClient(backend='local',base_url=url).moderate('合成测试用例'),NORMAL)
        for raw in (b'\xffprivate-error',b'{"private-error":',b'['*2000+b']'*2000):
            with self.subTest(size=len(raw)),endpoint([(200,raw,{})]) as (url,requests), \
                    self.assertRaisesRegex(ModerationUnavailableError,'^backend_unavailable$'):
                LLMClient(backend='local',base_url=url).moderate('合成测试用例')
            self.assertEqual(len(requests),1)


class DiagnosticTests(unittest.TestCase):
    def test_default_check_never_calls_network_or_moderation(self):
        with patch.dict(os.environ,{**ENV,'LLM_BACKEND':'local'}),patch.object(LLMClient,'moderate') as moderate:
            report = check_backend()
        self.assertEqual((report['status'],report['mode'],report['primary_attempts']),('configured','configuration',0))
        self.assertFalse(report['quality_evaluated'])
        moderate.assert_not_called()

    def test_connected_probe_uses_one_fixed_sentence_no_fallback_no_user_data(self):
        with endpoint([(200,envelope(),{})]) as (url,requests), \
                patch.dict(os.environ,{**ENV,'LLM_BACKEND':'local','LLM_BASE_URL':url,
                                       'LLM_MODERATION_MAX_ATTEMPTS':'3','LLM_MODERATION_FALLBACK':'mock'}):
            report = check_backend(connect=True,timeout=2)
        self.assertEqual(report['status'],'remote_contract_complete')
        self.assertEqual(report['primary_attempts'],1)
        self.assertEqual(report['moderation']['fallback_policy'],'error')
        self.assertFalse(report['quality_evaluated'])
        self.assertEqual(json.loads(requests[0]['body'])['messages'][-1]['content'],PROBE_TEXT)
        self.assertNotIn(PROBE_TEXT,json.dumps(report,ensure_ascii=False))

    def test_probe_failure_does_not_retry_or_report_mock_success(self):
        for code,reason in ((401,'http_terminal'),(503,'http_retryable')):
            with self.subTest(code=code),endpoint([(code,b'private-secret',{})]) as (url,requests), \
                    patch.dict(os.environ,{**ENV,'LLM_BACKEND':'local','LLM_BASE_URL':url}):
                report = check_backend(connect=True)
            self.assertEqual((report['status'],report['reason']),('failed',reason))
            self.assertEqual(len(requests),1)
            self.assertEqual(report['moderation']['source'],'none')
            self.assertNotIn('private-secret',json.dumps(report))

    def test_invalid_config_and_timeout_outputs_are_redacted_without_network(self):
        for value in ('private-unknown',''):
            with patch.dict(os.environ,{**ENV,'LLM_BACKEND':value}):
                report = check_backend(connect=True)
            self.assertEqual(report['backend'],'unknown')
            self.assertEqual(report['primary_attempts'],0)
            self.assertNotIn('private-',json.dumps(report))
        for timeout in (True,0,31,float('nan'),float('inf')):
            with self.subTest(timeout=timeout),patch('ml.backend_check.LLMClient') as client:
                self.assertEqual(check_backend(connect=True,timeout=timeout)['reason'],'invalid_check_timeout')
                client.assert_not_called()

    def test_cli_runs_from_external_directory_and_preserves_tracked_sources(self):
        env = {**os.environ,**ENV,'PYTHONUTF8':'1'}
        command = [sys.executable,str(ROOT/'scripts/check_llm_backend.py')]
        protected = [* (ROOT/'data').glob('*.csv'),* (ROOT/'reports').rglob('*.json'),* (ROOT/'reports').rglob('*.md')]
        before = [p.read_bytes() for p in protected]
        for flags,status,exit_code in (([],'configured',0),(['--connect'],'offline_complete',0),
                                       (['--timeout','nan'],'failed',1)):
            result = subprocess.run([*command,*flags],cwd=ROOT.parent,env=env,capture_output=True,
                                    text=True,encoding='utf-8',timeout=10)
            self.assertEqual(result.returncode,exit_code,result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report['status'],status)
            self.assertEqual(result.stderr,'')
        env['LLM_BACKEND']='private-unknown'
        result = subprocess.run(command,cwd=ROOT.parent,env=env,capture_output=True,text=True,timeout=10)
        self.assertEqual(result.returncode,1)
        self.assertNotIn('private-unknown',result.stdout+result.stderr)
        self.assertEqual(before,[p.read_bytes() for p in protected])

    def test_connected_cli_exit_status_uses_real_loopback_http_without_secret_output(self):
        for code,status,exit_code in ((200,'remote_contract_complete',0),(401,'failed',1)):
            with self.subTest(code=code),endpoint([(code,envelope(),{})]) as (url,requests):
                env = {**os.environ,**ENV,'LLM_BACKEND':'local','LLM_BASE_URL':url,
                       'LLM_API_KEY':'synthetic-secret','PYTHONUTF8':'1'}
                result = subprocess.run([sys.executable,str(ROOT/'scripts/check_llm_backend.py'),'--connect'],
                    cwd=ROOT.parent,env=env,capture_output=True,text=True,encoding='utf-8',timeout=10)
            self.assertEqual(result.returncode,exit_code,result.stderr)
            self.assertEqual(json.loads(result.stdout)['status'],status)
            self.assertEqual(len(requests),1)
            for private in (url,'synthetic-secret',PROBE_TEXT):
                self.assertNotIn(private,result.stdout+result.stderr)


if __name__=='__main__':
    unittest.main()
