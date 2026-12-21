"""Hand-calculated character features and training-only vocabulary regression tests."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ml.text_features import CharVectorizer, LABELS, prepare_text_features
from ml.text_feature_report import analyze_text_features


ROOT = Path(__file__).resolve().parents[1]


class CharFeatureTests(unittest.TestCase):
    def test_unigram_and_bigram_counts_match_hand_calculation(self):
        vectorizer = CharVectorizer()
        matrix = vectorizer.fit_transform(['哈哈哈', '哈好'])
        self.assertEqual(vectorizer.feature_names_, ('哈', '哈哈', '哈好', '好'))
        np.testing.assert_array_equal(matrix, [[3, 2, 0, 0], [1, 0, 1, 1]])
        np.testing.assert_array_equal(vectorizer.document_frequency_, [2, 1, 1, 1])
        self.assertEqual(matrix.dtype, np.float32)

    def test_binary_presence_is_not_count(self):
        vectorizer = CharVectorizer(weighting='binary')
        np.testing.assert_array_equal(vectorizer.fit_transform(['哈哈哈', '哈好']),
                                      [[1, 1, 0, 0], [1, 0, 1, 1]])

    def test_tfidf_smoothed_idf_raw_tf_and_l2_normalization(self):
        vectorizer = CharVectorizer(ngram_range=(1, 1), weighting='tfidf')
        matrix = vectorizer.fit_transform(['甲甲乙', '乙'])
        self.assertEqual(vectorizer.feature_names_, tuple(sorted(('甲', '乙'))))
        ia, ib = vectorizer.vocabulary_['甲'], vectorizer.vocabulary_['乙']
        idf_a = np.log(3 / 2) + 1
        self.assertAlmostEqual(vectorizer.idf_[ia], idf_a)
        self.assertEqual(vectorizer.idf_[ib], 1)
        expected = np.array([2 * idf_a, 1])
        expected /= np.linalg.norm(expected)
        np.testing.assert_allclose(matrix[0, [ia, ib]], expected, rtol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), [1, 1], rtol=1e-6)
        np.testing.assert_array_equal(vectorizer.transform(['陌生', '']), np.zeros((2, 2)))

    def test_min_df_counts_documents_not_occurrences(self):
        vectorizer = CharVectorizer(ngram_range=(1, 1), min_df=2)
        matrix = vectorizer.fit_transform(['甲甲甲乙', '乙'])
        self.assertEqual(vectorizer.feature_names_, ('乙',))
        np.testing.assert_array_equal(matrix, [[1], [1]])
        self.assertEqual(vectorizer.coverage(['甲乙'])['unknown_rate'], 0.5)

    def test_heldout_only_terms_never_enter_vocab_or_idf(self):
        vectorizer = CharVectorizer(weighting='tfidf').fit(['学习学习', '学习'])
        names, df, idf = vectorizer.feature_names_, vectorizer.document_frequency_.copy(), vectorizer.idf_.copy()
        first = vectorizer.transform(['学习陌生', '陌生'])
        vectorizer.transform(['另一个新词' * 100])
        self.assertEqual(vectorizer.feature_names_, names)
        np.testing.assert_array_equal(vectorizer.document_frequency_, df)
        np.testing.assert_array_equal(vectorizer.idf_, idf)
        np.testing.assert_array_equal(first, vectorizer.transform(['学习陌生', '陌生']))
        self.assertNotIn('陌', vectorizer.vocabulary_)
        np.testing.assert_array_equal(first[1], np.zeros(len(names)))

    def test_fixed_order_independent_of_training_document_order(self):
        first = CharVectorizer().fit(['甲乙', '学习'])
        second = CharVectorizer().fit(['学习', '甲乙'])
        self.assertEqual(first.feature_names_, second.feature_names_)
        np.testing.assert_array_equal(first.idf_, second.idf_)
        np.testing.assert_array_equal(first.transform(['乙甲学习']), second.transform(['乙甲学习']))

    def test_ngram_modes_and_single_character_document(self):
        unigram = CharVectorizer(ngram_range=(1, 1)).fit(['甲乙'])
        bigram = CharVectorizer(ngram_range=(2, 2)).fit(['甲乙'])
        self.assertEqual(set(unigram.feature_names_), {'甲', '乙'})
        self.assertEqual(bigram.feature_names_, ('甲乙',))
        np.testing.assert_array_equal(bigram.transform(['甲', '']), [[0], [0]])
        with self.assertRaises(ValueError):
            CharVectorizer(ngram_range=(2, 2)).fit(['甲'])

    def test_verbatim_unicode_spaces_and_punctuation_are_preserved(self):
        vectorizer = CharVectorizer(ngram_range=(1, 1)).fit(['A a,😀\n甲'])
        self.assertEqual(set(vectorizer.feature_names_), set('A a,😀\n甲'))
        self.assertEqual(vectorizer.transform(['😀😀'])[0, vectorizer.vocabulary_['😀']], 2)
        self.assertNotEqual(vectorizer.vocabulary_['A'], vectorizer.vocabulary_['a'])

    def test_empty_transforms_and_coverage_have_defined_shapes(self):
        vectorizer = CharVectorizer().fit(['学习'])
        self.assertEqual(vectorizer.transform([]).shape, (0, 3))
        self.assertEqual(vectorizer.coverage([]), {
            'rows': 0, 'ngram_occurrences': 0, 'unknown_occurrences': 0,
            'unknown_rate': None, 'zero_feature_rows': 0})
        stats = vectorizer.coverage(['学陌', '', '学习'])
        self.assertEqual(stats, {'rows': 3, 'ngram_occurrences': 6, 'unknown_occurrences': 2,
                                'unknown_rate': 2 / 6, 'zero_feature_rows': 1})

    def test_invalid_configuration_is_rejected(self):
        for options in ({'ngram_range': (0, 2)}, {'ngram_range': (2, 1)},
                        {'ngram_range': (1, 3)}, {'ngram_range': (True, 2)},
                        {'ngram_range': [1, 2]}, {'weighting': 'unknown'},
                        {'min_df': 0}, {'min_df': True}, {'min_df': 1.5}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                CharVectorizer(**options)

    def test_bad_documents_empty_training_and_transform_before_fit(self):
        for documents in ([], [''], ['甲', 2], [None], '甲乙'):
            with self.subTest(documents=documents), self.assertRaises(ValueError):
                CharVectorizer().fit(documents)
        with self.assertRaises(ValueError):
            CharVectorizer(min_df=2).fit(['甲'])
        for method in ('transform', 'coverage'):
            with self.assertRaises(ValueError):
                getattr(CharVectorizer(), method)(['甲'])
        vectorizer = CharVectorizer().fit(['甲'])
        with self.assertRaises(ValueError):
            vectorizer.transform([None])

    def test_generator_input_and_refit_replace_old_state(self):
        vectorizer = CharVectorizer()
        np.testing.assert_array_equal(vectorizer.fit_transform(text for text in ['甲甲']), [[2, 1]])
        vectorizer.fit(['乙'])
        self.assertEqual(vectorizer.feature_names_, ('乙',))
        self.assertEqual(vectorizer.n_documents_, 1)
        np.testing.assert_array_equal(vectorizer.transform(['甲']), [[0]])
        with self.assertRaises(TypeError):
            vectorizer.vocabulary_['新'] = 1
        with self.assertRaises(ValueError):
            vectorizer.idf_[0] = 9

    def test_label_metadata_never_affects_x_and_label_mapping_is_fixed(self):
        train = [{'text': '正常学习', 'label': 'normal', 'label_source': 'groupA', 'text_id': 't1'}]
        test = [{'text': '广告推广', 'label': 'ad'}]
        before = deepcopy(train)
        x_train, x_test, y_train, y_test, vectorizer = prepare_text_features(train, test)
        self.assertEqual(train, before)
        self.assertEqual(LABELS, ('abuse', 'ad', 'normal', 'privacy'))
        np.testing.assert_array_equal(y_train, [2])
        np.testing.assert_array_equal(y_test, [1])
        self.assertEqual(y_train.dtype, np.int64)
        train[0].update(label='privacy', label_source='groupB', text_id='changed')
        other = prepare_text_features(train, test)
        np.testing.assert_array_equal(x_train, other[0])
        np.testing.assert_array_equal(x_test, other[1])
        self.assertEqual(vectorizer.feature_names_, other[-1].feature_names_)
        self.assertNotIn('广', vectorizer.vocabulary_)

    def test_invalid_labels_and_missing_columns_are_not_silently_encoded(self):
        for row in ({'text': '学习'}, {'text': '学习', 'label': 'unknown'},
                    {'text': '学习', 'label': None}, {'label': 'normal'}):
            with self.subTest(row=row), self.assertRaises(ValueError):
                prepare_text_features([row], [])
        result = prepare_text_features([{'text': '学习', 'label': 'normal'}], [])
        self.assertEqual(result[1].shape, (0, 3))
        self.assertEqual(result[3].shape, (0,))


class TextFeatureIntegrationTests(unittest.TestCase):
    def test_training_fits_features_after_split_without_heldout_terms(self):
        with patch.object(sys, 'path', [str(ROOT / 'ml'), *sys.path]):
            spec = importlib.util.spec_from_file_location('feature_test_train', ROOT / 'ml/train.py')
            train = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(train)
        train_rows = [{'text_id': f'tr{index}', 'text': '训练' + str(index), 'label': label}
                      for index, label in enumerate(LABELS)]
        validation_rows = [{'text_id': f'va{index}', 'text': '训练陌' + str(index), 'label': label}
                           for index, label in enumerate(LABELS)]
        test_rows = [{'text_id': f'te{index}', 'text': '训练测' + str(index), 'label': label}
                     for index, label in enumerate(LABELS)]
        captured = []

        class StubModel:
            def __init__(self, **options):
                pass

            def fit(self, matrix, labels):
                self.columns = matrix.shape[1]
                return self

            def predict(self, matrix):
                if matrix.shape[1] != self.columns:
                    raise AssertionError('Train/test feature columns differ.')
                return np.zeros(len(matrix), dtype=int)

        real_prepare = prepare_text_features

        def prepare(a, b):
            result = real_prepare(a, b)
            captured.append(result[-1])
            return result

        with patch.object(train, 'split_text_groups', return_value={
                'train': train_rows, 'validation': validation_rows, 'test': test_rows}), \
                patch.object(train, 'prepare_text_features', side_effect=prepare), \
                patch.dict(train.SV.MODELS, {name: StubModel for name in train.SV.MODELS}), \
                patch.object(train, '_dump') as dump, patch.object(train, '_md'):
            rows = train.run_supervised({'texts': train_rows + validation_rows + test_rows})
        self.assertEqual(len(rows), 13)
        self.assertNotIn('陌', captured[0].vocabulary_)
        self.assertNotIn('测', captured[0].vocabulary_)
        saved = dump.call_args.args[1]
        self.assertEqual(saved['features']['fit_scope'], 'training rows only')
        self.assertEqual(saved['features']['vocabulary_size'], len(captured[0].vocabulary_))
        self.assertTrue(saved['limitations'])

    def test_repository_report_reproduces_and_counts_actual_overlap(self):
        report = analyze_text_features(ROOT / 'data')
        self.assertTrue(report['ok'])
        self.assertEqual(report['status'], 'warn')
        self.assertEqual(report, json.loads((ROOT / 'reports/text_features.json').read_text(encoding='utf-8')))
        split = report['analysis']['split']
        self.assertEqual((split['train_rows'], split['test_rows']), (675, 225))
        self.assertGreater(split['shared_exact_texts'], 0)
        hashes = {variant['vocabulary_sha256'] for variant in report['analysis']['variants']}
        self.assertEqual(len(hashes), 1)
        for variant in report['analysis']['variants']:
            self.assertEqual(variant['vocabulary_size'], variant['unigrams'] + variant['bigrams'])
            for part in ('train', 'test'):
                stats = variant[part]
                self.assertEqual(stats['dense_bytes'], stats['shape'][0] * stats['shape'][1] * 4)
                self.assertEqual(stats['dtype'], 'float32')

    def test_cli_report_and_invalid_source(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'features.json'
            command = [sys.executable, str(ROOT / 'scripts/analyze_text_features.py'),
                       '--data-dir', str(ROOT / 'data'), '--output', str(output)]
            result = subprocess.run(command, cwd=directory, capture_output=True,
                                    text=True, encoding='utf-8', timeout=15)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), analyze_text_features(ROOT / 'data'))
            self.assertEqual(json.loads(output.read_text(encoding='utf-8')), json.loads(result.stdout))
            result = subprocess.run([*command[:2], '--data-dir', str(Path(directory) / 'missing')],
                                    cwd=directory, capture_output=True, text=True,
                                    encoding='utf-8', timeout=15)
            self.assertEqual(result.returncode, 1)
            self.assertIsNone(json.loads(result.stdout)['analysis'])

    def test_training_script_still_supports_direct_execution(self):
        result = subprocess.run([sys.executable, str(ROOT / 'ml/train.py'), '--help'],
                                cwd=ROOT, capture_output=True, text=True, encoding='utf-8', timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--supervised', result.stdout)

    def test_feature_matrices_work_with_each_existing_classifier(self):
        from ml.supervised import DecisionTree, GaussianNB, KNN, LogisticRegression

        rows = [{'text': text, 'label': label} for text, label in [
            ('学习资料', 'normal'), ('学习安排', 'normal'),
            ('商业广告', 'ad'), ('商业推广', 'ad'),
            ('侮辱攻击', 'abuse'), ('辱骂攻击', 'abuse'),
            ('个人住址', 'privacy'), ('个人电话', 'privacy')]]
        heldout = [{'text': '新学习', 'label': 'normal'}]
        for weighting in ('count', 'binary', 'tfidf'):
            x_train, x_test, y_train, _, _ = prepare_text_features(rows, heldout, weighting=weighting)
            for model in (LogisticRegression(lr=0.01, epochs=3), KNN(k=1),
                          GaussianNB(), DecisionTree(max_depth=2)):
                with self.subTest(weighting=weighting, model=type(model).__name__):
                    prediction = model.fit(x_train, y_train).predict(x_test)
                    self.assertEqual(prediction.shape, (1,))
                    self.assertTrue(0 <= int(prediction[0]) < len(LABELS))


if __name__ == '__main__':
    unittest.main()
