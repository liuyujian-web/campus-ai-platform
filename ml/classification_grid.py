"""Fixed feature/model grid selected on validation only; no holdout scoring."""
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np

from ml import supervised as SV
from ml.quality import check_data
from ml.text_features import LABELS, prepare_text_features
from ml.text_split import describe_text_split, split_text_groups
from ml.train import metrics


PROTOCOL = 'classification_validation_grid_v1'


class CandidateFailure(ValueError):
    def __init__(self, candidate_id):
        self.candidate_id = candidate_id
        super().__init__(f'Candidate {candidate_id} failed; the grid is incomplete.')


def classification_candidates():
    """Fresh candidates in declared order; never generated from observed scores."""
    model_grids = [
        ('logreg', [{'lr': lr, 'l2': l2, 'epochs': 400}
                    for lr, l2 in product((0.2, 0.5), (0.001, 0.01, 0.1))]),
        ('knn', [{'k': k} for k in (3, 5, 9)]),
        ('nb', [{}]),
        ('tree', [{'max_depth': depth} for depth in (3, 6, 10)]),
    ]
    candidates = []
    for ngram_range, weighting in product(((1, 1), (1, 2)), ('count', 'binary', 'tfidf')):
        for model, parameters in model_grids:
            for params in parameters:
                candidates.append({
                    'candidate_id': f'c{len(candidates) + 1:03d}',
                    'features': {'ngram_range': list(ngram_range), 'weighting': weighting, 'min_df': 1},
                    'model': model, 'params': dict(params),
                })
    return candidates


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()


def _rank(row):
    return row['validation']['macro_f1'], row['validation']['accuracy']


def evaluate_validation_grid(training, validation):
    """Accept only two partitions; fit all candidates, never refit the winner.

    Any failed fit invalidates the experiment rather than silently removing a
    candidate. Test data has no argument and is never passed to this function.
    """
    for name, rows in (('train', training), ('validation', validation)):
        if {row['label'] for row in rows} != set(LABELS):
            raise ValueError(f'{name} must cover all four labels before grid training.')
    if {row['text'] for row in training} & {row['text'] for row in validation}:
        raise ValueError('Train/validation exact texts must be disjoint.')
    results, best_by_model = [], {}
    cached_key = None
    for candidate in classification_candidates():
        features = candidate['features']
        key = (tuple(features['ngram_range']), features['weighting'], features['min_df'])
        if key != cached_key:
            Xtr, Xva, ytr, yva, vectorizer = prepare_text_features(
                training, validation, ngram_range=key[0], weighting=key[1], min_df=key[2])
            feature_info = {
                'vocabulary_size': len(vectorizer.feature_names_),
                'vocabulary_sha256': _fingerprint(vectorizer.feature_names_),
                'idf_sha256': _fingerprint(vectorizer.idf_.tolist()),
                'train_shape': list(Xtr.shape), 'validation_shape': list(Xva.shape),
                'validation_coverage': vectorizer.coverage([row['text'] for row in validation]),
            }
            cached_key = key
        try:
            model = SV.MODELS[candidate['model']](**candidate['params']).fit(Xtr, ytr)
            predictions = np.asarray(model.predict(Xva))
            if (predictions.shape != yva.shape or predictions.dtype.kind not in 'iu'
                    or not np.isin(predictions, np.arange(len(LABELS))).all()):
                raise ValueError('Classifier produced invalid validation predictions.')
            scores = metrics(yva, predictions, classes=range(len(LABELS)), digits=None)
            if not all(np.isfinite(value) and 0 <= value <= 1 for value in scores.values()):
                raise ValueError('Classifier produced invalid validation scores.')
        except (ValueError, FloatingPointError) as error:
            raise CandidateFailure(candidate['candidate_id']) from error
        row = {**candidate, 'feature_diagnostics': feature_info, 'validation': scores}
        results.append(row)
        name = candidate['model']
        if name not in best_by_model or _rank(row) > _rank(best_by_model[name]):
            best_by_model[name] = row
    if not results:
        raise ValueError('The declared candidate grid must not be empty.')
    chosen = max(results, key=_rank)
    return {
        'candidate_count': len(results), 'results': results,
        'selection': {
            'scope': 'validation only', 'primary': 'unrounded four-class macro_f1',
            'secondary': 'unrounded accuracy', 'ties': 'first declared candidate',
            'selected_candidate_id': chosen['candidate_id'],
            'selected_by_model': {name: row['candidate_id'] for name, row in best_by_model.items()},
            'refit': False, 'test_evaluated': False,
        },
    }


def analyze_classification_grid(data_dir='data'):
    quality = check_data(data_dir)
    report = {
        'schema_version': 1, 'protocol': PROTOCOL, 'ok': quality['ok'], 'status': quality['status'],
        'quality': quality, 'analysis': None,
        'notes': [
            'Fixed 78-candidate grid: two n-gram ranges, three weightings, thirteen model/parameter combinations.',
            'Every vocabulary and IDF fits training rows only; selection uses validation only.',
            'Held-out test rows are read for source checks and split audit only, never transformed or predicted.',
            'Full unrounded scores are retained; exact ties use the first declared candidate, not runtime or test scores.',
            'No seed retries, early stopping, checkpoint selection, train+validation refit, or automatic test evaluation.',
            'Any numerical failure or invalid classifier output fails the entire experiment; no candidate is silently skipped.',
            'No timings or timestamps; Python/NumPy versions and implementation file SHA-256 fingerprints are recorded.',
            'Implementation fingerprints normalize CRLF/CR to LF before hashing UTF-8 source text.',
            'Content/grid/vocabulary/IDF fingerprints use UTF-8 JSON: ensure_ascii=False, sort_keys=True, separators=(",", ":").',
            'Exact equality isolation does not isolate semantic duplicates or shared templates; stored-label conflicts remain.',
            'The best of many validation trials is selection-biased; validation scores are not independent final test scores.',
            'The existing test set has historical exposure; a new final holdout is needed if its results guide future changes.',
            'Historical model reports and training traces remain unchanged; no accuracy improvement is inferred from old/new report differences.',
        ],
    }
    if not quality['ok']:
        return report
    try:
        with (Path(data_dir) / 'texts.csv').open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream, strict=True))
        partitions = split_text_groups(rows)
        audit = describe_text_split(partitions)
        evaluated = evaluate_validation_grid(partitions['train'], partitions['validation'])
        root = Path(__file__).resolve().parent
        report['analysis'] = {
            'source_content_sha256': _fingerprint(sorted(rows, key=lambda row: row['text_id'])),
            'candidate_grid_sha256': _fingerprint(classification_candidates()),
            'environment': {'python': platform.python_version(), 'numpy': np.__version__},
            'implementation_sha256': {name: hashlib.sha256((root / name).read_text(encoding='utf-8').encode('utf-8')).hexdigest()
                                      for name in ('classification_grid.py', 'supervised.py', 'text_features.py',
                                                   'text_split.py', 'train.py')},
            'optimizer': SV.LOGREG_OPTIMIZER_VERSION,
            'split': {'kind': 'verbatim_exact_text_groups', 'seed': 7,
                      'validation_group_ratio': 0.2, 'test_group_ratio': 0.2, **audit},
            **evaluated,
        }
        if any(part['missing_labels'] or part['conflicting_groups'] for part in audit['partitions'].values()):
            report['status'] = 'warn'
    except CandidateFailure as error:
        report.update(ok=False, status='fail', error=str(error), failed_candidate_id=error.candidate_id)
    except (OSError, UnicodeError, csv.Error, KeyError, ValueError, FloatingPointError) as error:
        report.update(ok=False, status='fail',
                      error=f'Cannot complete classification grid ({type(error).__name__}).')
    return report


def classification_grid_markdown(report):
    lines = ['# 分类特征与参数网格实验', '',
             '固定训练/验证划分，仅以验证集选参；本报告没有测试集成绩。', '']
    if not report['ok'] or report['analysis'] is None:
        return '\n'.join(lines + ['实验未完整完成，不能报告选定配置。', ''])
    analysis = report['analysis']
    selection = analysis['selection']
    by_id = {row['candidate_id']: row for row in analysis['results']}
    chosen = by_id[selection['selected_candidate_id']]
    def config_text(value):
        # Stable before/after JSON's sorted-key serialization.
        return json.dumps(value, ensure_ascii=False, sort_keys=True)

    lines += [
        f"协议：{report['protocol']}；共 {analysis['candidate_count']} 个候选。",
        f"训练 {analysis['split']['partitions']['train']['rows']} 条，"
        f"验证 {analysis['split']['partitions']['validation']['rows']} 条；"
        f"测试留出 {analysis['split']['partitions']['test']['rows']} 条，未生成特征或预测。", '',
        '词表与 IDF 仅使用训练集。选参依次比较未舍入的四类 Macro-F1、Accuracy；'
        '完全相同保留预先声明的首个候选，不以耗时选择。', '',
        f"验证集选定：{chosen['candidate_id']}（{chosen['model']}），"
        f"特征 {config_text(chosen['features'])}，参数 {config_text(chosen['params'])}。", '',
        '## 各模型族的验证集选定项', '',
        '| 候选 | 模型 | n-gram | weighting | 参数 | 验证 Accuracy | 验证 Macro-F1 |',
        '|---|---|---|---|---|---|---|',
    ]

    def table_row(row):
        return (f"| {row['candidate_id']} | {row['model']} | {row['features']['ngram_range']} "
                f"| {row['features']['weighting']} | {config_text(row['params'])} "
                f"| {row['validation']['accuracy']:.6f} | {row['validation']['macro_f1']:.6f} |")

    selected = [by_id[selection['selected_by_model'][name]] for name in ('logreg', 'knn', 'nb', 'tree')]
    lines += [table_row(row) for row in selected]
    tied = [row['candidate_id'] for row in analysis['results'] if _rank(row) == _rank(chosen)]
    lines += ['', f"与选定项两个验证指标完全相同的候选：{', '.join(tied)}。",
              '按首项规则选定不代表这些并列项之间存在统计优势。', '',
              '## 全部候选（固定声明顺序）', '',
              '| 候选 | 模型 | n-gram | weighting | 参数 | 验证 Accuracy | 验证 Macro-F1 |',
              '|---|---|---|---|---|---|---|']
    lines += [table_row(row) for row in analysis['results']]
    lines += ['', '## 解释范围', '',
              'JSON 保留未舍入指标、六种特征的词表/IDF 指纹、验证覆盖和划分编号；'
              '此表仅作六位小数展示。无静默跳过候选，无训练+验证合并重训。', '',
              '当前同文异标签冲突尚未裁决；按精确正文隔离不解决相似模板或语义重复。'
              '多次尝试后的验证集最优值有选择偏差，不能当成独立测试成绩。', '',
              '旧报告使用过当前测试集。本次不重新评估它，也不通过新旧分数差声称效果提升；'
              '后续分类对照与最终独立留出评估仍需另行完成。', '']
    return '\n'.join(lines)
