"""Compare four frozen validation selections; never select by holdout scores."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from ml import supervised as SV
from ml.classification_grid import PROTOCOL as GRID_PROTOCOL, _fingerprint, classification_candidates
from ml.quality import check_data
from ml.text_features import LABELS, prepare_text_features
from ml.text_split import describe_text_split, split_text_groups
from ml.train import metrics


PROTOCOL = 'frozen_classification_comparison_v1'
FAMILIES = ('logreg', 'knn', 'nb', 'tree')
FROZEN_INPUT = Path(__file__).resolve().parents[1] / 'reports/classification_grid.json'


def classification_metrics(truth, predictions):
    """Fixed four-class matrix, true rows/predicted columns; zero division = 0."""
    truth, predictions = np.asarray(truth), np.asarray(predictions)
    if (truth.ndim != 1 or truth.size == 0 or truth.shape != predictions.shape
            or any(values.dtype.kind not in 'iu' or not np.isin(values, range(4)).all()
                   for values in (truth, predictions))):
        raise ValueError('Expected nonempty aligned integer labels in 0..3.')
    matrix = np.zeros((4, 4), dtype=np.int64)
    np.add.at(matrix, (truth, predictions), 1)
    per_class = {}
    for i, label in enumerate(LABELS):
        tp, support, predicted = int(matrix[i, i]), int(matrix[i].sum()), int(matrix[:, i].sum())
        precision, recall = tp / predicted if predicted else 0., tp / support if support else 0.
        per_class[label] = {'precision': precision, 'recall': recall,
                            'f1': 2 * tp / (support + predicted) if support + predicted else 0.,
                            'support': support, 'predicted': predicted}
    return {'accuracy': float(np.trace(matrix) / truth.size),
            'macro_f1': sum(row['f1'] for row in per_class.values()) / 4,
            'confusion_matrix': matrix.tolist(), 'per_class': per_class}


def validate_frozen_grid(frozen, rows, partitions):
    """Fail closed on stale data/code/splits, incomplete grids or changed selections.

    Fingerprints check consistency, not authenticity of an untrusted report.
    The reviewed, version-controlled grid report is the experiment input.
    """
    if frozen['ok'] is not True or frozen['protocol'] != GRID_PROTOCOL or frozen['schema_version'] != 1:
        raise ValueError('Frozen grid must be a successful supported report.')
    analysis = frozen['analysis']
    if (analysis['source_content_sha256'] != _fingerprint(sorted(rows, key=lambda row: row['text_id']))
            or analysis['candidate_grid_sha256'] != _fingerprint(classification_candidates())
            or analysis['optimizer'] != SV.LOGREG_OPTIMIZER_VERSION
            or analysis['environment'] != {'python': platform.python_version(), 'numpy': np.__version__}):
        raise ValueError('Frozen data, grid, optimizer or environment does not match.')
    root = Path(__file__).resolve().parent
    names = ('classification_grid.py', 'supervised.py', 'text_features.py', 'text_split.py', 'train.py')
    actual = {name: hashlib.sha256((root / name).read_text(encoding='utf-8').encode('utf-8')).hexdigest()
              for name in names}
    if analysis['implementation_sha256'] != actual:
        raise ValueError('Frozen implementation does not match.')
    expected_split = {'kind': 'verbatim_exact_text_groups', 'seed': 7,
                      'validation_group_ratio': .2, 'test_group_ratio': .2,
                      **describe_text_split(partitions)}
    if analysis['split'] != expected_split:
        raise ValueError('Frozen partition audit does not match.')
    candidates, results = classification_candidates(), analysis['results']
    if analysis['candidate_count'] != len(candidates) or len(results) != len(candidates):
        raise ValueError('Incomplete frozen grid.')
    for candidate, result in zip(candidates, results):
        if any(candidate[key] != result[key] for key in candidate):
            raise ValueError('Frozen candidate configuration/order changed.')
        scores = result['validation']
        if (set(scores) != {'accuracy', 'macro_f1'}
                or any(type(v) not in (int, float) or not np.isfinite(v) or not 0 <= v <= 1
                       for v in scores.values())):
            raise ValueError('Invalid frozen validation scores.')
    rank = lambda row: (row['validation']['macro_f1'], row['validation']['accuracy'])
    selected = {name: max((row for row in results if row['model'] == name), key=rank)
                for name in FAMILIES}
    expected_selection = {
        'scope': 'validation only', 'primary': 'unrounded four-class macro_f1',
        'secondary': 'unrounded accuracy', 'ties': 'first declared candidate',
        'selected_candidate_id': max(results, key=rank)['candidate_id'],
        'selected_by_model': {name: row['candidate_id'] for name, row in selected.items()},
        'refit': False, 'test_evaluated': False,
    }
    if analysis['selection'] != expected_selection:
        raise ValueError('Frozen selection does not follow its declared rule.')
    return selected


def evaluate_comparison(partitions, selected):
    """All four validation checks precede any test transform or prediction."""
    fitted = {}
    for name in FAMILIES:
        row = selected[name]
        features = {**row['features'], 'ngram_range': tuple(row['features']['ngram_range'])}
        Xtr, Xva, ytr, yva, vectorizer = prepare_text_features(
            partitions['train'], partitions['validation'], **features)
        diagnostics = {'vocabulary_size': len(vectorizer.feature_names_),
                       'vocabulary_sha256': _fingerprint(vectorizer.feature_names_),
                       'idf_sha256': _fingerprint(vectorizer.idf_.tolist()),
                       'train_shape': list(Xtr.shape), 'validation_shape': list(Xva.shape),
                       'validation_coverage': vectorizer.coverage([r['text'] for r in partitions['validation']])}
        if diagnostics != row['feature_diagnostics']:
            raise ValueError('Frozen feature diagnostics do not reproduce.')
        model = SV.MODELS[name](**row['params']).fit(Xtr, ytr)
        predictions = model.predict(Xva)
        classification_metrics(yva, predictions)  # validate classifier output
        if metrics(yva, predictions, classes=range(4), digits=None) != row['validation']:
            raise ValueError('Frozen validation scores do not reproduce.')
        fitted[name] = (model, vectorizer)

    test = partitions['test']
    y = np.array([LABELS.index(row['label']) for row in test], dtype=np.int64)
    text_labels = defaultdict(set)
    for row in test:
        text_labels[row['text']].add(row['label'])
    conflict = np.array([len(text_labels[row['text']]) > 1 for row in test])
    results, all_predictions = {}, {}
    for name in FAMILIES:
        model, vectorizer = fitted[name]
        texts = [row['text'] for row in test]
        predictions = np.asarray(model.predict(vectorizer.transform(texts)))
        scores = classification_metrics(y, predictions)
        errors = predictions != y
        by_source = {}
        for source in sorted({row['label_source'] for row in test}):
            indices = [i for i, row in enumerate(test) if row['label_source'] == source]
            by_source[source] = {'rows': len(indices), 'errors': int(errors[indices].sum())}
        results[name] = {
            'candidate_id': selected[name]['candidate_id'], 'test': scores,
            'coverage': vectorizer.coverage(texts),
            'error_analysis': {
                'errors': int(errors.sum()), 'by_label_source': by_source,
                'conflicting_text_rows': int(conflict.sum()),
                'errors_in_conflicting_text_rows': int((errors & conflict).sum()),
                'error_text_ids': [row['text_id'] for row, wrong in zip(test, errors) if wrong],
            },
            'predictions': [{'text_id': row['text_id'], 'stored_label': row['label'],
                             'predicted_label': LABELS[int(prediction)]}
                            for row, prediction in zip(test, predictions)],
        }
        all_predictions[name] = predictions
    pairwise = []
    for i, left in enumerate(FAMILIES):
        for right in FAMILIES[i + 1:]:
            a, b = all_predictions[left], all_predictions[right]
            pairwise.append({'left': left, 'right': right, 'disagreements': int((a != b).sum()),
                             'both_wrong': int(((a != y) & (b != y)).sum())})
    # Any deterministic text-only classifier must make at least this many
    # stored-label disagreements, regardless of model quality or training.
    counts = defaultdict(Counter)
    for row in test:
        counts[row['text']][row['label']] += 1
    floor = sum(sum(c.values()) - max(c.values()) for c in counts.values())
    return {'models': results, 'pairwise': pairwise,
            'test_text_only_stored_label_error_floor': floor,
            'test_label_counts': dict(Counter(row['label'] for row in test))}


def analyze_classification_comparison(data_dir='data', *, frozen_path=FROZEN_INPUT):
    quality = check_data(data_dir)
    report = {'schema_version': 1, 'protocol': PROTOCOL, 'ok': quality['ok'],
              'status': quality['status'], 'quality': quality, 'analysis': None}
    if not quality['ok']:
        return report
    try:
        frozen = json.loads(Path(frozen_path).read_text(encoding='utf-8'))
        with (Path(data_dir) / 'texts.csv').open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream, strict=True))
        partitions = split_text_groups(rows)
        selected = validate_frozen_grid(frozen, rows, partitions)
        evaluated = evaluate_comparison(partitions, selected)
        report['analysis'] = {
            'frozen_report_sha256': _fingerprint(frozen),
            'source_content_sha256': frozen['analysis']['source_content_sha256'],
            'environment': frozen['analysis']['environment'],
            'comparison_implementation_sha256': hashlib.sha256(
                Path(__file__).read_text(encoding='utf-8').encode('utf-8')).hexdigest(),
            'split': frozen['analysis']['split'],
            'frozen_selection': frozen['analysis']['selection'],
            'protocol': {'fit': 'train only', 'validation_reproduction_before_test': True,
                         'test_selection': False, 'class_order': list(LABELS),
                         'matrix_axes': 'rows=stored labels; columns=predictions', 'zero_division': 0},
            **evaluated,
        }
        report['status'] = 'warn'  # historical holdout exposure and unresolved labels
    except (OSError, UnicodeError, csv.Error, KeyError, TypeError, ValueError,
            FloatingPointError, IndexError) as error:
        report.update(ok=False, status='fail',
                      error=f'Cannot reproduce frozen comparison ({type(error).__name__}).')
    return report


def classification_comparison_markdown(report):
    lines = ['# 固定分类对照与误差分析', '']
    if not report['ok'] or report['analysis'] is None:
        return '\n'.join(lines + ['实验未完整完成，不报告部分测试成绩。', ''])
    analysis = report['analysis']
    lines += ['仅复核上次网格中已选定的四个配置；全部验证成绩复现后才生成测试预测。',
              '仅训练集拟合，不合并重训，不按测试成绩选参或排名。', '',
              '| 模型 | 冻结候选 | 测试 Accuracy | 测试 Macro-F1 | 标签不一致数 |',
              '|---|---|---|---|---|']
    for name in FAMILIES:
        row = analysis['models'][name]
        lines.append(f"| {name} | {row['candidate_id']} | {row['test']['accuracy']:.6f} | "
                     f"{row['test']['macro_f1']:.6f} | {row['error_analysis']['errors']} |")
    for name in FAMILIES:
        row = analysis['models'][name]
        lines += ['', f'## {name}', '',
                  '混淆矩阵：行是存储标签，列是预测标签；固定四类，不随出现情况变化。', '',
                  '| 真实 \\ 预测 | ' + ' | '.join(LABELS) + ' |', '|---|---|---|---|---|']
        for label, values in zip(LABELS, row['test']['confusion_matrix']):
            lines.append('| ' + label + ' | ' + ' | '.join(map(str, values)) + ' |')
        lines += ['', '| 类别 | Precision | Recall | F1 | Support |', '|---|---|---|---|---|']
        for label in LABELS:
            score = row['test']['per_class'][label]
            lines.append(f"| {label} | {score['precision']:.6f} | {score['recall']:.6f} | "
                         f"{score['f1']:.6f} | {score['support']} |")
        err = row['error_analysis']
        lines += ['', f"同文异标签覆盖 {err['conflicting_text_rows']} 行，其中标签不一致 "
                  f"{err['errors_in_conflicting_text_rows']} 行。",
                  f"未知特征出现占比 {row['coverage']['unknown_rate']:.6f}，"
                  f"全零特征 {row['coverage']['zero_feature_rows']} 行。", '',
                  '| label_source | 行数 | 标签不一致数 |', '|---|---|---|']
        for source, values in sorted(err['by_label_source'].items()):
            lines.append(f"| {source} | {values['rows']} | {values['errors']} |")
        lines += ['', '标签不一致样本编号：' + ', '.join(err['error_text_ids']) + '。']
    lines += ['', '## 模型间预测差异', '', '| 模型对 | 预测不同数 | 同时不一致数 |', '|---|---|---|']
    for row in analysis['pairwise']:
        lines.append(f"| {row['left']} / {row['right']} | {row['disagreements']} | {row['both_wrong']} |")
    lines += ['', '## 解释范围', '',
              f"测试集同一正文的标签冲突使任何确定性纯文本分类器至少产生 "
              f"{analysis['test_text_only_stored_label_error_floor']} 条存储标签不一致；"
              '这是按测试集同文标签多数计算的理论下界，不是训练出的分类器或真实性能。', '',
              '上述“错误”仅表示预测与存储标签不一致，并非已由人工裁决的语义错误。'
              'label_source 是生成来源标记，不是人工标注质量或真实噪声结论。'
              '未知片段比例、冲突分组与错误的同时出现不能证明因果。', '',
              '原始数据和旧报告保持不变；JSON 保留全部测试预测编号及未舍入指标，'
              '表格仅展示六位小数。分母为零的逐类指标记为 0，Macro-F1 固定平均四类。', '',
              '当前测试集在历史实验中已经使用；本报告不是新的独立最终评估，'
              '不通过历史分数差声称改进。精确正文隔离不排除近似模板或语义重复。'
              '如据本报告调整模型，需新增最终留出数据；人工复标与语义错误裁决仍待完成。', '']
    return '\n'.join(lines)
