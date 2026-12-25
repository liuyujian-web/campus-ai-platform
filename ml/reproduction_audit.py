"""Fixed offline regression audit; never regenerate reports in their original paths."""
from dataclasses import dataclass
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile


PROTOCOL = 'project_reproduction_audit_v1'
ROOT = Path(__file__).resolve().parents[1]
TREES = ('data', 'reports', 'app', 'ml', 'scripts', 'tests')
CONFIGS = ('requirements.txt', 'requirements.lock.txt', 'requirements-plots.txt', '.env.example')


@dataclass(frozen=True)
class Evidence:
    name: str
    artifacts: tuple[str, ...]
    producer: str | None
    tests: tuple[str, ...]
    scope: str = 'regression_covered_not_individual_execution_attestation'


def pair(stem):
    return (f'reports/{stem}.json', f'reports/{stem}.md')


CATALOG = (
    Evidence('data_quality', ('reports/data_quality.json',), 'scripts/check_data.py', ('tests/test_quality.py',)),
    Evidence('noise', ('reports/noise.json',), 'scripts/analyze_noise.py', ('tests/test_noise.py',)),
    Evidence('annotations', ('reports/annotation_status.json', 'reports/annotation_tasks/manifest.json',
        'reports/annotation_tasks/annotator_a.csv', 'reports/annotation_tasks/annotator_b.csv'),
        'scripts/annotations.py', ('tests/test_annotation.py',), 'pending_human_annotations'),
    Evidence('context', ('reports/context.json',), 'scripts/analyze_context.py', ('tests/test_context.py',)),
    Evidence('text_features', ('reports/text_features.json',), 'scripts/analyze_text_features.py', ('tests/test_text_features.py',)),
    Evidence('text_split', ('reports/text_split.json',), 'scripts/analyze_text_split.py', ('tests/test_text_split.py',)),
    Evidence('grouped_classification', pair('supervised_grouped'), 'ml/train.py', ('tests/test_text_split.py',)),
    Evidence('logreg', ('reports/logreg_optimizer.json',), 'scripts/analyze_logreg.py', ('tests/test_logreg.py',)),
    Evidence('logreg_history', ('reports/logreg_training.json',), 'scripts/record_logreg_training.py', ('tests/test_training_history.py',)),
    Evidence('classification_grid', pair('classification_grid'), 'scripts/run_classification_grid.py', ('tests/test_classification_grid.py',)),
    Evidence('classification_comparison', pair('classification_comparison'), 'scripts/compare_classifiers.py', ('tests/test_classification_comparison.py',)),
    Evidence('cluster_initialization', pair('cluster_initialization'), 'scripts/analyze_cluster_initialization.py', ('tests/test_cluster.py',)),
    Evidence('cluster_empty', pair('cluster_empty'), 'scripts/analyze_cluster_empty.py', ('tests/test_cluster_empty.py',)),
    Evidence('cluster_grid', pair('cluster_grid'), 'scripts/run_cluster_grid.py', ('tests/test_cluster_grid.py',)),
    Evidence('cluster_profiles', pair('cluster_profiles'), 'scripts/analyze_cluster_profiles.py', ('tests/test_cluster_profiles.py',)),
    Evidence('mf', pair('mf_optimizer'), 'scripts/analyze_mf.py', ('tests/test_mf.py',)),
    Evidence('social_mf', pair('social_mf_optimizer'), 'scripts/analyze_social_mf.py', ('tests/test_social_mf.py',)),
    Evidence('recommendation_evaluation', pair('recommendation_evaluation'), 'scripts/evaluate_recommendations.py', ('tests/test_recommendation_report.py',)),
    Evidence('recommendation_grid', pair('recommendation_grid'), 'scripts/run_recommendation_grid.py', ('tests/test_recommendation_grid.py',)),
    Evidence('recommendation_ablation', pair('recommendation_ablation'), 'scripts/analyze_recommendation_ablation.py', ('tests/test_recommendation_ablation.py',)),
    Evidence('recommendation_explanations', pair('recommendation_explanations'), 'scripts/analyze_recommendation_explanations.py', ('tests/test_recommendation_explanations.py',)),
    Evidence('moderation_challenges', pair('moderation_adversarial_mock_v1/report'), 'scripts/run_moderation_challenges.py',
        ('tests/test_moderation_challenges.py',), 'mock_challenges_not_real_model_quality'),
    Evidence('moderation_reference', pair('moderation_evaluation_pending_v1/report'), 'scripts/evaluate_moderation.py',
        ('tests/test_moderation_evaluation.py',), 'pending_reference_not_model_metrics'),
    Evidence('cache_performance', pair('recommendation_cache_performance_v1/report'), 'scripts/benchmark_recommendation.py',
        ('tests/test_recommendation_benchmark.py',), 'saved_samples_checked_not_new_timing_reproduction'),
    Evidence('logreg_plot', ('reports/logreg_training.png',), 'scripts/plot_logreg_training.py',
        ('tests/test_training_history.py',), 'plot_regression_not_pixel_equality'),
    Evidence('cluster_plot', ('reports/cluster_grid.png',), 'scripts/plot_cluster_grid.py',
        ('tests/test_cluster_profiles.py',), 'plot_regression_not_pixel_equality'),
    Evidence('historical', tuple(f'reports/{name}.{ext}'
        for name in ('supervised', 'cluster', 'recommend', 'llm') for ext in ('json', 'md')),
        'scripts/run_all.sh', (), 'preserve_only_do_not_rerun_over_current_reports'),
    Evidence('teacher_reference', tuple(f'reports/teacher_reference/{name}.{ext}'
        for name in ('supervised', 'cluster', 'recommend', 'llm') for ext in ('json', 'md')),
        None, (), 'imported_baseline_preserve_only_no_current_reproduction_entry'),
)


def fingerprint(root, exclude):
    """Include added/deleted files, skip bytecode, reject linked/escaped inputs."""
    result = {}
    for tree in TREES:
        base = root / tree
        if not base.is_dir() or base.is_symlink():
            raise ValueError('Missing or linked input tree.')
        for path in sorted(base.rglob('*')):
            if path.is_relative_to(exclude) or '__pycache__' in path.parts:
                continue
            if path.is_symlink() or not path.resolve().is_relative_to(root):
                raise ValueError('Linked input is not supported.')
            if path.is_file() and path.suffix not in ('.pyc', '.pyo'):
                result[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    for name in CONFIGS:
        path = root / name
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError('Linked configuration is not supported.')
        result[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def inventory(root, snapshot):
    rows, mapped = [], set()
    for entry in CATALOG:
        references = entry.artifacts + entry.tests + ((entry.producer,) if entry.producer else ())
        missing = [p for p in references if p not in snapshot]
        mapped.update(entry.artifacts)
        rows.append({'id': entry.name, 'artifacts': list(entry.artifacts), 'producer': entry.producer,
                     'covered_by': list(entry.tests), 'scope': entry.scope, 'missing': missing})
    # Prior audit records are preserved, not trusted as proof of this execution.
    for name in snapshot:
        if name.startswith('reports/') and name.endswith('/report.json'):
            try:
                prior = json.loads((root / name).read_text(encoding='utf-8'))
                if isinstance(prior, dict) and prior.get('protocol') == PROTOCOL:
                    mapped.update((name, name.removesuffix('.json') + '.md'))
            except (ValueError, OSError):
                pass
    unknown = sorted(p for p in snapshot if p.startswith('reports/') and p not in mapped)
    return {'groups': rows, 'unmapped_reports': unknown,
            'complete': not unknown and all(not row['missing'] for row in rows)}


def jobs():
    return (
        ('data_quality', [sys.executable, 'scripts/check_data.py']),
        ('python_suite', [sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v']),
        ('frontend_security', ['node', 'tests/test_frontend.cjs']),
        ('frontend_states', ['node', 'tests/test_frontend_states.cjs']),
        ('recommendation_view', ['node', 'tests/test_recommendation_view.cjs']),
    )


def execute(command, *, cwd, env):
    return subprocess.run(command, cwd=cwd, env=env, capture_output=True, timeout=1800)


def check_job(name, command, root, env, executor):
    row = {'id': name, 'command': ['python' if command[0] == sys.executable else command[0], *command[1:]],
           'status': 'failed', 'returncode': None, 'test_count': None, 'skipped': None}
    try:
        result = executor(command, cwd=root, env=env)
        output = result.stdout + result.stderr
        row.update(returncode=result.returncode, output_sha256=hashlib.sha256(output).hexdigest())
        if result.returncode != 0:
            row['reason'] = 'nonzero_exit'
        elif name == 'data_quality':
            actual = json.loads(result.stdout)
            expected = json.loads((root / 'reports/data_quality.json').read_text(encoding='utf-8'))
            if actual == expected and actual.get('ok') is True:
                row['status'] = 'passed'
            else:
                row['reason'] = 'quality_report_mismatch'
        elif name == 'python_suite':
            text = output.decode('utf-8', errors='replace')
            count = re.search(r'(?m)^Ran (\d+) tests? in ', text)
            skipped = re.search(r'\bskipped=(\d+)', text)
            row.update(test_count=int(count[1]) if count else None, skipped=int(skipped[1]) if skipped else 0)
            if count and int(count[1]) > 0 and re.search(r'(?m)^OK\s*$', text) and not row['skipped']:
                row['status'] = 'passed'
            else:
                row.update(status='incomplete', reason='suite_summary_missing_or_not_unqualified_ok')
        else:
            row['status'] = 'passed'
    except subprocess.TimeoutExpired:
        row['reason'] = 'check_timeout'
    except (OSError, ValueError, TypeError):
        row['reason'] = 'check_unavailable_or_invalid_output'
    return row


def new_target(root, output):
    raw = Path(output).absolute()
    target = raw.resolve()
    if (raw.is_symlink() or target.exists() or target.parent not in (root / 'runtime', root / 'reports')
            or not target.is_relative_to(root)):
        raise ValueError('Use a new direct child of project runtime/ or reports/.')
    return target


def environment():
    versions = {}
    for package in ('numpy', 'fastapi', 'pydantic', 'uvicorn', 'matplotlib'):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return {'python': platform.python_version(), 'system': platform.system(),
            'packages': versions, 'node_available': shutil.which('node') is not None}


def run_audit(output, *, run_tests=False, root=ROOT, executor=execute, progress=lambda name: None):
    root = Path(root).resolve()
    target = new_target(root, output)
    before = fingerprint(root, target)
    catalog = inventory(root, before)
    target.mkdir(parents=True, exist_ok=False)
    checks = []
    if run_tests:
        with tempfile.TemporaryDirectory(prefix='campus-audit-', ignore_cleanup_errors=True) as scratch:
            env = {k: v for k, v in os.environ.items() if not k.startswith('LLM_')}
            env.update(LLM_BACKEND='mock', CAMPUS_DB_PATH=str(Path(scratch) / 'isolated.sqlite3'),
                       PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1')
            for name, command in jobs():
                progress(name)
                checks.append(check_job(name, command, root, env, executor))
    try:
        after = fingerprint(root, target)
        changed = sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p))
        intact = not changed
    except (OSError, ValueError):
        after, changed, intact = None, [], False
    passed = run_tests and catalog['complete'] and intact and all(c['status'] == 'passed' for c in checks)
    report = {'protocol': PROTOCOL, 'status': 'passed' if passed else
              'inventory_only' if not run_tests and catalog['complete'] and intact else 'failed',
              'regression_verified': bool(passed), 'delivery_approved': False,
              'environment': environment(), 'inventory': catalog, 'checks': checks,
              'check_summary': {'planned': len(jobs()) if run_tests else 0, 'executed': len(checks),
                                'passed': sum(c['status'] == 'passed' for c in checks)},
              'inputs_before': before, 'inputs_after': after, 'inputs_unchanged': intact, 'changed_paths': changed,
              'limitations': ['Catalog links are declared coverage, not individual artifact execution attestations.',
                  'Historical reports and PNG pixels are not regenerated; saved P95 is not rerun or promised.',
                  'Mock and loopback tests do not evaluate a real model, human annotations, or browser accessibility.',
                  'No production authentication, deployment acceptance, or new final holdout is approved.',
                  'Hashes detect local byte changes; they do not authenticate provenance or prevent transient changes.',
                  'Only listed input trees/configs are compared; runtime databases, docs and Git metadata are excluded.']}
    (target / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True,
                                                 allow_nan=False) + '\n', encoding='utf-8', newline='')
    (target / 'report.md').write_text(audit_markdown(report), encoding='utf-8', newline='')
    return report


def audit_markdown(report):
    lines = ['# 项目复现审查记录', '', f"状态：`{report['status']}`；回归验证：{report['regression_verified']}；交付批准：False。", '',
             '状态通过只表示本次固定检查通过，不表示全部实验或人工验收完成。', '',
             '| 检查 | 状态 | Python测试数 |', '|---|---|---|']
    for row in report['checks']:
        lines.append(f"| {row['id']} | {row['status']} | {row['test_count']} |")
    lines += ['', f"受保护输入文件数：{len(report['inputs_before'])}；前后字节一致：{report['inputs_unchanged']}。", '',
              '完整SHA-256清单、每项退出码和未映射/缺失文件见JSON；不保存子进程原始输出或环境密钥。', '',
              '| 报告组 | 生产入口（仅索引，不自动执行） | 范围 |', '|---|---|---|']
    for row in report['inventory']['groups']:
        producer = row['producer'] or '教师基线导入，无当前复现入口'
        lines.append(f"| {row['id']} | {producer} | {row['scope']} |")
    lines += ['', '## 限制', ''] + [f'- {note}' for note in report['limitations']]
    return '\n'.join(lines) + '\n'
