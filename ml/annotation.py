"""Blind exact-text sampling and complete-pair agreement, without synthetic raters."""
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path
import random


LABELS = ('normal', 'ad', 'abuse', 'privacy')
FIELDS = ('text_id', 'text', 'text_sha256', 'label')


class AnnotationError(ValueError):
    """An input cannot support the requested annotation workflow."""


def _digest(payload):
    return hashlib.sha256(payload).hexdigest()


def _read(path):
    try:
        return Path(path).read_bytes()
    except OSError as error:
        raise AnnotationError(f'Cannot read {Path(path).name} ({type(error).__name__}).') from error


def _csv(payload, fields):
    try:
        reader = csv.reader(StringIO(payload.decode('utf-8-sig'), newline=''), strict=True)
        header = next(reader, [])
        if len(header) != len(set(header)) or set(header) != set(fields):
            raise AnnotationError('CSV must contain exactly these columns: ' + ', '.join(fields))
        rows = []
        for number, values in enumerate(reader, 2):
            if len(values) != len(header):
                raise AnnotationError(f'CSV field count mismatch at record {number}.')
            rows.append(dict(zip(header, values)))
        return rows
    except (UnicodeError, csv.Error) as error:
        raise AnnotationError(f'Cannot parse UTF-8 CSV ({type(error).__name__}).') from error


def make_plan(texts_path, size=100, seed=20260101):
    """Sample unique verbatim texts uniformly; keep the smallest text_id per text."""
    if type(size) is not int or size <= 0 or type(seed) is not int:
        raise AnnotationError('Size must be a positive integer and seed must be an integer.')
    payload = _read(texts_path)
    rows = _csv(payload, ('text_id', 'text', 'label', 'label_source'))
    ids, groups = set(), {}
    for row in rows:
        if not row['text_id'].strip() or not row['text'].strip():
            raise AnnotationError('Source text_id and text must be nonempty.')
        if row['text_id'] in ids:
            raise AnnotationError('Source text_id must be unique.')
        ids.add(row['text_id'])
        if row['text'] not in groups or row['text_id'] < groups[row['text']]['text_id']:
            groups[row['text']] = row
    if size > len(groups):
        raise AnnotationError(f'Size exceeds the {len(groups)} unique exact texts.')
    pool = sorted(groups.values(), key=lambda row: row['text_id'])
    selected = random.Random(seed).sample(pool, size)
    tasks = [
        {'text_id': row['text_id'], 'text': row['text'],
         'text_sha256': _digest(row['text'].encode('utf-8')), 'label': ''}
        for row in selected
    ]
    plan = {
        'schema_version': 1,
        'source_sha256': _digest(json.dumps(rows, ensure_ascii=False, sort_keys=True,
                                           separators=(',', ':')).encode('utf-8')),
        'source_fingerprint': 'SHA-256 of parsed source rows serialized as UTF-8 JSON '
                              'with ensure_ascii=False, sort_keys=True, separators=(",", ":").',
        'source_rows': len(rows), 'unique_exact_texts': len(groups),
        'size': size, 'seed': seed,
        'sampling': 'Uniform sample without replacement of unique verbatim texts; '
                    'smallest text_id represents each group; seeded task order.',
        'labels': list(LABELS),
        'tasks': [{'text_id': row['text_id'], 'text_sha256': row['text_sha256']} for row in tasks],
        'notes': [
            'This sample represents unique text templates, not the frequency distribution of all source rows.',
            'Source fingerprint uses parsed row content, ignoring a UTF-8 BOM and CSV record line endings.',
            'Existing label and label_source are withheld from both task files; do not consult source labels.',
            'Two different people should work independently before comparing or adjudicating labels.',
            'Annotator identifiers and independent work are user declarations; software cannot verify them.',
        ],
    }
    return plan, tasks


def prepare_batch(texts_path, out_dir, size=100, seed=20260101):
    """Create a new directory only; refuse to replace any existing batch."""
    plan, tasks = make_plan(texts_path, size, seed)
    target = Path(out_dir)
    try:
        if target.resolve().is_relative_to(Path(texts_path).resolve().parent):
            raise AnnotationError('Batch directory must be outside the source data directory.')
        target.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        raise AnnotationError(f'Cannot create new batch directory ({type(error).__name__}).') from error
    try:
        (target / 'manifest.json').write_text(
            json.dumps(plan, ensure_ascii=False, sort_keys=True, indent=2) + '\n',
            encoding='utf-8', newline='')
        for name in ('annotator_a.csv', 'annotator_b.csv'):
            with (target / name).open('x', encoding='utf-8-sig', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(tasks)
    except OSError as error:
        raise AnnotationError('Batch write failed; discard the incomplete batch and use a new directory.') from error
    return plan


def _labels(payload, tasks):
    rows = _csv(payload, FIELDS)
    expected = {row['text_id']: row for row in tasks}
    result = {}
    for number, row in enumerate(rows, 2):
        text_id = row['text_id']
        if text_id in result or text_id not in expected:
            raise AnnotationError(f'Duplicate or unknown text_id at record {number}.')
        if any(row[field] != expected[text_id][field] for field in ('text', 'text_sha256')):
            raise AnnotationError(f'Task text or fingerprint changed at record {number}.')
        label = row['label']
        if label and label not in LABELS:
            raise AnnotationError(f'Unsupported label at record {number}; blank or one of {LABELS} required.')
        result[text_id] = label
    if set(result) != set(expected):
        raise AnnotationError('Annotation IDs must exactly cover the manifest; leave unresolved labels blank.')
    return result


def evaluate_batch(texts_path, manifest_path, a_path, b_path, annotator_a, annotator_b):
    """Only complete, valid pairs receive metrics; source labels are never compared."""
    names = [name.strip() for name in (annotator_a, annotator_b)]
    if not all(names) or names[0].casefold() == names[1].casefold():
        raise AnnotationError('Provide two distinct nonempty annotator identifiers.')
    try:
        if Path(a_path).samefile(b_path):
            raise AnnotationError('Two annotation files must be different files.')
    except OSError as error:
        raise AnnotationError('Cannot access both annotation files.') from error
    manifest_bytes = _read(manifest_path)
    try:
        manifest = json.loads(manifest_bytes.decode('utf-8'))
        if not isinstance(manifest, dict):
            raise AnnotationError('Manifest must be an object.')
        plan, tasks = make_plan(texts_path, manifest['size'], manifest['seed'])
    except (UnicodeError, ValueError, KeyError, TypeError) as error:
        raise AnnotationError('Invalid manifest or source; prepare a new batch from valid input.') from error
    if manifest != plan:
        raise AnnotationError('Manifest or source changed; prepare a new batch before annotation.')
    a_bytes, b_bytes = _read(a_path), _read(b_path)
    a, b = _labels(a_bytes, tasks), _labels(b_bytes, tasks)
    count = len(tasks)
    paired = sum(bool(a[key] and b[key]) for key in a)
    report = {
        'schema_version': 1, 'ok': True,
        'status': 'complete' if paired == count else 'needs_annotations',
        'source_sha256': plan['source_sha256'],
        'manifest_sha256': _digest(manifest_bytes),
        'annotation_sha256': {'a': _digest(a_bytes), 'b': _digest(b_bytes)},
        'annotators': {'a': names[0], 'b': names[1]},
        'sample_size': count,
        'coverage': {'completed_a': sum(bool(value) for value in a.values()),
                     'completed_b': sum(bool(value) for value in b.values()), 'paired': paired},
        'metrics': None,
        'notes': plan['notes'] + [
            'Blank labels are pending; no partial-case agreement score is reported.',
            'Agreement is not accuracy. Rater independence cannot be established from these files.',
            'Cohen kappa = (observed - expected) / (1 - expected), using marginal label frequencies. '
            'Kappa is null when expected agreement is 1.',
            'Disagreement IDs identify tasks for later adjudication; original source labels remain unchanged.',
        ],
    }
    if paired != count:
        return report
    index = {label: position for position, label in enumerate(LABELS)}
    matrix = [[0] * len(LABELS) for _ in LABELS]
    disagreements = []
    for key in sorted(a):
        matrix[index[a[key]]][index[b[key]]] += 1
        if a[key] != b[key]:
            disagreements.append(key)
    agreements = sum(matrix[i][i] for i in range(len(LABELS)))
    a_counts = [sum(row) for row in matrix]
    b_counts = [sum(row[i] for row in matrix) for i in range(len(LABELS))]
    expected_numerator = sum(x * y for x, y in zip(a_counts, b_counts))
    denominator = count * count - expected_numerator
    report['metrics'] = {
        'labels': list(LABELS), 'matrix_rows': 'annotator_a', 'matrix_columns': 'annotator_b',
        'confusion_matrix': matrix, 'agreements': agreements, 'disagreements': count - agreements,
        'observed_agreement': agreements / count,
        'expected_agreement': expected_numerator / (count * count),
        'cohen_kappa': (agreements * count - expected_numerator) / denominator if denominator else None,
        'kappa_undefined_reason': 'Expected agreement is 1.' if not denominator else None,
        'disagreement_text_ids': disagreements,
    }
    return report
