"""Calendar-correct interaction context and fixed, outcome-free features."""
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path

from ml.quality import check_data


DEVICES = ('android', 'ios', 'web')
FEATURE_NAMES = ('hour_sin', 'hour_cos', 'is_weekend',
                 'device_android', 'device_ios', 'device_web')


def _integer(value, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError('Expected an integer.')
    try:
        parsed = int(value)
    except ValueError as error:
        raise ValueError('Expected an integer.') from error
    if not low <= parsed <= high:
        raise ValueError('Integer outside the supported range.')
    return parsed


def build_context(interactions):
    """Derive context in event order, interpreting ts as dataset local wall time.

    There is no timezone conversion or weekend inference from time of day.
    Do not consume action, dwell_sec, is_noise or user/item IDs as features.
    """
    output = []
    for number, event in enumerate(interactions, 2):
        try:
            timestamp = datetime.strptime(event['ts'], '%Y-%m-%d %H:%M:%S')
            if timestamp.strftime('%Y-%m-%d %H:%M:%S') != event['ts']:
                raise ValueError('Noncanonical timestamp.')
            hour = _integer(event['hour'], 0, 23)
            if hour != timestamp.hour or event['device'] not in DEVICES:
                raise ValueError('Invalid hour or device.')
            if any(not isinstance(event[key], str) or not event[key].strip()
                   for key in ('user_id', 'item_id')):
                raise ValueError('Empty identifier.')
            output.append({
                'user_id': event['user_id'], 'item_id': event['item_id'], 'hour': hour,
                'device': event['device'], 'is_weekend': int(timestamp.weekday() >= 5),
            })
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f'Invalid interaction context at CSV record {number}.') from error
    return output


def build_context_features(interactions, context):
    """Return float32 (N, 6) in FEATURE_NAMES order after strict row validation.

    A fixed device vocabulary and hour sine/cosine need no fit on any data split.
    A caller must apply the same split indices to interactions and feature rows.
    """
    import numpy as np

    if len(interactions) != len(context):
        raise ValueError('Context and interactions must have equal row counts.')
    expected = build_context(interactions)
    matrix = np.empty((len(expected), len(FEATURE_NAMES)), dtype=np.float32)
    for index, (event, row) in enumerate(zip(expected, context)):
        try:
            if any(row[key] != event[key] for key in ('user_id', 'item_id', 'device')):
                raise ValueError('Context row is not aligned.')
            hour = _integer(row['hour'], 0, 23)
            weekend = _integer(row['is_weekend'], 0, 1)
            if hour != event['hour'] or weekend != event['is_weekend']:
                raise ValueError('Context does not match event time.')
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f'Invalid context at CSV record {index + 2}.') from error
        angle = 2 * np.pi * hour / 24
        matrix[index] = (np.sin(angle), np.cos(angle), weekend,
                         *(int(event['device'] == device) for device in DEVICES))
    return matrix


def analyze_context(data_dir='data'):
    """Read-only reproducible context profile; do not train or evaluate a model."""
    quality = check_data(data_dir)
    report = {
        'schema_version': 1, 'ok': quality['ok'], 'status': quality['status'],
        'quality': quality, 'analysis': None, 'input_sha256': {},
        'fingerprint_policy': 'SHA-256 of parsed CSV rows serialized as UTF-8 JSON with '
                              'ensure_ascii=False, sort_keys=True, separators=(",", ":").',
        'notes': [
            'ts is the synthetic dataset local wall-clock time; no timezone conversion is performed.',
            'Weekend means Saturday or Sunday, irrespective of hour; it does not model public holidays.',
            'legacy_hour_rule_disagreements compares the old hour >= 18 rule with the event calendar date.',
            'Feature row order equals interaction row order. Split both with the same indices.',
            'No action, dwell time, noise flag, label, user ID or item ID enters the feature matrix.',
            'These features are an interface for future experiments; current models do not consume them '
            'and no recommendation or classification improvement is claimed.',
        ],
    }
    if not quality['ok']:
        return report
    tables = {}
    try:
        for table in ('interactions', 'context'):
            with (Path(data_dir) / f'{table}.csv').open(encoding='utf-8', newline='') as stream:
                tables[table] = list(csv.DictReader(stream, strict=True))
            canonical = json.dumps(tables[table], ensure_ascii=False, sort_keys=True,
                                   separators=(',', ':')).encode('utf-8')
            report['input_sha256'][f'{table}.csv'] = hashlib.sha256(canonical).hexdigest()
        features = build_context_features(tables['interactions'], tables['context'])
    except (OSError, UnicodeError, csv.Error, ValueError) as error:
        report.update(ok=False, status='fail',
                      error=f'Cannot build validated context features ({type(error).__name__}).')
        return report
    rows = tables['context']
    weekday_counts = Counter(datetime.strptime(row['ts'], '%Y-%m-%d %H:%M:%S').weekday()
                             for row in tables['interactions'])
    report['analysis'] = {
        'rows': len(rows), 'weekend_rows': sum(int(row['is_weekend']) for row in rows),
        'weekday_rows': sum(1 - int(row['is_weekend']) for row in rows),
        'calendar_weekday_counts': {str(day): weekday_counts[day] for day in range(7)},
        'calendar_weekday_convention': 'Monday=0, Sunday=6',
        'hour_counts': {f'{hour:02d}': sum(int(row['hour']) == hour for row in rows)
                        for hour in range(24)},
        'device_counts': {device: sum(row['device'] == device for row in rows) for device in DEVICES},
        'legacy_hour_rule_disagreements': sum(
            int(row['is_weekend']) != int(int(row['hour']) >= 18) for row in rows),
        'features': {
            'names': list(FEATURE_NAMES), 'shape': list(features.shape), 'dtype': str(features.dtype),
            'columns': {
                name: {'min': float(features[:, i].min()), 'max': float(features[:, i].max())}
                for i, name in enumerate(FEATURE_NAMES)
            },
        },
    }
    return report
