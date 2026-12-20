"""Describe observed markers and label conflicts without inferring ground truth."""
from collections import Counter, defaultdict
import csv
import hashlib
from io import StringIO
from pathlib import Path
from statistics import mean, median

from ml.quality import SCHEMAS, check_data


def _rate(numerator, denominator):
    return numerator / denominator if denominator else None


def _cohort(rows, users, items):
    dwell = [int(row['dwell_sec']) for row in rows]
    active_users = {row['user_id'] for row in rows}
    active_items = {row['item_id'] for row in rows}
    return {
        'rows': len(rows), 'active_users': len(active_users), 'active_items': len(active_items),
        'users_without_interactions': len(users - active_users),
        'items_without_interactions': len(items - active_items),
        'dwell_sec': {
            'min': min(dwell) if dwell else None, 'max': max(dwell) if dwell else None,
            'mean': mean(dwell) if dwell else None, 'median': median(dwell) if dwell else None,
        },
    }


def _marker_groups(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return {
        value: {
            'rows': len(group),
            'marked': sum(int(row['is_noise']) for row in group),
            'unmarked': sum(1 - int(row['is_noise']) for row in group),
            'marked_rate': _rate(sum(int(row['is_noise']) for row in group), len(group)),
        }
        for value, group in sorted(groups.items())
    }


def _text_profile(rows):
    sources = defaultdict(list)
    exact_texts = defaultdict(list)
    for row in rows:
        sources[row['label_source']].append(row)
        exact_texts[row['text']].append(row)
    conflicts = [group for group in exact_texts.values()
                 if len({row['label'] for row in group}) > 1]
    minimum_disagreements = sum(
        len(group) - max(Counter(row['label'] for row in group).values())
        for group in exact_texts.values())
    return {
        'rows': len(rows),
        'by_source': {
            source: {
                'rows': len(group), 'share': _rate(len(group), len(rows)),
                'label_counts': dict(sorted(Counter(row['label'] for row in group).items())),
            }
            for source, group in sorted(sources.items())
        },
        'exact_duplicates': {
            'unique_texts': len(exact_texts),
            'repeated_groups': sum(len(group) > 1 for group in exact_texts.values()),
            'duplicate_rows_beyond_first': len(rows) - len(exact_texts),
            'conflicting_groups': len(conflicts),
            'rows_in_conflicting_groups': sum(map(len, conflicts)),
            'minimum_disagreements_with_one_label_per_exact_text': minimum_disagreements,
            'minimum_disagreement_rate': _rate(minimum_disagreements, len(rows)),
            'conflict_examples': [
                {'text_ids': sorted(row['text_id'] for row in group)[:5],
                 'rows': len(group),
                 'label_counts': dict(sorted(Counter(row['label'] for row in group).items()))}
                for group in sorted(conflicts, key=lambda group: min(row['text_id'] for row in group))[:5]
            ],
        },
    }


def analyze_noise(data_dir='data'):
    """Analyze validated CSVs; warnings are retained, errors suppress analysis.

    Dropping marker=1 is a hypothetical sensitivity check, not a cleaned dataset
    or a recommendation-quality experiment. Exact-text grouping uses verbatim
    strings, without normalization. Neither marker nor source is ground truth.
    """
    directory = Path(data_dir)
    quality = check_data(directory)
    report = {
        'schema_version': 1, 'ok': quality['ok'], 'status': quality['status'],
        'quality': quality, 'input_sha256': {}, 'analysis': None,
        'notes': [
            'Baseline gen_interactions randomly marks floor(0.05 * N) existing rows; it does not corrupt them.',
            'Unmarked rows are not certified clean. Dropping marked rows measures coverage only, not model quality.',
            'Baseline gen_texts uses a 0.08 replacement probability, replaces text with another label template, '
            'and keeps the original label. groupB is a source marker, not an independent annotation or verified error.',
            'Source shares are observed proportions, not measured true noise rates; no agreement score is inferred.',
            'Exact-text conflicts mean one text has multiple stored labels; they do not identify which label is correct.',
            'Minimum disagreement is sum(group size - largest label count), divided by all text rows for the rate. '
            'It is a constraint on assigning one label per exact string, not an estimated true label-error rate.',
            'Empty denominators and empty numeric summaries are null. Rates are fractions in [0, 1].',
        ],
    }
    if not quality['ok']:
        return report
    tables = {}
    try:
        for table in SCHEMAS:
            path = directory / f'{table}.csv'
            payload = path.read_bytes()
            report['input_sha256'][path.name] = hashlib.sha256(payload).hexdigest()
            with StringIO(payload.decode('utf-8'), newline='') as stream:
                tables[table] = list(csv.DictReader(stream, strict=True))
    except (OSError, UnicodeError, csv.Error):
        # If inputs change after validation, do not emit a partial analysis.
        report.update(ok=False, status='fail', input_sha256={},
                      read_error='Inputs became unreadable after validation; retry with a stable dataset.')
        return report
    rows = tables['interactions']
    marked = [row for row in rows if int(row['is_noise']) == 1]
    unmarked = [row for row in rows if int(row['is_noise']) == 0]
    users = {row['user_id'] for row in tables['users']}
    items = {row['item_id'] for row in tables['items']}
    categories = {row['item_id']: row['category'] for row in tables['items']}
    all_cohort = _cohort(rows, users, items)
    retained = _cohort(unmarked, users, items)
    report['analysis'] = {
        'interactions': {
            'marked_rate': _rate(len(marked), len(rows)),
            'cohorts': {'all': all_cohort, 'marked': _cohort(marked, users, items),
                        'unmarked': retained},
            'hypothetical_drop_marked': {
                'removed_rows': len(marked), 'retained_rate': _rate(len(unmarked), len(rows)),
                'new_users_without_interactions': all_cohort['active_users'] - retained['active_users'],
                'new_items_without_interactions': all_cohort['active_items'] - retained['active_items'],
            },
            'by_action': _marker_groups(rows, lambda row: row['action']),
            'by_device': _marker_groups(rows, lambda row: row['device']),
            'by_hour': _marker_groups(rows, lambda row: f"{int(row['hour']):02d}"),
            'by_category': _marker_groups(rows, lambda row: categories[row['item_id']]),
        },
        'texts': _text_profile(tables['texts']),
    }
    return report
