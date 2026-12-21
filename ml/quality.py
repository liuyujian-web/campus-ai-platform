'''Read-only validation of the six synthetic experiment CSV tables.'''
import csv
from collections import Counter
from datetime import datetime
import math
from pathlib import Path


SCHEMAS = {
    'users': ('user_id', 'age', 'dept', 'device', 'group_id', 'signup_day'),
    'items': ('item_id', 'title', 'category', 'owner_id', 'created_ts'),
    'social': ('src', 'dst', 'weight'),
    'interactions': ('user_id', 'item_id', 'ts', 'hour', 'device',
                     'action', 'dwell_sec', 'is_noise'),
    'texts': ('text_id', 'text', 'label', 'label_source'),
    'context': ('user_id', 'item_id', 'hour', 'device', 'is_weekend'),
}
DEVICES = {'android', 'ios', 'web'}
ENUMS = {
    ('users', 'device'): DEVICES,
    ('items', 'category'): {'课程资料', '社团活动', '二手交易', '失物招领', '讲座信息'},
    ('interactions', 'device'): DEVICES,
    ('interactions', 'action'): {'click', 'collect'},
    ('texts', 'label'): {'normal', 'ad', 'abuse', 'privacy'},
    ('texts', 'label_source'): {'groupA', 'groupB'},
    ('context', 'device'): DEVICES,
}
INTEGER_RANGES = {
    ('users', 'age'): (1, 120),
    ('users', 'group_id'): (0, None),
    ('users', 'signup_day'): (1, None),
    ('items', 'created_ts'): (0, None),
    ('interactions', 'hour'): (0, 23),
    ('interactions', 'dwell_sec'): (0, None),
    ('interactions', 'is_noise'): (0, 1),
    ('context', 'hour'): (0, 23),
    ('context', 'is_weekend'): (0, 1),
}


class _Audit:
    def __init__(self):
        self.issues = {}
        self.tables = {}

    def add(self, table, code, message, row=None, column=None, severity='error'):
        key = (table, code, column, severity)
        issue = self.issues.setdefault(key, {
            'table': table, 'code': code, 'column': column,
            'severity': severity, 'message': message, 'count': 0, 'sample_rows': [],
        })
        issue['count'] += 1
        if row is not None and len(issue['sample_rows']) < 5:
            issue['sample_rows'].append(row)

    def read(self, directory, table):
        self.tables[table] = {'rows': None}
        try:
            with (directory / f'{table}.csv').open(encoding='utf-8', newline='') as stream:
                reader = csv.reader(stream, strict=True)
                header = next(reader, [])
                records = list(reader)
        except (OSError, UnicodeError, csv.Error) as error:
            self.add(table, 'csv_read_error', f'Cannot read UTF-8 CSV ({type(error).__name__}).')
            return None
        self.tables[table]['rows'] = len(records)
        missing = sorted(set(SCHEMAS[table]) - set(header))
        if missing:
            self.add(table, 'missing_columns', 'Missing required columns: ' + ', '.join(missing), row=1)
        duplicate = len(header) != len(set(header))
        if duplicate:
            self.add(table, 'duplicate_columns', 'Column names must be unique.', row=1)
        extra = sorted(set(header) - set(SCHEMAS[table]))
        if extra:
            self.add(table, 'extra_columns', 'Unused columns: ' + ', '.join(extra),
                     row=1, severity='warning')
        bad_width = False
        for number, values in enumerate(records, 2):
            if len(values) != len(header):
                bad_width = True
                self.add(table, 'row_width', 'Field count differs from the header.', row=number)
        if missing or duplicate or bad_width:
            return None
        if not records and table in {'users', 'items', 'interactions', 'texts'}:
            self.add(table, 'empty_table', 'Training requires a nonempty table.')
        return [dict(zip(header, values)) for values in records]

    def fields(self, table, rows):
        for number, row in enumerate(rows, 2):
            for column in SCHEMAS[table]:
                value = row[column]
                if not value.strip():
                    self.add(table, 'empty_value', 'Required value is empty.', number, column)
                    continue
                allowed = ENUMS.get((table, column))
                if allowed is not None and value not in allowed:
                    self.add(table, 'invalid_enum', 'Value is outside the supported vocabulary.',
                             number, column)
                bounds = INTEGER_RANGES.get((table, column))
                if bounds is not None:
                    parsed = _integer(value)
                    low, high = bounds
                    valid = parsed is not None and parsed >= low and (high is None or parsed <= high)
                    if not valid:
                        self.add(table, 'invalid_integer',
                                 f'Expected integer in [{bounds[0]}, {bounds[1]}] (None is unbounded).',
                                 number, column)
            if table == 'social' and row['weight'].strip():
                try:
                    weight = float(row['weight'])
                    valid = math.isfinite(weight) and 0 < weight <= 1
                except ValueError:
                    valid = False
                if not valid:
                    self.add(table, 'invalid_weight', 'Expected finite weight in (0, 1].',
                             number, 'weight')

    def unique(self, table, rows, columns, unordered=False):
        seen = set()
        for number, row in enumerate(rows, 2):
            key = tuple(row[column] for column in columns)
            if not all(value.strip() for value in key):
                continue
            if unordered:
                key = tuple(sorted(key))
            if key in seen:
                self.add(table, 'duplicate_key', 'Duplicate key: ' + ', '.join(columns), number)
            seen.add(key)

    def references(self, table, rows, column, target_ids):
        for number, row in enumerate(rows, 2):
            if row[column].strip() and row[column] not in target_ids:
                self.add(table, 'unknown_reference', 'Referenced ID does not exist.', number, column)


def _integer(value):
    try:
        return int(value)
    except ValueError:
        return None


def _timestamp(value):
    try:
        parsed = datetime.strptime(value, '%Y-%m-%d %H:%M:%S')
        return parsed if parsed.strftime('%Y-%m-%d %H:%M:%S') == value else None
    except ValueError:
        return None


def _check_times(audit, tables):
    interactions = tables['interactions']
    context = tables['context']
    if interactions is None:
        return
    if context is not None and len(context) != len(interactions):
        audit.add('context', 'row_count_mismatch', 'Row count must equal interactions.csv.')
    for index, row in enumerate(interactions):
        number = index + 2
        timestamp = _timestamp(row['ts'])
        if timestamp is None and row['ts'].strip():
            audit.add('interactions', 'invalid_timestamp',
                      'Expected a valid YYYY-MM-DD HH:MM:SS timestamp.', number, 'ts')
        hour = _integer(row['hour'])
        if timestamp is not None and hour is not None and hour != timestamp.hour:
            audit.add('interactions', 'hour_mismatch',
                      'Hour differs from the timestamp.', number, 'hour')
        if context is None or index >= len(context):
            continue
        ctx = context[index]
        if any(ctx[column] != row[column] for column in ('user_id', 'item_id', 'hour', 'device')):
            audit.add('context', 'row_alignment', 'Row does not match the corresponding interaction.', number)
            continue
        weekend = _integer(ctx['is_weekend'])
        if timestamp is not None and weekend in (0, 1):
            if weekend != int(timestamp.weekday() >= 5):
                audit.add('context', 'weekend_mismatch',
                          'Weekend flag differs from the calendar date; rebuild context from interactions.',
                          number, 'is_weekend', severity='warning')


def check_data(data_dir='data'):
    '''Return a deterministic JSON-compatible report; never modify input files.

    Row numbers count CSV records, starting with header 1 (not physical lines
    when quoted text contains newlines). Broken-schema tables are not used for
    dependent checks. No raw text, current time or absolute path enters reports.
    '''
    audit = _Audit()
    tables = {table: audit.read(Path(data_dir), table) for table in SCHEMAS}
    for table, rows in tables.items():
        if rows is not None:
            audit.fields(table, rows)
    for table, column, prefix in (('users', 'user_id', 'u'), ('items', 'item_id', 'i'),
                                  ('texts', 'text_id', None)):
        rows = tables[table]
        if rows is None:
            continue
        audit.unique(table, rows, (column,))
        if prefix is not None:
            expected = {f'{prefix}{index + 1:04d}' for index in range(len(rows))}
            if {row[column] for row in rows} != expected:
                audit.add(table, 'noncontiguous_ids',
                          'Matrix construction requires consecutive IDs starting at ' + prefix + '0001.',
                          column=column)
    for table, columns, unordered in (('interactions', ('user_id', 'item_id'), False),
                                       ('social', ('src', 'dst'), True)):
        if tables[table] is not None:
            audit.unique(table, tables[table], columns, unordered)
    for target, id_column, links in (
        ('users', 'user_id', (('items', 'owner_id'), ('social', 'src'), ('social', 'dst'),
                              ('interactions', 'user_id'), ('context', 'user_id'))),
        ('items', 'item_id', (('interactions', 'item_id'), ('context', 'item_id'))),
    ):
        if tables[target] is not None:
            ids = {row[id_column] for row in tables[target]}
            for table, column in links:
                if tables[table] is not None:
                    audit.references(table, tables[table], column, ids)
    for number, edge in enumerate(tables['social'] or [], 2):
        if edge['src'].strip() and edge['src'] == edge['dst']:
            audit.add('social', 'self_edge', 'Social edges must connect different users.', number)
    _check_times(audit, tables)

    statistics = {}
    if tables['interactions'] is not None:
        interactions = tables['interactions']
        statistics['noise_marked_interactions'] = sum(_integer(row['is_noise']) == 1 for row in interactions)
        for table, column in (('users', 'user_id'), ('items', 'item_id')):
            if tables[table] is not None:
                active = {row[column] for row in interactions}
                statistics[table + '_without_interactions'] = sum(
                    row[column] not in active for row in tables[table])
    if tables['texts'] is not None:
        for column in ('label', 'label_source'):
            counts = Counter(row[column] for row in tables['texts'])
            statistics[column + '_counts'] = dict(sorted(counts.items()))
        statistics['duplicate_text_rows'] = len(tables['texts']) - len(
            {row['text'] for row in tables['texts']})
    issues = sorted(audit.issues.values(), key=lambda item: (
        item['table'], item['code'], item['column'] or '', item['severity']))
    errors = sum(item['count'] for item in issues if item['severity'] == 'error')
    warnings = sum(item['count'] for item in issues if item['severity'] == 'warning')
    return {
        'schema_version': 1, 'ok': errors == 0,
        'status': 'fail' if errors else ('warn' if warnings else 'pass'),
        'summary': {'error_count': errors, 'warning_count': warnings},
        'tables': audit.tables, 'statistics': statistics, 'issues': issues,
        'notes': [
            'is_noise is a synthetic marker, not an invalid-data verdict.',
            'label_source is not two independent annotations of the same text; no agreement score is inferred.',
            'Repeated text templates are counted, not automatically removed or treated as invalid.',
        ],
    }
