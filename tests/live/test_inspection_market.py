"""Offline market inspection contracts; in-memory settings/DB, no temporary files.

Run only through tests/run_tests.py after the required test approval.
"""
import importlib.util
import json
from pathlib import Path
import types
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    'inspection_market_under_test', ROOT / 'src/live/core/inspection/market.py')
market = importlib.util.module_from_spec(SPEC)
with patch.dict('sys.modules', {'psycopg2': types.SimpleNamespace(
        connect=Mock(), Error=type('DatabaseError', (Exception,), {}))}):
    SPEC.loader.exec_module(market)


def grouped(symbol, minute, index, *, valid=1, dummy=0, incomplete=0,
            invalid_time=0, all_null=0, empty=0, bad_source=0, zero=0,
            missing=(), partial=0, count=1):
    return (symbol, minute, count, valid, dummy, incomplete, invalid_time,
            all_null, empty, bad_source, zero,
            *(int(field in missing) for field in market.FIELDS[index]), partial)


class Cursor:
    def __init__(self, rows=None, descriptors=None, error=None):
        self.rows = rows or {}
        self.descriptors = descriptors
        self.error = error
        self.calls = []
        self.result = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, query, params=None):
        self.calls.append((query, params))
        if self.error:
            raise self.error
        if 'pg_database_size' in query:
            self.result = [(123456,)]
        elif 'public.descriptors' in query:
            self.result = (self.descriptors if self.descriptors is not None else
                           [(symbol, *([0]*4), *([[[0, 999999]]]*4), *([[]]*4))
                            for symbol in params[0]])
        else:
            table = next(table for table in market.TABLES if f'public.{table} ' in query)
            symbols, start, end = params
            self.result = [row for row in self.rows.get(table, [])
                           if row[0] in symbols and start <= row[1] < end]

    def fetchone(self):
        return self.result[0]

    def fetchall(self):
        return self.result


class MarketInspectionTests(unittest.TestCase):
    def setUp(self):
        self.flags = {'AAAUSDT': {'collectingHistorical': True, 'collectingStream': True},
                      'BBBUSDT': {'collectingHistorical': False, 'collectingStream': True},
                      'INACTIVE': {'collectingHistorical': False, 'collectingStream': False}}
        self.cursor = Cursor()
        self.connection = Mock()
        self.connection.cursor.side_effect = lambda: self.cursor
        self.connect = Mock(return_value=self.connection)
        self.config = {'dmConfig_cSymbols.config': self.flags,
                       'dmConfig.config': {'pg_dbName': 'configured_only', 'pg_user': 'reader',
                                           'pg_password': 'private_password'},
                       'system.config': {'marketDB': {'host': 'localhost', 'port': 10000}}}
        self.files = patch.object(Path, 'read_text', lambda path, **kwargs:
                                  json.dumps(self.config[path.name]))
        self.db = patch.object(market.psycopg2, 'connect', self.connect)
        self.files.start()
        self.db.start()
        self.addCleanup(self.files.stop)
        self.addCleanup(self.db.stop)

    def test_dynamic_symbols_full_absence_and_lossless_ranges(self):
        report = market.inspectMarket(ROOT, 0, 120)
        self.assertTrue(report['complete'])
        self.assertEqual(set(report['symbols']), {'AAAUSDT', 'BBBUSDT'})
        self.assertEqual(len(report['outstanding_gaps']), 8)
        item = report['symbols']['AAAUSDT']['metric']
        self.assertEqual((item['expected_minutes'], item['missing_minutes']), (2, 2))
        self.assertEqual(item['gaps'][0]['start'], 0)
        self.assertEqual(item['gaps'][0]['end'], 120)
        self.assertEqual(item['gaps'][0]['missing_fields'], list(market.FIELDS[3]))
        self.assertIsNone(item['latest_valid_open'])
        self.assertEqual(report['database_size_bytes'], 123456)
        self.assertEqual(report['hourly'][0]['targets']['metric']['missing_minutes'], 4)
        self.assertNotIn('private_password', json.dumps(report))
        self.assertNotIn('configured_only', json.dumps(report))
        self.connection.close.assert_called_once()

    def test_partial_dummy_latest_and_zero_trade_classification(self):
        self.cursor.rows = {
            'klines': [grouped('AAAUSDT', 0, 0, zero=1), grouped('AAAUSDT', 60, 0)],
            'depths': [grouped('AAAUSDT', 0, 1, valid=0, dummy=1, bad_source=1),
                       grouped('AAAUSDT', 60, 1)],
            'metrics': [grouped('AAAUSDT', 0, 3, valid=0, incomplete=1, bad_source=1,
                                missing=('long_short_ratio',), partial=1)]}
        report = market.inspectMarket(ROOT, 0, 120)
        aggregate = report['symbols']['AAAUSDT']['aggTrade']
        self.assertEqual(aggregate['missing_minutes'], 2)
        self.assertEqual(aggregate['expected_no_trade_minutes'], 1)
        self.assertEqual(aggregate['aggtrade_missing_with_trades_minutes'], 1)
        self.assertEqual(aggregate['gaps'][0]['reasons'], ['expected_no_trades'])
        recovery = [gap for gap in report['outstanding_gaps']
                    if gap['symbol'] == 'AAAUSDT' and gap['target'] == 'aggTrade']
        self.assertEqual([(gap['start'], gap['end']) for gap in recovery], [(60, 120)])
        metric = report['symbols']['AAAUSDT']['metric']
        self.assertEqual(metric['partial_minutes'], 1)
        self.assertIn('long_short_ratio', metric['gaps'][0]['missing_fields'])
        depth = report['symbols']['AAAUSDT']['depth']
        self.assertEqual((depth['dummy_minutes'], depth['latest_valid_open']), (1, 60))
        self.assertEqual(report['hourly'][0]['targets']['aggTrade']['expected_no_trade_minutes'], 1)

    def test_history_subtracts_only_intersection_and_clips_exclusive_end(self):
        history = market._history(0, [[0, 179], [180, 239]], [[60, 119], [1000, 1199]], 180)
        self.assertEqual(history['available_seconds'], 180)
        self.assertEqual(history['dummy_seconds'], 60)
        self.assertEqual(history['good_seconds'], 120)
        self.assertEqual(market._history(0, [], [], 180)['good_seconds'], 0)
        self.assertIsNone(market._history(0, None, [], 180)['good_seconds'])
        self.assertEqual(market._history(0, [[0, 120]], {}, 180)['status'],
                         'invalid_or_excessive_ranges')
        self.assertEqual(market._history(None, [], [], 180)['status'], 'first_open_unknown')

    def test_history_json_null_ranges_are_normalized_before_validation(self):
        # psycopg2 returns None for SQL NULL and JSON null after the SELECT CASE.
        cursor = Mock()
        cursor.fetchall.return_value = [
            ('AAAUSDT', *([0]*4), *([[[0, 179]]]*4), *([None]*4))]
        history = market._read_history(cursor, ['AAAUSDT'], 180)
        query = cursor.execute.call_args.args[0]
        for table in market.TABLES:
            for kind in ('available', 'dummy'):
                name = f'{table}_{kind}ranges'
                self.assertIn(f"WHEN {name} IS NULL OR {name}='null'::jsonb THEN NULL", query)
        for target in market.TARGETS:
            self.assertEqual(history['AAAUSDT'][target]['status'], 'observed')
            self.assertEqual(history['AAAUSDT'][target]['dummy_seconds'], 0)
            self.assertEqual(history['AAAUSDT'][target]['good_seconds'], 180)
        # An absent available range remains unknown rather than becoming zero coverage.
        self.assertEqual(market._history(0, None, None, 180)['status'], 'available_unknown')

    def test_previous_gaps_rechecked_outside_window_and_deduplicated(self):
        self.cursor.rows = {'metrics': [grouped('AAAUSDT', 0, 3)]}
        previous = [dict(symbol='AAAUSDT', target='metric', start=0, end=60)] * 2
        report = market.inspectMarket(ROOT, 120, 180, previous_gaps=previous)
        self.assertEqual(report['recheck'], dict(requested_minutes=1, recovered_minutes=1,
                                                outstanding_minutes=0, resolved_no_trade_minutes=0))
        self.assertFalse(any(gap['start'] == 0 for gap in report['outstanding_gaps']))
        self.assertEqual(report['symbols']['AAAUSDT']['metric']['expected_minutes'], 1)
        self.assertEqual(report['symbols']['AAAUSDT']['metric']['valid_minutes'], 0)
        self.assertEqual(sum('public.descriptors' in query for query, _ in self.cursor.calls), 1)

    def test_previous_no_trade_gap_resolves_using_kline_outside_window(self):
        self.cursor.rows = {'klines': [grouped('AAAUSDT', 0, 0, zero=1)]}
        previous = [dict(symbol='AAAUSDT', target='aggTrade', start=0, end=60)]
        report = market.inspectMarket(ROOT, 120, 180, previous_gaps=previous)
        self.assertEqual(report['recheck']['resolved_no_trade_minutes'], 1)
        self.assertEqual(report['recheck']['outstanding_minutes'], 0)
        self.assertFalse(any(gap['start'] == 0 for gap in report['outstanding_gaps']))

    def test_bounded_read_only_queries_and_hourly_aggregates(self):
        report = market.inspectMarket(ROOT, 60, 7320)
        queries = [(query, params) for query, params in self.cursor.calls
                   if any(f'public.{table} ' in query for table in market.TABLES)]
        self.assertEqual(len(queries), 12)
        self.assertTrue(all(params[2]-params[1] <= 3600 for _, params in queries))
        self.assertTrue(all(query.startswith('SELECT ') and 'JOIN' not in query
                            and 'time >= to_timestamp(%s)' in query
                            and 'time < to_timestamp(%s)' in query for query, _ in queries))
        self.connection.set_session.assert_called_once_with(
            readonly=True, isolation_level='REPEATABLE READ', autocommit=False)
        options = self.connect.call_args.kwargs
        self.assertEqual(options['dbname'], 'configured_only')
        self.assertIn('default_transaction_read_only=on', options['options'])
        self.assertIn('statement_timeout=10000', options['options'])
        self.assertEqual([(item['start'], item['end']) for item in report['hourly']],
                         [(60, 3600), (3600, 7200), (7200, 7320)])
        self.assertEqual(sum(item['targets']['kline']['expected_minutes']
                             for item in report['hourly']), 242)

    def test_invalid_input_empty_selection_and_connection_error(self):
        for start, end in ((True, 120), (1, 120), (-60, 60), (120, 60)):
            with self.assertRaises(ValueError):
                market.inspectMarket(ROOT, start, end)
        with self.assertRaises(TypeError):
            market.inspectMarket(str(ROOT), 0, 60)
        with self.assertRaises(ValueError):
            market.inspectMarket(ROOT, 0, 60, previous_gaps=[dict(
                symbol='UNKNOWN', target='metric', start=0, end=60)])
        self.assertFalse(market.inspectMarket(ROOT, 0, 0)['complete'])
        for flags in self.flags.values():
            flags.update(collectingHistorical=False, collectingStream=False)
        self.assertEqual(market.inspectMarket(ROOT, 0, 60)['status'], 'empty_selection')
        self.connect.assert_not_called()
        self.flags['AAAUSDT']['collectingStream'] = True
        self.cursor.error = market.psycopg2.Error('private_password at host secret')
        with self.assertRaises(RuntimeError) as failure:
            market.inspectMarket(ROOT, 0, 60)
        self.assertNotIn('private_password', str(failure.exception))
        self.assertNotIn('secret', str(failure.exception))
        self.connection.close.assert_called_once()

    def test_bad_endpoint_fails_before_connect(self):
        self.config['system.config']['marketDB']['host'] = '192.0.2.1'
        with self.assertRaises(ValueError):
            market.inspectMarket(ROOT, 0, 60)
        self.connect.assert_not_called()
