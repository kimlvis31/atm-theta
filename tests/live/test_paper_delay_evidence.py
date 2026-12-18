"""Offline sampled evidence only; no account imports, connections, or writes."""
import json
import os
from pathlib import Path
from statistics import median
import unittest


DIRECTORY = Path(__file__).resolve().parents[2] / 'logs/live/core/collection50_20261214_2321'
TABLES = {'K': 'klines', 'D': 'depths', 'A': 'aggtrades', 'M': 'metrics'}


def number(value):
    return type(value) in (int, float) and float('-inf') < value < float('inf')


def records(path, event):
    with path.open(encoding='utf-8-sig') as source:
        for line_number, line in enumerate(source, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if not line.endswith('\n'):
                    # Writer may still be appending its final JSON record.
                    return
                raise ValueError(f'Invalid JSON in {path.name}:{line_number}') from None
            if isinstance(row, dict) and row.get('event') == event:
                yield row


def receipts(rows, start, end):
    """Retain one receipt per symbol/bar, plus bounded adjacent-minute context."""
    result = {}
    analyzers = {}
    for row in rows:
        for item in row.get('analysis') or []:
            if not isinstance(item, dict):
                continue
            symbol, bar = item.get('symbol'), item.get('latestOutputTimestamp')
            if not isinstance(symbol, str) or not symbol or not number(bar) or bar < 0 or bar % 60:
                continue
            stamps = [(bar, item.get('paperReceived_ns'), True)]
            previous = item.get('paperPrevReceived_ns')
            if type(previous) is int and 0 < previous <= 2**63-1 and bar >= 60:
                stamps.append((bar-60, previous, False))
                earlier = item.get('paperEarlierReceived_ns')
                if isinstance(earlier, (list, tuple)) and len(earlier) <= 3:
                    for offset, stamp in enumerate(earlier, 2):
                        if bar-offset*60 < 0 or type(stamp) is not int or not 0 < stamp <= 2**63-1:
                            break
                        stamps.append((bar-offset*60, stamp, False))
            for timestamp, stamp, latest in stamps:
                if type(stamp) is not int or not 0 < stamp <= 2**63-1:
                    continue
                if not start-60 <= timestamp < end+60:
                    continue
                timing = item.get('paperTiming')
                present = latest and isinstance(timing, dict) and timing.get('openTime') == timestamp
                key = (symbol, int(timestamp))
                if latest:
                    analyzer = item.get('analyzer')
                    analyzers[key] = analyzer if isinstance(analyzer, str) and analyzer else None
                value = {'received_ns': stamp, 'paperTiming': bool(present)}
                if key not in result or stamp < result[key]['received_ns']:
                    result[key] = value
                elif stamp == result[key]['received_ns']:
                    result[key]['paperTiming'] |= bool(present)
    for key, value in result.items():
        value['analyzer'] = analyzers.get(key)
    return result


def visibility(rows, keys):
    result = {key: {label: {'first_present_age_ms': None, 'last_absent_age_ms': None,
                           'successful_observations': 0, 'missing_observations': 0}
                    for label in TABLES} for key in keys}
    by_bar = {}
    for symbol, bar in keys:
        by_bar.setdefault(bar, []).append(symbol)
    for row in rows:
        bar = row.get('minute')
        if bar not in by_bar:
            continue
        for label, table in TABLES.items():
            query = (row.get('queries') or {}).get(table, {})
            missing = query.get('missing_symbols')
            began, ended = query.get('started_epoch'), query.get('ended_epoch')
            valid = (query.get('status') == 'ok' and isinstance(missing, list)
                     and number(began) and number(ended) and ended >= began)
            for symbol in by_bar[bar]:
                item = result[(symbol, bar)][label]
                if not valid:
                    item['missing_observations'] += 1
                    continue
                item['successful_observations'] += 1
                field = 'last_absent_age_ms' if symbol in missing else 'first_present_age_ms'
                # A SELECT can observe at any point in its query interval.
                ages = [round((began-bar-60)*1000, 3), round((ended-bar-60)*1000, 3)]
                prior = item[field]
                if prior is None or (ages[0] > prior[0] if symbol in missing else ages[0] < prior[0]):
                    item[field] = ages
    for types in result.values():
        for item in types.values():
            item['state'] = ('no_successful_observation' if not item['successful_observations']
                             else 'never_seen' if item['first_present_age_ms'] is None else 'seen')
            item['observation_missing'] = (not item['successful_observations']
                                           or bool(item['missing_observations']))
    return result


def evidence(samples, snapshots, start, end, accepted=None):
    accepted = receipts(samples, start, end) if accepted is None else accepted
    lag = {key: (value['received_ns']-(key[1]+60)*10**9)/1e6 for key, value in accepted.items()}
    selected = [key for key, value in accepted.items()
                if start <= key[1] < end and lag[key] >= 5000]
    groups = {}
    for key in selected:
        value = accepted[key]
        group = groups.setdefault(key[1], {'count': 0, 'first': value['received_ns'],
                                          'last': value['received_ns'], 'analyzers': set(),
                                          'unknown': 0})
        group['count'] += 1
        group['first'] = min(group['first'], value['received_ns'])
        group['last'] = max(group['last'], value['received_ns'])
        if value.get('analyzer'):
            group['analyzers'].add(value['analyzer'])
        else:
            group['unknown'] += 1
    observed = visibility(snapshots, selected)
    for symbol, bar in sorted(selected, key=lambda key: (key[1], key[0])):
        group = groups[bar]
        peers = [value for (other, minute), value in lag.items() if minute == bar and other != symbol]
        yield {'symbol': symbol, 'bar_open_epoch': bar, 'close_to_tm_ms': lag[(symbol, bar)],
               'paperTiming': accepted[(symbol, bar)]['paperTiming'],
               'delay_group_count': group['count'],
               'delay_group_span_ms': (group['last']-group['first'])/1e6,
               'delay_group_analyzer_count': len(group['analyzers']),
               'delay_group_unknown_analyzer_count': group['unknown'],
               'same_minute_peer_count': len(peers),
               'other_peer_max_ms': max(peers) if peers else None,
               'other_peer_median_ms': median(peers) if peers else None,
               'previous_lag_ms': lag.get((symbol, bar-60)),
               'next_lag_ms': lag.get((symbol, bar+60)), 'rows': observed[(symbol, bar)]}


class PaperDelaySyntheticTests(unittest.TestCase):
    def test_boundaries_dedup_and_adjacent(self):
        rows = [{'analysis': [dict(symbol='X', latestOutputTimestamp=120,
                                 paperReceived_ns=185000000000, paperPrevReceived_ns=125000000000),
                              dict(symbol='X', latestOutputTimestamp=120,
                                   paperReceived_ns=185000000000,
                                   paperTiming={'openTime': 120}),
                              dict(symbol='Y', latestOutputTimestamp=120,
                                   paperReceived_ns=190000000000),
                              dict(symbol='Z', latestOutputTimestamp=180,
                                   paperReceived_ns=245000000000)]}]
        output = list(evidence(rows, [], 120, 180))
        self.assertEqual(len(output), 2)
        self.assertEqual(output[0]['close_to_tm_ms'], 5000)
        self.assertTrue(output[0]['paperTiming'])
        self.assertEqual(output[0]['previous_lag_ms'], 5000)
        self.assertEqual(output[0]['same_minute_peer_count'], 1)
        self.assertEqual(list(evidence(rows, [], 121, 180)), [])
        self.assertNotIn(('Z', 180), receipts(rows, 0, 120))

    def test_delay_group_precision_boundary_and_direct_analyzers(self):
        bar = 1800000000
        close = (bar+60)*10**9
        rows = [{'analysis': [
            dict(symbol='X', latestOutputTimestamp=bar, analyzer='old',
                 paperReceived_ns=close+5000000000),
            dict(symbol='X', latestOutputTimestamp=bar, analyzer='A',
                 paperReceived_ns=close+5000000000),
            dict(symbol='Y', latestOutputTimestamp=bar, analyzer='A',
                 paperReceived_ns=close+5006000001),
            dict(symbol='below', latestOutputTimestamp=bar, analyzer='B',
                 paperReceived_ns=close+4999999999),
            dict(symbol='unknown', latestOutputTimestamp=bar+60, analyzer='B',
                 paperReceived_ns=close+65000000000,
                 paperPrevReceived_ns=close+5003000000)]}]
        output = list(evidence(rows, [], bar, bar+60))
        self.assertEqual(len(output), 3)
        for item in output:
            self.assertEqual(item['delay_group_count'], 3)
            self.assertEqual(item['delay_group_span_ms'], 6.000001)
            self.assertEqual(item['delay_group_analyzer_count'], 1)
            self.assertEqual(item['delay_group_unknown_analyzer_count'], 1)
        self.assertEqual(receipts(rows, bar, bar+60)[('X', bar)]['analyzer'], 'A')

    def test_missing_and_successful_observations(self):
        rows = [{'minute': 120, 'queries': {'klines': dict(status='ok', missing_symbols=['X'],
                  started_epoch=181, ended_epoch=182)}},
                {'minute': 120, 'queries': {'klines': dict(status='ok', missing_symbols=[],
                  started_epoch=183, ended_epoch=184), 'depths': dict(status='failed')}}]
        result = visibility(rows, [('X', 120)])[('X', 120)]
        self.assertEqual(result['K']['first_present_age_ms'], [3000, 4000])
        self.assertEqual(result['K']['last_absent_age_ms'], [1000, 2000])
        self.assertEqual(result['D']['state'], 'no_successful_observation')
        self.assertTrue(result['D']['observation_missing'])
        self.assertEqual(visibility(rows[:1], [('X', 120)])[('X', 120)]['K']['state'], 'never_seen')


class PaperDelayOfflineEvidence(unittest.TestCase):
    def test_offline_evidence(self):
        names = ('ATM_PAPER_DELAY_START', 'ATM_PAPER_DELAY_END', 'ATM_PAPER_DELAY_LAUNCH')
        if not any(name in os.environ for name in names):
            self.skipTest('Set START/END integer epoch and ATM_PAPER_DELAY_LAUNCH=38')
        try:
            start, end, launch = (int(os.environ[name]) for name in names)
        except (KeyError, ValueError):
            self.fail('All ATM_PAPER_DELAY_* values must be integer epochs/launch')
        self.assertTrue(0 <= start < end <= start+3600, 'Window must be positive and at most one hour')
        self.assertEqual(launch, 38, 'Only approved launch 38 is supported')
        samples = records(DIRECTORY / 'paper_monitor_38.jsonl', 'paper_monitor_sample')
        snapshots = records(DIRECTORY / 'db_timing_038.jsonl', 'timing_snapshot')
        accepted = receipts(samples, start, end)
        print(json.dumps({'matched_closed_bar_count': sum(start <= bar < end for _, bar in accepted),
                          'window': [start, end], 'window_basis': 'bar_open_epoch',
                          'row_age_ms_basis': 'query_start_and_end_interval',
                          'limitation': 'Sampled observations; unseen does not establish absence or cause.'},
                         separators=(',', ':')))
        for item in evidence((), snapshots, start, end, accepted):
            print(json.dumps(item, separators=(',', ':'), allow_nan=False))
