"""Read-only CLI and bounded report adapter; no printing or checkpoint writes."""
import argparse
import datetime
import json
import math
import re
import time

from .inspection import inspect, query, eventHistory
from .rules import LEVELS, SEVERITY


KST = datetime.timezone(datetime.timedelta(hours = 9))
OPTIONS = ('--from', '--to', '--period', '--level', '--unresolved', '--recovery', '--incidents',
           '--frequencies', '--process', '--metric', '--timeseries', '--graph', '--resolution',
           '--compare-from', '--compare-to', '--fail-on', '--json', '--full', '--help')


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError('Invalid diagnostics arguments: ' + message + '. Use diagnostics --help; times default to KST.')


def parseTimestamp(value):
    try:
        parsed = datetime.datetime.fromisoformat(value.replace('Z', '+00:00'))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo = KST)
        if parsed.second or parsed.microsecond:
            raise ValueError
        result = parsed.timestamp()
        if result < 0:
            raise ValueError
        return result
    except (ValueError, TypeError, AttributeError, OverflowError, OSError):
        raise ValueError('Use an ISO minute, for example 2026-12-18T08:00 (KST).') from None


def compact(report, maxBytes = 32768):
    """A size-capped supplement; never combine legacy counts with these metrics."""
    result = {'status': report.get('status', 'unavailable'), 'source': 'common_diagnostics',
              'window': report.get('window', {}), 'health': report.get('health', {}),
              'level': report.get('level', report.get('health', {}).get('level', 'UNKNOWN')),
              'filters': report.get('filters', {}), 'frequencies': report.get('frequencies', [])[:30],
              'sensorCoverage': report.get('sensorCoverage', [])[:16],
              'metrics': [], 'incidents': [], 'resources': {},
              'evidence': [],
              'lifecycleSummary': report.get('lifecycleSummary', {}),
              'evidenceDisplay': report.get('evidenceDisplay', {}),
              'evidenceCounts': report.get('evidenceCounts', {}),
              'liveStatus': {key: value for key, value in report.get('liveStatus', {}).items()
                             if key not in ('accounts', 'analyses', 'accountSummary')},
              'coverage': report.get('coverage', [])[:32], 'errors': report.get('errors', [])[:16],
              'comparison': {'status': report.get('comparison', {}).get('status', 'unavailable')},
              'percentiles': 'maximum of per-window bounded sample percentiles; not the whole-period percentile',
              'legacyCountsCombined': False}
    from .producer import _LIFECYCLE
    evidence = report.get('evidence', [])
    # Compact display retains anomaly priority; --json --full exposes retained lifecycle detail.
    routine = [row for row in evidence if row.get('name') in _LIFECYCLE]
    anomalies = [row for row in evidence if row.get('name') not in _LIFECYCLE]
    result['evidence'] = routine[-30:] + anomalies[-30:]
    live = report.get('liveStatus', {})
    result['liveStatus']['accountSummary'] = list(live.get('accountSummary', []))
    result['liveStatus']['accounts'] = [{**row, 'positions': dict(list(row.get('positions', {}).items())[:50])}
                                       for row in live.get('accounts', [])[:50]]
    result['liveStatus']['analyses'] = live.get('analyses', [])[:50]
    result['availableCounts'] = {'metrics': len(report.get('metrics', [])),
                                 'incidents': len(report.get('incidents', [])),
                                 'frequencies': len(report.get('frequencies', [])),
                                 'evidence': len(report.get('evidence', [])),
                                 'accounts': len(live.get('accounts', [])),
                                 'analyses': len(live.get('analyses', [])),
                                 'positions': sum(len(row.get('positions', {})) for row in live.get('accounts', []))}
    if (len(result['evidence']) < len(report.get('evidence', [])) or len(live.get('accounts', [])) > 50 or
            len(live.get('analyses', [])) > 50 or any(len(row.get('positions', {})) > 50 for row in live.get('accounts', []))):
        result['truncated'] = True
    if len(report.get('metrics', [])) > 100 or len(report.get('incidents', [])) > 30 or len(report.get('frequencies', [])) > 30:
        result['truncated'] = True
    for metric in report.get('metrics', [])[:100]:
        selected = {key: metric[key] for key in ('name', 'process', 'tags', 'count', 'sum', 'avg', 'max',
                                                'unit', 'sampleCount', 'throughput_s', 'percentileMethod',
                                                'valueSemantics', 'observationCount', 'observationRate_per_s',
                                                'throughputBasis', 'denominator_s', 'denominatorBasis',
                                                'total', 'total_per_s', 'totalRateUnit', 'totalRateBasis') if key in metric}
        selected['windowP95Max'] = metric.get('p95')
        selected['windowP99Max'] = metric.get('p99')
        result['metrics'].append(selected)
    for event in report.get('incidents', [])[-30:]:
        selected = {key: event[key] for key in ('name', 'kind', 'process', 'trace', 'utc', 'incidentId',
                                               'duration_s', 'occurrences', 'occurrence', 'linkStatus', 'level',
                                               'identity', 'resolved', 'resolution', 'rule', 'evidence') if key in event}
        if event.get('tags', {}).get('symbol'):
            selected['symbol'] = event['tags']['symbol']
        result['incidents'].append(selected)
    resources = report.get('resources', [])
    if resources:
        latest = resources[-1]
        result['resources'] = {'samples': len(resources), 'lastUtc': latest.get('utc'),
                               'system': latest.get('system', {}), 'gpus': latest.get('gpus', [])[:8],
                               'processes': latest.get('processes', [])[:32],
                               'semantics': latest.get('semantics', {})}
        peaks = dict(report.get('resourcePeaks', {}))
        if isinstance(peaks.get('processes'), dict):
            peaks['processes'] = dict(list(peaks['processes'].items())[:64])
        result['resources']['observedPeaks'] = peaks
    comparison = report.get('comparison', {})
    if comparison.get('status') == 'available':
        result['comparison'].update({key: comparison[key] for key in ('run', 'currentRun', 'conditionsMatched',
                                                                     'previousScope', 'currentScope', 'note') if key in comparison})
        result['comparison']['metrics'] = comparison.get('metrics', [])[:30]
        if comparison.get('resources'):
            result['comparison']['resourceBaselineAvailable'] = True
    elif comparison.get('reason'):
        result['comparison']['reason'] = comparison['reason']
    result['bottlenecks'] = [{key: value for key, value in item.items() if key != 'p95'} |
                             {'windowP95Max': item.get('p95')} for item in report.get('bottlenecks', [])[:10]]
    def size():
        if result.get('truncated'):
            result['status'] = 'partial'
            status = result['liveStatus']
            status['displayTruncated'] = True
            status.setdefault('collectionStatus', status.get('status', 'unavailable'))
            status['status'] = 'unavailable' if status['collectionStatus'] == 'unavailable' else 'partial'
            status['omittedDisplayRows'] = {
                'accounts': result['availableCounts']['accounts']-len(status['accounts']),
                'analyses': result['availableCounts']['analyses']-len(status['analyses']),
                'positions': result['availableCounts']['positions']-sum(len(row.get('positions', {})) for row in status['accounts']),
                'accountSummary': len(live.get('accountSummary', []))-len(status['accountSummary'])}
            status['fullDetailCLI'] = 'diagnostics --json --full --from <KST-minute> --to <KST-minute>'
        return len(json.dumps(result, ensure_ascii = False, allow_nan = False).encode('utf-8'))
    while size() > maxBytes:
        result['truncated'] = True
        status = result['liveStatus']
        populated = max(status.get('accounts', []), key=lambda row: len(row.get('positions', {})), default=None)
        if populated is not None and len(populated.get('positions', {})) > 3:
            populated['positions'] = dict(list(populated['positions'].items())[:max(3, len(populated['positions'])//2)])
        elif len(status.get('analyses', [])) > 5:
            status['analyses'] = status['analyses'][:max(5, len(status['analyses'])//2)]
        elif len(status.get('accounts', [])) > 10:
            status['accounts'] = status['accounts'][:max(10, len(status['accounts'])//2)]
        elif result['comparison'].get('metrics'):
            result['comparison']['metrics'] = result['comparison']['metrics'][:len(result['comparison']['metrics'])//2]
        elif result['resources'].get('observedPeaks'):
            result['resources'].pop('observedPeaks')
        elif len(result['metrics']) > 20:
            result['metrics'] = result['metrics'][:max(20, len(result['metrics'])//2)]
        elif len(result['incidents']) > 5:
            result['incidents'] = result['incidents'][-max(5, len(result['incidents'])//2):]
        elif len(result['evidence']) > 5:
            result['evidence'] = result['evidence'][-max(5, len(result['evidence'])//2):]
        elif populated is not None and len(populated.get('positions', {})) > 1:
            populated['positions'] = dict(list(populated['positions'].items())[:1])
        elif len(result['resources'].get('processes', [])) > 8:
            result['resources']['processes'] = result['resources']['processes'][:8]
        else:
            for key in ('bottlenecks', 'frequencies', 'metrics', 'incidents', 'evidence'):
                if len(result[key]) > 1:
                    result[key] = result[key][:max(1, len(result[key])//2)]
                    break
            else:
                if status.get('analyses'):
                    status['analyses'] = status['analyses'][:len(status['analyses'])//2]
                elif populated is not None and populated.get('positions'):
                    populated['positions'] = {}
                elif status.get('accounts'):
                    status['accounts'] = status['accounts'][:len(status['accounts'])//2]
                elif status.get('accountSummary'):
                    status['accountSummary'] = status['accountSummary'][:len(status['accountSummary'])//2]
                elif result['coverage']:
                    result['coverage'] = result['coverage'][:len(result['coverage'])//2]
                else:
                    return {'status': 'partial', 'source': 'common_diagnostics', 'truncated': True,
                            'availableCounts': result['availableCounts'], 'evidenceCounts': result['evidenceCounts'],
                            'coverage': [{'status': 'unavailable', 'reason': 'compact_size_limit'}]}
    return result


def inspectCompact(root, mode, start = None, end = None, **filters):
    try:
        return compact(inspect(root, mode, start, end, **filters))
    except Exception as error:
        return {'status': 'unavailable', 'source': 'common_diagnostics',
                'level': 'UNKNOWN', 'health': {'level': 'UNKNOWN', 'reason': 'inspection_failed'},
                'coverage': [{'status': 'unavailable', 'reason': 'inspection_failed'}],
                'errorType': type(error).__name__}


def formatReport(report):
    lines = ['Diagnostics: ' + report.get('status', 'unavailable') + '; health=' +
             report.get('health', {}).get('level', report.get('level', 'UNKNOWN'))]
    window = report.get('window', {})
    if 'start' in window and 'end' in window:
        when = lambda value: datetime.datetime.fromtimestamp(value, KST).isoformat(timespec = 'minutes')
        lines.append('Window KST [start,end): ' + when(window['start']) + ' .. ' + when(window['end']))
    health = report.get('health', {})
    lines.append('Records=%s, producer drops=%s, storage drops=%s, unresolved incidents=%s' %
                 tuple(health.get(key, 'unavailable') for key in ('recordsRead', 'producerDropped', 'storageDropped', 'unresolvedIncidents')))
    counts = health.get('incidentCounts', {})
    if counts:
        lines.append('Window incidents=%s occurrences=%s recoveries=%s; counts=%s' %
                     (counts.get('incidents'), counts.get('occurrences'), counts.get('recoveries'),
                      'exact' if counts.get('exact') else 'lower bound'))
    for event in report.get('incidents', [])[-10:]:
        lines.append('%s %s/%s at %s; %s' % (event.get('level', 'UNKNOWN'), event.get('process'),
                     event.get('name'), event.get('utc'), event.get('resolution', event.get('linkStatus', 'unconfirmed'))))
    for row in report.get('frequencies', [])[:10]:
        lines.append('Frequency %s/%s: occurrences=%s recoveries=%s rate=%s/hour' %
                     (row.get('process'), row.get('name'), row.get('occurrences'), row.get('recoveries'), row.get('occurrences_per_hour')))
    live = report.get('liveStatus', {})
    if live:
        counts = live.get('counts', {})
        lines.append('Live state: %s; accounts=%s positions=%s analysis rows=%s; observed within requested window.' %
                     (live.get('status', 'unavailable'), counts.get('accounts', 0), counts.get('positions', 0), counts.get('analysesRows', 0)))
        for account in live.get('accounts', []):
            lines.append('Account %s: virtual=%s tradeStatus=%s' % (account.get('worker'), account.get('virtual'), account.get('tradeStatus')))
            for symbol, position in account.get('positions', {}).items():
                lines.append('  %s: evaluation=%s processing=%s analysis queue=%s handler queue=%s last=%s' %
                             (symbol, position.get('evaluationStatus'), position.get('processingStatus'),
                              position.get('analysisQueueDepth'), position.get('handlerQueueDepth'), position.get('evaluation')))
        for analysis in live.get('analyses', []):
            lines.append('Analysis %s/%s: output=%s reception=%s general=%s nna=%s strategy inputs=%s' %
                         (analysis.get('code'), analysis.get('symbol'), analysis.get('latestOutputTimestamp'),
                          analysis.get('receivalStatus'), analysis.get('generalIndicatorsReady'), analysis.get('nnaInputStatus'),
                          analysis.get('strategyInputsReady')))
        for source, coverage in live.get('coverage', {}).items():
            lines.append('Live coverage %s: %s; %s' % (source, coverage.get('status'), coverage.get('reason', 'snapshot_observed')))
    for evidence in report.get('evidence', []):
        lines.append('Evidence %s/%s at %s count=%s: %s' % (evidence.get('process'), evidence.get('name'),
                     evidence.get('utc'), evidence.get('repeatCount', 1), json.dumps(evidence.get('tags', {}), ensure_ascii=False)))
    if report.get('truncated'):
        lines.append('Display truncated; available counts=%s; evidence totals=%s.' %
                     (report.get('availableCounts', {}), report.get('evidenceCounts', {})))
    for metric in report.get('metrics', [])[:20]:
        if metric.get('valueSemantics') == 'interval_total':
            lines.append('%s/%s: total=%s %s, total rate=%s %s; observations=%s, observation rate=%s/s; denominator=%ss (producer windows containing this series)' %
                         (metric.get('process'), metric.get('name'), metric.get('total'), metric.get('unit'),
                          metric.get('total_per_s'), metric.get('totalRateUnit'), metric.get('observationCount'),
                          metric.get('observationRate_per_s'), metric.get('denominator_s')))
            continue
        lines.append('%s/%s: count=%s avg=%s max window P95=%s P99=%s max=%s %s (sampled)' %
                     (metric.get('process'), metric.get('name'), metric.get('count'), metric.get('avg'),
                      metric.get('windowP95Max'), metric.get('windowP99Max'), metric.get('max'), metric.get('unit', '')))
    lines.append('P95/P99 above are maxima of window sample percentiles, not whole-period percentiles.')
    lines.append('Coverage gaps=%s; baseline=%s; legacy counts are separate.' %
                 (len(report.get('coverage', [])), report.get('comparison', {}).get('status', 'unavailable')))
    for sensor in report.get('sensorCoverage', []):
        lines.append('Sensor %s: %s (missing/unsupported is not a normal reading).' %
                     (sensor.get('metric'), sensor.get('level', 'UNKNOWN')))
    if report.get('timeseries'):
        lines.extend(formatSeries(report['timeseries'], graph = report.get('graph', False)))
    if report.get('eventHistory'):
        lines.extend(formatHistory(report['eventHistory'], graph = report.get('graph', False)))
    if report.get('periodComparison'):
        comparison = report['periodComparison']
        lines.append('Comparison period: %s; health=%s; workload equivalence not established.' %
                     (comparison.get('status'), comparison.get('health', {}).get('level', 'UNKNOWN')))
    return '\n'.join(lines)


def parsePeriod(value):
    match = re.fullmatch(r'([1-9][0-9]*)(m|h|d)', value or '')
    if not match:
        raise ValueError('Period must be a positive integer followed by m, h or d.')
    seconds = int(match[1]) * {'m': 60, 'h': 3600, 'd': 86400}[match[2]]
    if seconds > 90 * 86400:
        raise ValueError('Diagnostics period cannot exceed 90 days.')
    return seconds


def exitCode(report, failOn = None):
    """0 available; 1 unavailable/partial; optional health gate 2 abnormal, 3 unknown.

    Default preserves existing availability-based script behavior. Health gating
    is explicit so a healthy partial report cannot silently pass automation.
    """
    if report.get('status') != 'available':
        return 1
    if failOn:
        level = report.get('health', {}).get('level', 'UNKNOWN')
        if level == 'UNKNOWN':
            return 3
        if SEVERITY.get(level, -1) >= SEVERITY[failOn]:
            return 2
    return 0


def formatSeries(document, *, graph = False):
    """Plain terminal graph of bounded series; original numeric points stay JSON."""
    lines = ['Time series: ' + document.get('status', 'unavailable')]
    for row in document.get('series', [])[:20]:
        values = []
        for point in row.get('points', []):
            value = point.get('avg', point.get('value')) if isinstance(point, dict) else None
            if type(value) in (int, float) and math.isfinite(value):
                values.append(value)
        if not values:
            continue
        text = '%s/%s: %s points, min=%s max=%s' % (row.get('process'), row.get('metric', row.get('name')), len(values), min(values), max(values))
        if graph:
            values = values[-64:]
            low, high = min(values), max(values)
            text += ' ' + ''.join(' .:-=+*#%@'[min(9, int((value-low)*9/(high-low)))] if high > low else '=' for value in values)
        lines.append(text)
    return lines


def formatHistory(document, *, graph = False):
    counts = document.get('counts', {})
    lines = ['Hourly incident history: %s; incidents=%s occurrences=%s recoveries=%s; counts=%s' %
             (document.get('status'), counts.get('incidents'), counts.get('occurrences'),
              counts.get('recoveries'), 'exact' if document.get('exact') else 'incomplete')]
    lines.append('Occurrences count incident observations, not retry attempts; order_response observation counts measure responses.')
    hours = document.get('hours', [])
    for row in hours[:24]:
        stamp = datetime.datetime.fromtimestamp(row['utc'], KST).isoformat(timespec = 'minutes')
        lines.append('%s %s %s/%s: incidents=%s occurrences=%s recoveries=%s' %
                     (stamp, row.get('level'), row.get('process'), row.get('name'), row.get('incidents'),
                      row.get('occurrences'), row.get('recoveries')))
    if len(hours) > 24 or document.get('hoursTruncated'):
        lines.append('Hourly rows shown are bounded; JSON contains returned rows, totals remain separate.')
    if graph and hours:
        window = document.get('window', {})
        start = window.get('start', hours[0]['utc']) // 3600 * 3600
        end = window.get('end', hours[-1]['utc'] + 3600)
        width = max(3600, math.ceil(max(1, end - start) / (64 * 3600)) * 3600)
        bins = {}
        for row in hours:
            index = int((row['utc'] - start) // width)
            bins[index] = bins.get(index, 0) + row.get('occurrences', 0)
        maximum = max(bins.values(), default = 0)
        values = []
        for index in range(min(64, max(1, math.ceil((end - start) / width)))):
            value = bins.get(index)
            values.append('?' if value is None else ' .:-=+*#%@'[min(9, int(value * 9 / maximum))] if maximum else '=')
        lines.append('Occurrences (%sh/bin; ? = no recorded row/coverage unknown): %s' % (width // 3600, ''.join(values)))
    return lines


def _historyReport(history, filters):
    return {'status': history['status'], 'source': 'indexed_diagnostics', 'window': history['window'],
            'level': 'UNKNOWN', 'health': {'level': 'UNKNOWN', 'reason': 'history_does_not_confirm_current_health',
                'incidentCounts': {**history['counts'], 'exact': history['exact'], 'scope': 'indexed_requested_window'}},
            'metrics': [], 'incidents': [], 'frequencies': [], 'eventHistory': history,
            'coverage': [], 'errors': history['errors'], 'filters': filters}


def runDiagnostics(root, mode, arguments):
    parser = _Parser(prog = 'diagnostics', add_help = False,
                     description = 'Read-only diagnostics; ISO minute timestamps default to KST.')
    parser.add_argument('--from', dest = 'start', type = parseTimestamp)
    parser.add_argument('--to', dest = 'end', type = parseTimestamp)
    parser.add_argument('--json', action = 'store_true')
    parser.add_argument('--full', action = 'store_true', help = 'return retained uncompressed detail with --json; storage bounds still apply')
    parser.add_argument('--period', type = parsePeriod, metavar = '1h|7d', help = 'look back from --to; at most 90d')
    parser.add_argument('--level', action = 'append', type = str.upper, choices = LEVELS)
    parser.add_argument('--unresolved', action = 'store_true', help = 'show incidents without observed recovery')
    parser.add_argument('--recovery', action = 'store_true', help = 'show recovery evidence only')
    parser.add_argument('--incidents', action = 'store_true', help = 'show incident evidence and exact pre-compaction counts')
    parser.add_argument('--frequencies', action = 'store_true', help = 'show occurrences and recoveries per rule')
    parser.add_argument('--process', help = 'exact diagnostic process name')
    parser.add_argument('--metric', help = 'exact diagnostic metric name')
    parser.add_argument('--timeseries', action = 'store_true')
    parser.add_argument('--graph', action = 'store_true', help = 'bounded terminal graph of recorded time series')
    parser.add_argument('--resolution', choices = ('minute', 'hour', 'day'))
    parser.add_argument('--compare-from', dest = 'compareStart', type = parseTimestamp)
    parser.add_argument('--compare-to', dest = 'compareEnd', type = parseTimestamp)
    parser.add_argument('--fail-on', type = str.upper, choices = ('WARNING', 'ERROR', 'CRITICAL'),
                        help = 'exit 2 on health threshold, 3 on unknown; 1 remains unavailable/partial')
    parser.add_argument('-h', '--help', action = 'store_true')
    options = parser.parse_args(list(arguments))
    if options.help:
        return parser.format_help(), 0
    if options.full and not options.json:
        raise ValueError('Diagnostics --full requires --json.')
    end = time.time() if options.end is None else options.end
    if options.period is not None and options.start is not None:
        raise ValueError('Diagnostics --period and --from cannot be combined.')
    if options.unresolved and options.recovery:
        raise ValueError('Diagnostics --unresolved and --recovery cannot be combined.')
    if options.frequencies and (options.unresolved or options.recovery or options.metric):
        raise ValueError('Indexed --frequencies supports --process and --level; use --incidents for unresolved/recovery filtering and --timeseries for metric filtering.')
    if (options.compareStart is None) != (options.compareEnd is None):
        raise ValueError('Comparison requires both --compare-from and --compare-to.')
    if options.compareStart is not None and options.compareStart >= options.compareEnd:
        raise ValueError('Comparison start must precede end.')
    start = max(0, end - (options.period or 3600)) if options.start is None else options.start
    if start > end:
        raise ValueError('Diagnostics --from must not be after --to.')
    filters = {key: value for key, value in {'level': options.level, 'unresolved': options.unresolved,
               'recovery': options.recovery, 'process': options.process, 'metric': options.metric}.items() if value}
    if options.frequencies and not options.incidents:
        history = eventHistory(root, mode, start, end, process = options.process, level = options.level)
        report = _historyReport(history, filters)
    else:
        report = (inspect(root, mode, start, end, **filters) if options.full else
                  inspectCompact(root, mode, start, end, **filters))
        if options.frequencies:
            report['eventHistory'] = eventHistory(root, mode, start, end, process = options.process, level = options.level)
            if report['eventHistory']['status'] != 'available' and report['status'] == 'available':
                report['status'] = 'partial'
    report['graph'] = options.graph
    if options.incidents or options.frequencies:
        report['metrics'], report['bottlenecks'] = [], []
        if not options.incidents:
            report['incidents'] = []
        if not options.frequencies:
            report['frequencies'] = []
    if options.timeseries or (options.graph and not options.frequencies):
        report['timeseries'] = query(root, mode, start, end, metric = options.metric,
                                     process = options.process, resolution = options.resolution)
        report['graph'] = options.graph
        if report['timeseries'].get('status') != 'available' and report['status'] == 'available':
            report['status'] = 'partial'
    if options.compareStart is not None:
        if options.frequencies and not options.incidents:
            history = eventHistory(root, mode, options.compareStart, options.compareEnd,
                                    process = options.process, level = options.level)
            previous = _historyReport(history, filters)
        else:
            previous = inspectCompact(root, mode, options.compareStart, options.compareEnd, **filters)
        report['periodComparison'] = {'status': 'available' if previous['status'] == 'available' else 'partial',
                                      'window': previous.get('window', {}), 'health': previous.get('health', {}),
                                      'metrics': previous.get('metrics', []), 'conditionsMatched': False,
                                      'note': 'observational; workload equivalence not established'}
        if previous.get('eventHistory'):
            report['periodComparison']['eventHistory'] = previous['eventHistory']
        if previous['status'] != 'available' and report['status'] == 'available':
            report['status'] = 'partial'
    output = json.dumps(report, ensure_ascii = False, allow_nan = False) if options.json else formatReport(report)
    return output, exitCode(report, options.fail_on)


def runtimeSnapshot(report):
    """Reuse existing samples for collection reports instead of probing again."""
    resources = report.get('resources', {})
    if not resources:
        return None
    processes = [item for item in resources.get('processes', []) if item.get('alive')]
    if not processes:
        return None
    system = resources.get('system', {})
    main = [item for item in processes if item.get('process') == 'MAIN']
    private = [item.get('privateBytes') for item in processes]
    return {'kind': 'diagnostics_resource_sample', 'status': 'available', 'observedAt': resources.get('lastUtc'),
            'live': {'mainProcessCount': len(main), 'processCount': len(processes),
                     'observedProcessCount': len(processes), 'mainProcesses': [],
                     'cpuPercent': sum(item.get('cpuPercent', 0) for item in processes),
                     'rssBytes': sum(item.get('rssBytes', 0) for item in processes),
                     'privateBytes': sum(private) if all(value is not None for value in private) else None},
            'system': {'cpuPercent': system.get('cpuPercent'), 'memoryUsedBytes': system.get('ramUsedBytes', 0),
                       'memoryTotalBytes': system.get('ramTotalBytes', 0),
                       'memoryPercent': (100 * system['ramUsedBytes'] / system['ramTotalBytes'])
                       if system.get('ramTotalBytes') else None},
            'gpu': {'devices': [{'index': item.get('index'), 'utilizationPercent': item.get('utilizationPercent'),
                                  'memoryUsedMiB': item.get('vramUsedMiB'), 'memoryTotalMiB': item.get('vramTotalMiB'),
                                  'temperatureC': item.get('temperatureC')} for item in resources.get('gpus', [])]},
            'coverage': report.get('coverage', []), 'source': 'common_diagnostics'}
