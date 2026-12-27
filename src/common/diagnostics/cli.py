"""Read-only CLI and bounded report adapter; no printing or checkpoint writes."""
import argparse
import datetime
import json
import time

from .inspection import inspect


KST = datetime.timezone(datetime.timedelta(hours = 9))


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError('Use diagnostics [--from ISO_MINUTE --to ISO_MINUTE] [--json]; times default to KST.')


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
              'metrics': [], 'incidents': [], 'resources': {},
              'coverage': report.get('coverage', [])[:32], 'errors': report.get('errors', [])[:16],
              'comparison': {'status': report.get('comparison', {}).get('status', 'unavailable')},
              'percentiles': 'maximum of per-window bounded sample percentiles; not the whole-period percentile',
              'legacyCountsCombined': False}
    if len(report.get('metrics', [])) > 100 or len(report.get('incidents', [])) > 30:
        result['truncated'] = True
        result['availableCounts'] = {'metrics': len(report.get('metrics', [])),
                                     'incidents': len(report.get('incidents', []))}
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
                                               'duration_s', 'occurrences', 'occurrence', 'linkStatus') if key in event}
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
        return len(json.dumps(result, ensure_ascii = False, allow_nan = False).encode('utf-8'))
    while size() > maxBytes:
        result['truncated'] = True
        for key in ('metrics', 'incidents', 'bottlenecks'):
            if result[key]:
                result[key].pop()
                break
        else:
            if result['resources']:
                result['resources'] = {}
            elif result['comparison'].get('metrics'):
                result['comparison']['metrics'].pop()
            elif result['coverage']:
                result['coverage'].pop()
            else:
                return {'status': 'partial', 'source': 'common_diagnostics', 'truncated': True,
                        'coverage': [{'status': 'unavailable', 'reason': 'compact_size_limit'}]}
    return result


def inspectCompact(root, mode, start = None, end = None):
    try:
        return compact(inspect(root, mode, start, end))
    except Exception as error:
        return {'status': 'unavailable', 'source': 'common_diagnostics',
                'coverage': [{'status': 'unavailable', 'reason': 'inspection_failed'}],
                'errorType': type(error).__name__}


def formatReport(report):
    lines = ['Diagnostics: ' + report.get('status', 'unavailable')]
    window = report.get('window', {})
    if 'start' in window and 'end' in window:
        when = lambda value: datetime.datetime.fromtimestamp(value, KST).isoformat(timespec = 'minutes')
        lines.append('Window KST [start,end): ' + when(window['start']) + ' .. ' + when(window['end']))
    health = report.get('health', {})
    lines.append('Records=%s, producer drops=%s, storage drops=%s, unresolved incidents=%s' %
                 tuple(health.get(key, 'unavailable') for key in ('recordsRead', 'producerDropped', 'storageDropped', 'unresolvedIncidents')))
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
    return '\n'.join(lines)


def runDiagnostics(root, mode, arguments):
    parser = _Parser(prog = 'diagnostics', add_help = False,
                     description = 'Read-only diagnostics; ISO minute timestamps default to KST.')
    parser.add_argument('--from', dest = 'start', type = parseTimestamp)
    parser.add_argument('--to', dest = 'end', type = parseTimestamp)
    parser.add_argument('--json', action = 'store_true')
    parser.add_argument('-h', '--help', action = 'store_true')
    options = parser.parse_args(list(arguments))
    if options.help:
        return parser.format_help(), 0
    end = time.time() if options.end is None else options.end
    start = end - 3600 if options.start is None else options.start
    if start > end:
        raise ValueError('Diagnostics --from must not be after --to.')
    report = inspectCompact(root, mode, start, end)
    output = json.dumps(report, ensure_ascii = False, allow_nan = False) if options.json else formatReport(report)
    return output, 0 if report['status'] == 'available' else 1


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
