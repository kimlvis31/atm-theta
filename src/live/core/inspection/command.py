"""Shared argument and presentation adapter; collection logic never prints."""

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .service import inspectCollection

KST = timezone(timedelta(hours=9))


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError('Invalid inspection arguments; use market inspect --help or check_collection.py --help.')


def parseTimestamp(value):
    """Interpret an ISO minute without an offset as Korea Standard Time."""
    try:
        parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=KST)
        if parsed.second or parsed.microsecond:
            raise ValueError
        result = int(parsed.timestamp())
        if result < 0 or result % 60:
            raise ValueError
        return result
    except (ValueError, TypeError, OverflowError, OSError, AttributeError):
        raise ValueError('Inspection times must be ISO minute timestamps, for example 2026-12-18T08:00 (KST) or 2026-12-17T23:00+00:00.') from None


def parser():
    result = _Parser(prog='market inspect / check_collection.py', add_help=False,
                     description='Read-only Live collection inspection. Default: resume to the latest closed minute; first run: one hour. Times without offsets use KST.')
    result.add_argument('--from', dest='start', type=parseTimestamp, metavar='ISO_MINUTE',
                        help='manual read-only window start (does not change checkpoints)')
    result.add_argument('--to', dest='end', type=parseTimestamp, metavar='ISO_MINUTE',
                        help='manual window exclusive end')
    result.add_argument('--resume-from', dest='resumeFrom', type=parseTimestamp, metavar='ISO_MINUTE',
                        help='initial automatic checkpoint start, used only before the first successful run')
    result.add_argument('--hourly', action='store_true', help='use independent checkpoint and latest completed hour')
    result.add_argument('--last', action='store_true', help='read last saved report without scanning inputs')
    result.add_argument('--json', action='store_true', help='emit structured JSON')
    result.add_argument('-h', '--help', action='store_true', help='show this help')
    return result


def _when(value):
    return datetime.fromtimestamp(value, KST).isoformat(timespec='minutes')


def formatReport(report):
    """Concise human view; JSON remains the complete GUI-facing representation."""
    if report.get('status') == 'no_report':
        return 'Collection inspection: no saved report. Run market inspect first.'
    lines = ['Collection inspection: ' + report.get('status', 'unknown')]
    diagnostics = report.get('diagnostics')
    if isinstance(diagnostics, dict):
        health = diagnostics.get('health', {})
        lines.append('Diagnostics: %s; producer drops=%s, storage drops=%s, unresolved=%s (separate from legacy counts)' %
                     (diagnostics.get('status', 'unavailable'), health.get('producerDropped', 'unavailable'),
                      health.get('storageDropped', 'unavailable'), health.get('unresolvedIncidents', 'unavailable')))
        lines.append('  Diagnostic P95/P99 are maxima of per-window sample percentiles, not whole-period percentiles.')
        counts = health.get('incidentCounts', {})
        lines.append('  Health=%s; window incidents=%s occurrences=%s recoveries=%s; counts=%s' %
                     (health.get('level', 'UNKNOWN'), counts.get('incidents', 'unavailable'),
                      counts.get('occurrences', 'unavailable'), counts.get('recoveries', 'unavailable'),
                      'exact' if counts.get('exact') else 'unknown/lower bound'))
    window = report.get('window', {})
    if window:
        lines.append('Window [KST, end exclusive): ' + _when(window['start']) + ' .. ' + _when(window['end']))
    checkpoint = report.get('checkpoint', {})
    lines.append('Checkpoint: ' + ('advanced' if checkpoint.get('advanced') else 'unchanged') +
                 (' (manual read-only window)' if report.get('mode') == 'manual' else ''))
    liveStatus = report.get('live', {})
    lines.append('Live accounts/analysis: %s (independent of collection checkpoint)' % liveStatus.get('status', 'unavailable'))
    for source in ('accounts', 'analyses'):
        coverage = liveStatus.get('coverage', {}).get(source, {})
        lines.append('  %s coverage: complete=%s, observed=%s/%s, reason=%s' %
                     (source, coverage.get('complete', False), coverage.get('observedRows', 'unknown'),
                      coverage.get('expectedRows', 'unknown'), coverage.get('reason', 'unknown')))
    lines.append('  Live status is the latest observation in the requested window; missing coverage means unknown.')
    market = report.get('market', {})
    totals = {}
    for hour in market.get('hourly', []):
        for target, counts in hour.get('targets', {}).items():
            row = totals.setdefault(target, {})
            for key, value in counts.items():
                if type(value) is int:
                    row[key] = row.get(key, 0) + value
    for target, row in sorted(totals.items()):
        lines.append('%s minutes: valid=%s/%s, missing=%s, incomplete=%s, no-trade=%s' %
                     (target, row.get('valid_minutes', 0), row.get('expected_minutes', 0),
                      row.get('missing_minutes', 0), row.get('incomplete_minutes', 0),
                      row.get('zero_trade_minutes', 0) if target == 'kline' else row.get('expected_no_trade_minutes', 0)))
    if len(market.get('hourly', [])) > 1:
        for hour in market['hourly']:
            invalid = sum(max(0, row.get('invalid_minutes', 0) - row.get('expected_no_trade_minutes', 0))
                          for row in hour.get('targets', {}).values())
            lines.append('  Hour ' + _when(hour['start']) + ' .. ' + _when(hour['end']) + ': invalid/missing target-minutes=' + str(invalid))
    recheck = market.get('recheck', {})
    if recheck:
        lines.append('Previous gaps: recovered=%s, resolved no-trade=%s, outstanding=%s minutes' %
                     (recheck.get('recovered_minutes', 0), recheck.get('resolved_no_trade_minutes', 0),
                      recheck.get('outstanding_minutes', '?')))
    logs = report.get('logs', {})
    if isinstance(logs.get('counts'), dict):
        lines.append('Logs: ' + ', '.join(str(key) + '=' + str(value) for key, value in sorted(logs['counts'].items()) if type(value) in (int, float)))
    for warning in logs.get('warnings', [])[:5]:
        if isinstance(warning, str):
            lines.append('  Log warning: ' + warning)
    for incident in logs.get('incidents', [])[:5]:
        if isinstance(incident, dict):
            selected = {key: incident[key] for key in ('time', 'symbol', 'http_status', 'code', 'categories') if key in incident}
            lines.append('  Log incident: ' + json.dumps(selected, ensure_ascii=False))
    for name, row in logs.get('timings', {}).items():
        if isinstance(row, dict) and row.get('count', 0):
            lines.append('Timing %s%s: samples=%s, mean=%ss, p95=%ss, max=%ss' %
                         (name, ' (estimated)' if row.get('estimated') else '', row['count'],
                          row.get('mean_s'), row.get('p95_s'), row.get('max_s')))
    rates = report.get('rates', {})
    if rates.get('available'):
        lines.append('Collection rate: ' + ', '.join('%s=%.6f KIPS' % (name, value) for name, value in sorted(rates.get('kips', {}).items())))
        lines.append('Logical write rate: %.6f MB/s' % rates['logicalMBps'])
    else:
        lines.append('Collection rate: unavailable (' + rates.get('reason', 'no_comparable_snapshot') + ')')
    physical = report.get('physical', {})
    for label in ('database', 'logs'):
        row = physical.get(label, {})
        size = row.get('bytes')
        if type(size) is int:
            delta = row.get('deltaBytes')
            lines.append(label.title() + ': %.3f MB' % (size / 1000000) +
                         (' (%+.3f MB since previous snapshot)' % (delta / 1000000) if type(delta) is int else ' (no comparable delta)'))
    runtime = report.get('runtime', {})
    live = runtime.get('live', {})
    if live:
        def memory(value):
            return 'unknown' if value is None else '%.1f MiB' % (value / 1048576)
        cpu = live.get('cpuPercent')
        lines.append('Live runtime snapshot: mains=%s, processes=%s, CPU=%s, RSS=%s, private=%s' %
                     (live.get('mainProcessCount', '?'), live.get('processCount', '?'),
                      'unknown' if cpu is None else '%.1f%% (100%% per core)' % cpu,
                      memory(live.get('rssBytes')), memory(live.get('privateBytes'))))
        for process in live.get('mainProcesses', []):
            lines.append('  Main PID=%s, started=%s' % (process['pid'], _when(process['startedAt'])))
    system = runtime.get('system', {})
    if system:
        lines.append('System runtime snapshot: CPU=%s%%, RAM=%.2f/%.2f GB (%s%%)' %
                     (system.get('cpuPercent'), system.get('memoryUsedBytes', 0) / 1000000000,
                      system.get('memoryTotalBytes', 0) / 1000000000, system.get('memoryPercent')))
    for sensor in runtime.get('temperatures', [])[:4]:
        lines.append('Temperature %s/%s: %s C' % (sensor.get('chip', '?'), sensor.get('label', '?'), sensor.get('temperatureC')))
    gpu = runtime.get('gpu', {})
    for device in gpu.get('devices', []):
        lines.append('GPU %s runtime snapshot: utilization=%s%%, memory=%s/%s MiB, temperature=%s C' %
                     (device.get('index'), device.get('utilizationPercent'), device.get('memoryUsedMiB'),
                      device.get('memoryTotalMiB'), device.get('temperatureC')))
    paper = report.get('paper')
    if isinstance(paper, dict) and paper.get('status') != 'not_requested':
        coverage = paper.get('coverage', {})
        lines.append('Paper stability: %s; samples=%s/%s, missing=%s, failed=%s, skipped=%s' %
                     (paper.get('status', 'unavailable'), coverage.get('observedSamples', 0),
                      coverage.get('expectedSamples', '?'), coverage.get('missingSamples', '?'),
                      coverage.get('failedSamples', '?'), coverage.get('skippedSamples', '?')))
        for account, row in paper.get('accounts', {}).items():
            metrics = row.get('metrics', {})
            opened = metrics.get('nOpenPositions', {})
            lines.append('  %s: observed=%s, open positions=%s -> %s, pending symbols=%s' %
                         (account, row.get('observations', 0), opened.get('first'), opened.get('last'),
                          ','.join(sorted(row.get('pendingSymbols', {}))) or 'none observed'))
        for name, timing in paper.get('latencies', {}).get('stages', {}).items():
            if timing.get('fullMinuteDelayCount', 0):
                worst = timing.get('worst') or {}
                lines.append('  Paper delay %s: full-minute=%s, max=%sms, symbol=%s, time=%s, recoveries=%s' %
                             (name, timing['fullMinuteDelayCount'], timing.get('max'),
                              worst.get('symbol'), _when(worst['epoch']) if type(worst.get('epoch')) in (int, float) else '?',
                              timing.get('recoveries', 0)))
        lines.append('  Paper decisions: ' + str(paper.get('decisions', {}).get('status', 'unavailable')))
    issues = report.get('issues', [])
    lines.append('Issues: ' + str(len(issues)) + '; outstanding gap groups: ' + str(len(market.get('outstanding_gaps', []))))
    for gap in market.get('outstanding_gaps', [])[:15]:
        if isinstance(gap, dict):
            lines.append('  Gap %s %s %s .. %s: %s' %
                         (gap.get('symbol', '?'), gap.get('target', '?'), _when(gap['start']), _when(gap['end']),
                          ', '.join(gap.get('reasons', []))))
    if len(market.get('outstanding_gaps', [])) > 15:
        lines.append('  ... use --json for all outstanding gaps.')
    for issue in issues[:30]:
        if isinstance(issue, dict):
            fields = [str(issue[key]) for key in ('component', 'code', 'symbol', 'target', 'message')
                      if isinstance(issue.get(key), (str, int))]
            lines.append('  - ' + ': '.join(fields))
    if len(issues) > 30:
        lines.append('  ... use --json for all issues.')
    return '\n'.join(lines)


def runInspection(root, arguments):
    """Return output and an exit status for both standalone and interactive CLI."""
    arguments = list(arguments)
    if arguments and arguments[0] == 'diagnostics':
        from common.diagnostics.cli import runDiagnostics
        return runDiagnostics(Path(root), 'live', arguments[1:])
    argumentParser = parser()
    options = argumentParser.parse_args(list(arguments))
    if options.help:
        return argumentParser.format_help(), 0
    if options.last and any(value is not None for value in (options.start, options.end, options.resumeFrom)):
        raise ValueError('--last cannot be combined with a time window or --resume-from.')
    if options.hourly and (options.start is not None or options.end is not None):
        raise ValueError('--hourly uses an automatic checkpoint; use --resume-from for its initial start and omit --hourly for manual --from/--to windows.')
    report = inspectCollection(Path(root), options.start, options.end, hourly=options.hourly,
                               last=options.last, resumeFrom=options.resumeFrom)
    output = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) if options.json else formatReport(report)
    return output, 0 if report.get('status') == 'ok' else 1


def errorOutput(error, jsonOutput=False):
    if jsonOutput:
        return json.dumps({'status': 'error', 'errorType': type(error).__name__})
    detail = str(error) if isinstance(error, ValueError) else type(error).__name__
    return 'Collection inspection failed: ' + detail


def main(argv=None, *, root=None):
    arguments = sys.argv[1:] if argv is None else list(argv)
    try:
        output, code = runInspection(Path(root) if root is not None else Path(__file__).resolve().parents[4],
                                     arguments)
    except Exception as error:
        # Errors from DB drivers, settings, and process inspection may contain credentials.
        print(errorOutput(error, '--json' in arguments), file=sys.stdout if '--json' in arguments else sys.stderr)
        return 2
    print(output)
    return code
