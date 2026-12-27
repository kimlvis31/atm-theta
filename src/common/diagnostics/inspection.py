"""Read-only, JSON-safe inspection shared by CLI and future GUI clients."""
import json
import re
from pathlib import Path


_RUN = re.compile(r'^\d{8}T\d{6}Z-[a-f0-9]{12}$')


class FrequencyAccumulator:
    """Aggregate every retained event before display truncation, within fixed bounds.

    repeatCount is the number of new observations carried by this packet;
    occurrence/occurrences are lifetime totals and must not be summed across a
    window. Request/clear effects with one trace count as one linked episode.
    """
    def __init__(self):
        self.groups, self.episodes = {}, {}
        self.exact = True

    def feed(self, event):
        from .rules import identity, classifyEvent, SEVERITY
        if event.get('kind') not in ('incident', 'recovery'):
            return
        key, level = identity(event), classifyEvent(event)
        group = self.groups.get(key)
        incident = event.get('incidentId') or event.get('eventId')
        linked = event.get('trace') and event.get('name') in ('order_request_failed', 'clear_incomplete')
        episodeKey = (key, event['trace'] if linked else incident)
        episode = self.episodes.get(episodeKey)
        if (group is None and len(self.groups) >= 1024) or (episode is None and len(self.episodes) >= 4096):
            self.exact = False
            return
        if group is None:
            group = self.groups[key] = {'identity': key, 'name': 'order_effect' if linked else event.get('name'),
                                        'process': event.get('process'), 'level': level, 'incidents': 0,
                                        'occurrences': 0, 'recoveries': 0,
                                        'firstUtc': event.get('utc'), 'lastUtc': event.get('utc')}
        if episode is None:
            episode = self.episodes[episodeKey] = {'counts': {}, 'recovered': set(), 'started': False,
                                                   'countedRecovery': False, 'maximum': 0}
        group['lastUtc'] = event.get('utc')
        if SEVERITY[level] > SEVERITY[group['level']]:
            group['level'] = level
        previous = episode['counts'].get(incident, 0)
        if 'repeatCount' in event:
            increment = max(0, event['repeatCount'])
        elif event.get('kind') == 'incident':
            increment = max(0, event.get('occurrence', 1) - previous)
        else:
            increment = max(0, event.get('occurrences', previous) - previous)
        episode['counts'][incident] = previous + increment
        maximum = max(episode['counts'].values(), default = 0)
        group['occurrences'] += maximum - episode['maximum']
        episode['maximum'] = maximum
        if event.get('kind') == 'incident':
            group['incidents'] += int(not episode['started'])
            episode['started'] = True
        else:
            episode['recovered'].add(incident)
        recovered = bool(episode['recovered']) and set(episode['counts']).issubset(episode['recovered'])
        if recovered != episode['countedRecovery']:
            group['recoveries'] += 1 if recovered else -1
            episode['countedRecovery'] = recovered

    def result(self):
        rows = sorted(self.groups.values(), key = lambda row: (-row['occurrences'], row['identity']))
        return {'rows': rows, 'counts': {'incidents': sum(row['incidents'] for row in rows),
                                        'occurrences': sum(row['occurrences'] for row in rows),
                                        'recoveries': sum(row['recoveries'] for row in rows)},
                'exact': self.exact, 'reason': None if self.exact else 'frequency_capacity_exceeded'}


def assess(report):
    """Add evidence based health and frequencies to the shared report contract.

    Availability is independent from health. An old unresolved incident from a
    completed/failed run stays unconfirmed, rather than becoming a new failure.
    Counts are exact for retained evidence; truncation explicitly marks a lower
    bound. Compact presentation never recalculates them from its displayed rows.
    """
    from .rules import classifyEvent, identity, SEVERITY
    rows, active = [], {}
    recoveredIds = set()
    for original in report.get('incidents', []):
        event = dict(original)
        event['level'] = classifyEvent(event)
        event['identity'] = identity(event)
        incident = event.get('incidentId') or event.get('eventId')
        if event.get('kind') == 'recovery' and incident:
            recoveredIds.add(incident)
        rows.append(event)
    for event in rows:
        incident = event.get('incidentId') or event.get('eventId')
        if event.get('kind') == 'incident':
            active[incident] = event
        event['resolved'] = incident in recoveredIds
        event['resolution'] = 'observed_recovery' if event['resolved'] else 'unconfirmed'
    unresolved = [row for key, row in active.items() if key not in recoveredIds]
    health = report.setdefault('health', {})
    errors = report.get('errors', [])
    lower = any('truncat' in str(error) or 'limit' in str(error) for error in errors)
    evidence = report.get('eventFrequencies')
    if not isinstance(evidence, dict):
        accumulator = FrequencyAccumulator()
        for row in rows:
            accumulator.feed(row)
        evidence = accumulator.result()
        evidence['exact'] = evidence['exact'] and not lower
    frequencies = [dict(row) for row in evidence.get('rows', [])]
    seconds = report.get('window', {}).get('end', 0) - report.get('window', {}).get('start', 0)
    for row in frequencies:
        row['occurrences_per_hour'] = row['occurrences'] * 3600 / seconds if seconds > 0 else None
    # Metadata unresolved counts can include incidents outside this window.
    health.update({'incidentCounts': {**evidence.get('counts', {}),
                                     'scope': 'retained_requested_window', 'exact': evidence.get('exact', False)},
                   'currentHealthConfirmed': False})
    abnormal = [row for row in unresolved if SEVERITY[row['level']] > 0]
    worst = max(abnormal, key = lambda row: SEVERITY[row['level']], default = None)
    if report.get('status') == 'unavailable':
        level, reason = 'UNKNOWN', 'diagnostics_unavailable'
    elif worst:
        level, reason = worst['level'], 'unresolved_observed_effect'
    elif health.get('producerDropped', 0) or health.get('storageDropped', 0):
        level, reason = 'WARNING', 'diagnostics_evidence_loss'
    elif report.get('status') != 'available' or health.get('unresolvedIncidents', 0) > len(unresolved):
        level, reason = 'UNKNOWN', 'incomplete_or_out_of_window_evidence'
    else:
        actualRecovery = any(row.get('kind') == 'recovery' and not row.get('expectedOutcome') for row in rows)
        level, reason = ('RECOVERED', 'observed_recovery') if actualRecovery else ('NORMAL', 'no_observed_abnormality')
    health.update(level = level, reason = reason,
                  semantics = 'requested-window evidence; absence of incidents does not prove all subsystems healthy')
    runs = {run.get('run'): run for run in report.get('runs', [])}
    worstRun = worst.get('run') if worst else None
    oldWorst = worstRun is not None and worstRun in runs and runs[worstRun].get('status') != 'running'
    if worst and (oldWorst or all(run.get('status') != 'running' for run in runs.values())):
        health.update(level = 'UNKNOWN', observedLevel = level, reason = 'previous_run_unresolved_unconfirmed')
    report['incidents'], report['frequencies'] = rows, frequencies
    from .rules import CATALOGUE
    report['ruleCoverage'] = dict(CATALOGUE)
    sensorCoverage = []
    for sensor in ('cpu_temperature', 'process_network_io'):
        observed = [row for row in report.get('coverage', []) if row.get('metric') == sensor]
        if observed:
            sensorCoverage.append({'metric': sensor, 'level': 'UNKNOWN', 'observations': observed[:8]})
    report['sensorCoverage'] = sensorCoverage
    report['level'] = health['level']
    return report


def inspect(root, mode, start = None, end = None, *, level = None, unresolved = False,
            recovery = False, process = None, metric = None):
    """Return UTC epoch-second [start,end) windows; empty data is unavailable.

    Keys: status, window, runs, metrics, incidents, resources, coverage,
    bottlenecks, comparison, health, errors. No file is created or modified.
    """
    if mode not in ('live', 'research'):
        raise ValueError('diagnostics mode must be live or research')
    from .storage import readInspection
    report = assess(readInspection(Path(root), mode, start, end))
    from .rules import LEVELS
    levels = {str(value).upper() for value in (level if isinstance(level, (tuple, list, set)) else [level])} if level else None
    if levels and not levels.issubset(LEVELS):
        raise ValueError('Unknown diagnostics level.')
    report['incidents'] = [row for row in report['incidents']
                           if (not levels or row['level'] in levels)
                           and (not unresolved or (row.get('kind') == 'incident' and not row['resolved']))
                           and (not recovery or row.get('kind') == 'recovery')
                           and (not process or row.get('process') == process)]
    report['frequencies'] = [row for row in report['frequencies']
                             if (not levels or row['level'] in levels) and (not process or row.get('process') == process)]
    report['metrics'] = [row for row in report.get('metrics', [])
                         if (not process or row.get('process') == process) and (not metric or row.get('name') == metric)]
    report['filters'] = {'level': sorted(levels) if levels else [], 'unresolved': unresolved,
                         'recovery': recovery, 'process': process, 'metric': metric}
    return report


def query(root, mode, start = None, end = None, *, metric = None, process = None, resolution = None):
    """Unified UI/CLI time-series API, backed only by diagnostic storage."""
    from .series import query as querySeries
    return querySeries(root, mode, start, end, metric = metric, process = process, resolution = resolution)


def eventHistory(root, mode, start, end, *, process = None, level = None):
    """Indexed hourly incident deltas for CLI/UI; never falls back to raw logs.

    History is evidence of observations, not a statement of current unresolved
    health. A missing legacy index remains partial rather than inventing zeros.
    """
    if mode not in ('live', 'research'):
        raise ValueError('diagnostics mode must be live or research')
    from .series import event_history
    from .rules import LEVELS
    levels = list(dict.fromkeys(str(value).upper() for value in level)) if isinstance(level, (list, tuple, set)) else [str(level).upper()] if level else [None]
    if any(value is not None and value not in LEVELS for value in levels):
        raise ValueError('Unknown diagnostics level.')
    documents = [event_history(root, mode, start, end, process = process, level = value) for value in levels]
    result = {'status': 'available', 'window': {'start': start, 'end': end, 'endExclusive': True},
              'hours': [], 'counts': dict.fromkeys(('incidents', 'occurrences', 'recoveries'), 0),
              'exact': True, 'hoursTruncated': False, 'errors': [], 'source': 'indexed_diagnostics',
              'semantics': 'incident observation deltas, not order attempts; order_response observation counts measure responses; empty hours do not establish coverage'}
    for document in documents:
        if document.get('status') != 'available':
            result['status'] = 'partial'
        result['exact'] = result['exact'] and document.get('exact', False)
        result['hoursTruncated'] = result['hoursTruncated'] or document.get('hoursTruncated', False)
        result['hours'].extend(document.get('hours', []))
        result['errors'].extend(error for error in document.get('errors', []) if error not in result['errors'])
        for key in result['counts']:
            result['counts'][key] += document.get('counts', {}).get(key, 0)
    result['hours'].sort(key = lambda row: (row.get('utc', 0), row.get('process') or '', row.get('name') or '', row.get('level') or ''))
    if len(result['hours']) > 8192:
        result['hours'] = result['hours'][:8192]
        result['hoursTruncated'], result['status'] = True, 'partial'
    if all(document.get('status') == 'unavailable' for document in documents):
        result['status'] = 'partial' if (Path(root) / 'logs' / mode / 'diagnostics').exists() else 'unavailable'
        result['exact'] = False
        result['errors'].append('legacy_or_index_coverage_unavailable')
    return result
