"""Read-only, JSON-safe inspection shared by CLI and future GUI clients."""
import json
import math
import re
from pathlib import Path


_RUN = re.compile(r'^\d{8}T\d{6}Z-[a-f0-9]{12}$')


class LiveStatusAccumulator:
    """Keep complete latest snapshot batches, independent of file scan order."""
    def __init__(self):
        self.sources = {}
        self.truncated = False

    @staticmethod
    def _analysisRows(rows):
        """Reassemble received detail parts without allocating from claimed totals."""
        fields = ('missingGeneralIndicators', 'nnaMissingKeys', 'nnaStatus', 'strategyInputsReady')
        assembled, groups, complete = [], {}, True
        for original in rows:
            if 'analysisDetailBatch' not in original and 'analysisDetailBatches' not in original:
                assembled.append(original)
                continue
            batch, batches = original.get('analysisDetailBatch'), original.get('analysisDetailBatches')
            if (type(batch) is not int or type(batches) is not int or not 0 <= batch < batches
                    or type(original.get('symbol')) is not str or type(original.get('code')) is not str):
                complete = False
                continue
            key = (original['symbol'], original['code'])
            group = groups.get(key)
            if group is None:
                group = groups[key] = {'batches': batches, 'parts': {}, 'row': {}}
                assembled.append(group['row'])
            if group['batches'] != batches:
                complete = False
            group['parts'][batch] = original
        for group in groups.values():
            parts = group['parts']
            complete &= len(parts) == group['batches']
            row = group['row']
            row.update(parts[min(parts)])
            row.pop('analysisDetailBatch', None)
            row.pop('analysisDetailBatches', None)
            for field in fields:
                merged = {} if field == 'strategyInputsReady' else []
                for batch in sorted(parts):
                    value = parts[batch].get(field)
                    if type(value) is not type(merged):
                        complete = False
                    elif isinstance(merged, dict):
                        merged.update(value)
                    else:
                        merged.extend(value)
                row[field] = merged
        return assembled, complete

    def feed(self, packet, run):
        name = packet.get('name')
        if name not in ('accounts', 'analyses'):
            return
        observed = packet.get('observedUtc', packet.get('utc'))
        sequence = packet.get('sequence', 0)
        batch, batches = packet.get('batch', 0), packet.get('batches', 1)
        if (type(observed) not in (int, float) or not math.isfinite(observed) or
                type(sequence) is not int or type(batch) is not int or type(batches) is not int or
                not 0 <= batch < batches):
            self.truncated = True
            return
        key = (packet.get('process'), name)
        source = self.sources.get(key)
        producer = (run, packet.get('instance'))
        sameProducer = source is not None and source['producer'] == producer
        if source is not None and not sameProducer and observed < source['observedUtc']:
            return
        identity = packet.get('snapshot') or (observed,)
        if sameProducer and source['snapshot'] != identity and sequence < source['sequence'] and observed > source['observedUtc']:
            # Hour filenames follow wall time; a backward clock change can make
            # a later sequence appear earlier in the file scan.
            source['clockChanged'] = True
        if source is None or not sameProducer or source['snapshot'] != identity and sequence > source['sequence']:
            source = self.sources[key] = {'snapshot': identity, 'observedUtc': observed, 'sequence': sequence,
                                          'batches': batches, 'parts': {}, 'totalRows': packet.get('totalRows'),
                                          'clockChanged': source is not None and observed < source['observedUtc'],
                                          'producer': producer,
                                          'run': run, 'process': packet.get('process'), 'omittedRows': 0,
                                          'previousParts': source['parts'] if sameProducer else {},
                                          'previousObservedUtc': source['observedUtc'] if sameProducer else None}
        if source['snapshot'] != identity:
            return
        if batch not in source['parts'] or sequence > source['parts'][batch][0]:
            source['parts'][batch] = (sequence, packet.get('rows', [])[:50])
        source['sequence'] = max(sequence, source['sequence'])
        source['omittedRows'] += packet.get('omittedRows', 0)

    def result(self, end):
        result = {'status': 'available', 'accounts': [], 'analyses': [], 'coverage': {}, 'counts': {},
                  'asOf': end, 'semantics': 'latest observed requested-window snapshot; not current health'}
        for name in ('accounts', 'analyses'):
            candidates = [source for key, source in self.sources.items() if key[-1] == name]
            source = max(candidates, key=lambda row: (row['observedUtc'], row['sequence']), default=None)
            if source is None:
                result['coverage'][name] = {'status': 'unavailable', 'reason': 'no_status_snapshot_in_requested_window'}
                result['status'] = 'partial'
                continue
            rows = [row for batch in sorted(source['parts']) for row in source['parts'][batch][1]]
            complete = (len(source['parts']) == source['batches'] and not source['omittedRows'] and
                        (source['totalRows'] is None or source['totalRows'] == len(rows)))
            coverage = {'status': 'available' if complete else 'partial', 'observedUtc': source['observedUtc'],
                         'ageAtWindowEnd_s': end-source['observedUtc'], 'expectedBatches': source['batches'],
                         'observedBatches': len(source['parts']), 'expectedRows': source['totalRows'],
                         'observedRows': len(rows), 'omittedRows': source['omittedRows'],
                         'clockChanged': source['clockChanged'], 'run': source['run']}
            result['coverage'][name] = coverage
            result['counts'][name+'Rows'] = len(rows)
            if not complete or source['clockChanged'] or end-source['observedUtc'] > 90:
                result['status'] = 'partial'
                coverage['reason'] = ('snapshot_clock_changed' if source['clockChanged'] else
                                      'status_snapshot_stale' if end-source['observedUtc'] > 90 else 'snapshot_batches_incomplete')
            if name == 'accounts':
                accounts = {}
                previous = {}
                for _, earlierRows in source['previousParts'].values():
                    for earlier in earlierRows:
                        previous.setdefault(earlier.get('worker'), {}).update(earlier.get('positions', {}))
                for original in rows:
                    worker = original.get('worker')
                    row = accounts.setdefault(worker, {**original, 'positions': {}, 'observedSymbolBatches': []})
                    row['positions'].update(original.get('positions', {}))
                    row['observedSymbolBatches'].append(original.get('symbolBatch', 0))
                for row in accounts.values():
                    if len(set(row['observedSymbolBatches'])) != row.get('symbolBatches', 1):
                        result['status'] = coverage['status'] = 'partial'
                        coverage['reason'] = 'account_symbol_batches_incomplete'
                    for symbol, position in row['positions'].items():
                        evaluation = position.get('evaluation')
                        position['evaluationStatus'] = ('not_observed' if evaluation is None else
                                                         'expired_evaluation' if evaluation.get('expired') else 'evaluated')
                        position['processingStatus'] = ('queued' if position.get('analysisQueueDepth', 0) else
                                                         'idle_observed' if evaluation is not None else 'unknown')
                        earlier = previous.get(row.get('worker'), {}).get(symbol)
                        position['previousSnapshotObservedUtc'] = source['previousObservedUtc']
                        position['evaluationChangedSincePreviousSnapshot'] = (None if earlier is None else
                            earlier.get('evaluation') != evaluation)
                        position['queuePersistedAcrossSnapshots'] = (None if earlier is None else
                            bool(position.get('analysisQueueDepth') and earlier.get('analysisQueueDepth')))
                result[name] = list(accounts.values())
                result['counts']['accounts'] = len(accounts)
                result['counts']['positions'] = sum(len(row['positions']) for row in accounts.values())
            else:
                rows, detailsComplete = self._analysisRows(rows)
                result['counts'][name+'Rows'] = len(rows)
                if not detailsComplete:
                    result['status'] = coverage['status'] = 'partial'
                    coverage['reason'] = 'analysis_detail_batches_incomplete'
                for row in rows:
                    received = row.get('lastReceived')
                    row['expectedCloseAgeAtSnapshot_s'] = source['observedUtc']-received-60 if type(received) in (int, float) else None
                    row['receivalStatus'] = row.get('chronologicalStatus', 'unknown')
                    if row.get('nnaStatusOmitted', 0) or row.get('strategyInputsOmitted', 0):
                        result['status'] = coverage['status'] = 'partial'
                        coverage['reason'] = 'readiness_detail_truncated'
                result[name] = rows
        analyses = {(row.get('symbol'), row.get('code')): row for row in result['analyses']}
        for account in result['accounts']:
            for symbol, position in account.get('positions', {}).items():
                analysis = analyses.get((symbol, position.get('code')))
                output = (analysis or {}).get('latestOutputTimestamp')
                evaluation = position.get('evaluation') or {}
                evaluated = evaluation.get('timestamp')
                pending = type(output) in (int, float) and (evaluated is None or output > evaluated)
                position['latestOutputTimestamp'] = output
                position['evaluationLag_s'] = output-evaluated if type(output) in (int, float) and type(evaluated) in (int, float) else None
                if position.get('orderUncertain'):
                    position['processingStatus'] = 'order_uncertain'
                elif position.get('clearPending'):
                    position['processingStatus'] = 'clear_pending'
                elif position.get('orderPending'):
                    position['processingStatus'] = 'order_pending'
                elif not account.get('tradeStatus') or not position.get('tradeStatus'):
                    position['processingStatus'] = 'trading_inactive'
                elif pending:
                    stalled = position.get('queuePersistedAcrossSnapshots') and position.get('evaluationChangedSincePreviousSnapshot') is False
                    position['processingStatus'] = 'queue_stall_observed' if stalled else 'latest_output_not_evaluated'
                elif evaluation and position.get('handlerCount') == 0:
                    position['processingStatus'] = 'evaluated_no_signal'
        summary = {'accounts': len(result['accounts']), 'positions': 0, 'evaluated': 0, 'notEvaluated': 0,
                   'queueStalls': 0, 'pendingOrders': 0, 'uncertainOrders': 0, 'pendingClears': 0,
                   'inactive': 0, 'noSignal': 0, 'missingPrice': 0, 'latestOutputNotEvaluated': 0,
                   'totalSymbols': 0, 'unconfiguredSymbols': 0}
        summaries = []
        def priority(position):
            status = position.get('processingStatus')
            return (0 if position.get('orderUncertain') else 1 if status == 'queue_stall_observed' else
                    2 if status == 'latest_output_not_evaluated' else 3 if position.get('clearPending') else
                    4 if not position.get('hasCurrentPrice', True) else 5)
        for account in result['accounts']:
            positions = account.get('positions', {})
            summary['positions'] += len(positions)
            summary['totalSymbols'] += account.get('totalSymbolCount', len(positions))
            summary['unconfiguredSymbols'] += account.get('unconfiguredSymbolCount', 0)
            flags = {'pendingOrders': sum(bool(row.get('orderPending')) for row in positions.values()),
                     'uncertainOrders': sum(bool(row.get('orderUncertain')) for row in positions.values()),
                     'pendingClears': sum(bool(row.get('clearPending')) for row in positions.values()),
                     'queueStalls': sum(row.get('processingStatus') == 'queue_stall_observed' for row in positions.values()),
                     'latestOutputNotEvaluated': sum(row.get('processingStatus') == 'latest_output_not_evaluated' for row in positions.values()),
                     'inactive': sum(row.get('processingStatus') == 'trading_inactive' for row in positions.values()),
                     'noSignal': sum(row.get('processingStatus') == 'evaluated_no_signal' for row in positions.values()),
                     'missingPrice': sum(row.get('hasCurrentPrice') is False for row in positions.values()),
                     'evaluated': sum(row.get('evaluation') is not None for row in positions.values()),
                     'notEvaluated': sum(row.get('evaluation') is None for row in positions.values())}
            for key, value in flags.items():
                summary[key] += value
            summaries.append({'worker': account.get('worker'), 'virtual': account.get('virtual'),
                              'tradeStatus': account.get('tradeStatus'), 'positions': len(positions),
                              'totalSymbols': account.get('totalSymbolCount', len(positions)),
                              'unconfiguredSymbols': account.get('unconfiguredSymbolCount', 0), **flags})
            account['positions'] = dict(sorted(positions.items(), key=lambda item: (priority(item[1]), item[0])))
        result['accounts'].sort(key=lambda row: min((priority(p) for p in row.get('positions', {}).values()), default=6))
        result['analyses'].sort(key=lambda row: (row.get('chronologicalStatus') == 'current', row.get('symbol') or ''))
        summaries.sort(key=lambda row: (-row['uncertainOrders'], -row['queueStalls'], -row['latestOutputNotEvaluated'],
                                        -row['pendingClears'], -row['missingPrice']))
        result['summary'], result['accountSummary'] = summary, summaries
        if not self.sources:
            result['status'] = 'unavailable'
        if self.truncated:
            result['status'], result['truncated'] = 'partial', True
        for coverage in result['coverage'].values():
            coverage['complete'] = coverage.get('status') == 'available' and not coverage.get('reason')
        return result


class FrequencyAccumulator:
    """Aggregate every retained event before display truncation.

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


class LifecycleAccumulator:
    """Count the scanned window before bounded detail presentation."""
    def __init__(self):
        self.stages, self.orders = {}, set()
        self.decisions, self.switches, self.records = 0, 0, 0
        self.orderCountExact, self.stageCountsExact = True, True

    def feed(self, event):
        name, tags = event.get('name'), event.get('tags', {})
        if name not in ('order_detail', 'decision_detail', 'configuration_switch'):
            return
        self.records += 1
        count = event.get('repeatCount', 1)
        key = name+':'+str(tags.get('stage', 'unknown'))+':'+str(tags.get('reason', 'unspecified'))
        self.stages[key] = self.stages.get(key, 0)+count
        if name == 'order_detail' and event.get('trace'):
            identity = (event.get('process'), tags.get('worker'), event['trace'])
            self.orders.add(identity)
        self.decisions += count if name == 'decision_detail' else 0
        if (name == 'configuration_switch' and tags.get('stage') == 'after'
                and tags.get('reason') in ('configuration_loaded', 'configuration_changed',
                                           'configuration_reloaded', 'configuration_cleared')):
            self.switches += count

    def result(self):
        return {'ordersObserved': len(self.orders), 'orderCountExact': self.orderCountExact,
                'decisionObservations': self.decisions, 'configurationChanges': self.switches,
                'recordsScanned': self.records, 'stages': dict(self.stages), 'stageCountsExact': self.stageCountsExact,
                'detailField': 'evidence', 'correlation': 'trace, worker, configurationTrace, analysisTrace, decisionTrace',
                'semantics': 'all scanned requested-window records before detail caps; window boundaries and input loss may clip lifecycles'}


def lifecycleSummary(events):
    state = LifecycleAccumulator()
    for event in events:
        state.feed(event)
    return state.result()


def inspect(root, mode, start = None, end = None, *, level = None, unresolved = False,
            recovery = False, process = None, metric = None):
    """Return UTC epoch-second [start,end) windows; empty data is unavailable.

    Keys: status, window, runs, metrics, incidents, resources, coverage,
    bottlenecks, comparison, health, errors. No file is created or modified.
    """
    if mode not in ('live', 'research'):
        raise ValueError('diagnostics mode must be live or research')
    from .storage import readInspection
    report = assess(readInspection(Path(root), mode, start, end, process=process))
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
    report['evidence'] = [row for row in report.get('evidence', [])
                          if not process or row.get('process') == process]
    report.setdefault('lifecycleSummary', lifecycleSummary(report['evidence']))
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
