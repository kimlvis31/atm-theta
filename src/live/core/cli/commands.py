"""Live CLI commands for explicitly allowed IPC operations and launch workflows."""
import queue
import math
import shlex
import threading
from common.cli.console import _privateCommand, safeFields
from common.diagnostics.cli import OPTIONS as DIAGNOSTIC_OPTIONS
from live.core.cli.aaf import readAAF, safeActivationError
from live.core.cli.generate_aaf import generatePrompt
from live.core.cli.launch import identifier, readInput, validate


_AAF_FAILURES = {'REGISTRATIONREQUIRED', 'INVALIDPARAMETERS', 'UIDNOTALLOWED', 'VIRTUALACCOUNT',
                 'ALREADYACTIVE', 'ONGOINGREQUEST', 'INVALIDSTATE', 'INVALIDPASSWORD',
                 'DECRYPTIONFAILED', 'DUPLICATEUID', 'REGISTRATIONFAILED', 'ACTIVATIONFAILED',
                 'INVALIDRESPONSE', 'REQUESTFAILED', 'CLEANUPFAILED', 'TIMEOUT',
                 'SERVERUNAVAILABLE', 'ORDERSTATUSPENDING', 'MAXACTIVATIONREACHED', 'UIDMISMATCH',
                 'FUTURESDISABLED', 'UNEXPECTEDERROR', 'ACTIVATIONERROR'}

_AAF_ERROR_HELP = {'TIMESTAMP_REJECTED': 'Check the computer clock and time synchronization.',
                   'SIGNATURE_REJECTED': 'Check that the API key and secret belong together; regenerate the AAF if needed.',
                   'API_KEY_REJECTED': 'Check the API key and regenerate the AAF if needed.',
                   'API_ACCESS_DENIED': 'Check API permissions, the IP allowlist, and key validity.',
                   'RATE_LIMITED': 'Wait for the exchange restriction to expire before retrying.',
                   'NETWORK_TIMEOUT': 'Check network connectivity before retrying.',
                   'NETWORK_UNAVAILABLE': 'Check network connectivity before retrying.',
                   'INVALID_RESPONSE': 'Inspect local worker status before retrying.',
                   'UNEXPECTED_ERROR': 'Inspect local worker status before retrying.'}

_STREAM_COUNTERS = ('connections', 'gaps', 'retries', 'errors', 'freshBaselines', 'events',
                    'accountEvents', 'orderEvents', 'configEvents', 'comparisons', 'compared',
                    'mismatches', 'missing', 'notVerified', 'inFlight', 'restSuccesses', 'restFailures',
                    'keySuccesses', 'keyFailures', 'budgetDenied', 'snapshotsSuperseded',
                    'snapshotsRejected', 'loggerErrors', 'baselineRequests', 'rotations', 'eventToRestSuperseded')
_STREAM_COMPARISON = ('compared', 'mismatches', 'missing', 'notVerified', 'inFlight', 'skipped',
                      'events', 'orders', 'fills', 'duplicates', 'stale', 'malformed')
_STREAM_FIELDS = ('walletBalance', 'crossWalletBalance', 'quantity', 'entryPrice',
                  'isolatedWalletBalance', 'isolated', 'leverage', 'positionInitialMargin',
                  'openOrderInitialMargin', 'unrealizedPNL', 'availableBalance', 'marginBalance')
_STREAM_REASON_CODES = ('missing-account-update', 'event-in-flight', 'not-observable',
                        'missing-stream-state', 'value-mismatch', 'missing-baseline-row')


def _streamDiagnostics(result):
    if type(result) is not dict or result.get('result') is not True or type(result.get('diagnostics')) is not dict:
        return None
    source = result['diagnostics']
    report = {}
    # Values remain bounded, typed diagnostics even if a malformed worker reply
    # includes credential or account data in an unexpected field.
    if source.get('status') in ('disabled', 'stopped', 'starting', 'connecting', 'connected', 'resync',
                               'ready', 'error', 'backoff', 'baseline_ready', 'idle_unverified',
                               'observing', 'worker_failed', 'stopping', 'observer_failed'):
        report['status'] = source['status']
    for name in ('connected', 'awaitingFreshBaseline'):
        if type(source.get(name)) is bool:
            report[name] = source[name]
    if source.get('reason') in ('connected', 'queue_overflow', 'observer_failed', 'malformed_event',
                                'rotation', 'stream_interrupted', 'event_state_invalidated'):
        report['reason'] = source['reason']
    if source.get('errorCode') in ('rate_limited', 'key_redirect_rejected', 'listen_key_changed',
                                   'listen_key_expired', 'invalid_listen_key', 'transport_timeout', 'transport_unavailable'):
        report['errorCode'] = source['errorCode']
    for name in ('lastEventAge_s', 'lastComparisonAge_s', 'intervalSeconds'):
        value = source.get(name)
        if value is None or (type(value) in (int, float) and math.isfinite(value) and value >= 0):
            report[name] = value
    for name in ('total', 'interval'):
        counters = source.get(name)
        if type(counters) is dict:
            report[name] = {key: counters[key] for key in _STREAM_COUNTERS
                            if type(counters.get(key)) is int and counters[key] >= 0}
    timings = source.get('timings')
    if type(timings) is dict:
        report['timings'] = {}
        for name in ('rest', 'eventLatency', 'comparison', 'key', 'eventToRest'):
            group = timings.get(name)
            if type(group) is dict:
                report['timings'][name] = {key: group[key] for key in ('samples', 'mean_ms', 'max_ms')
                                            if key in group and (group[key] is None or
                                            (type(group[key]) in (int, float) and math.isfinite(group[key]) and group[key] >= 0))}
    comparison = source.get('comparison')
    if type(comparison) is dict:
        selected = {key: comparison[key] for key in _STREAM_COMPARISON
                    if type(comparison.get(key)) is int and comparison[key] >= 0}
        if type(comparison.get('seeded')) is bool:
            selected['seeded'] = comparison['seeded']
        if comparison.get('status') in ('seeded', 'matched', 'partial', 'in-flight', 'mismatch'):
            selected['status'] = comparison['status']
        counts = comparison.get('reasonCounts')
        if type(counts) is dict:
            reasons = {'state:initial-seed', 'state:stream-invalidated'} | {
                field + ':' + reason for field in (*_STREAM_FIELDS, 'asset', 'position') for reason in _STREAM_REASON_CODES}
            selected['reasonCounts'] = {key: counts[key] for key in reasons
                                        if type(counts.get(key)) is int and counts[key] >= 0}
        coverage = comparison.get('coverage')
        if type(coverage) is dict:
            selected['coverage'] = {}
            for key in (group + '.' + field for group in ('asset', 'position') for field in _STREAM_FIELDS):
                row = coverage.get(key)
                if type(row) is dict:
                    selected['coverage'][key] = {name: row[name] for name in ('compared', 'notVerified')
                                                  if type(row.get(name)) is int and row[name] >= 0}
        report['comparison'] = selected
    return report


class LiveCommands:
    help = ('diagnostics [--period 1h|--from ISO_MINUTE --to ISO_MINUTE] [--level LEVEL] [--unresolved|--recovery] [--incidents|--frequencies] [--timeseries|--graph] [--json] (details: diagnostics --help; KST)\n'
            'analyzer status|list|placement | analyzer set N (1..20) | analyzer rebalance\n'
            'analysis list | analysis status CODE | analysis restart CODE\n'
            'analysis add SYMBOL CODE CONFIG | analysis remove CODE | analysis start [--file NAME.json]\n'
            'config list analysis|trade | config detail analysis|trade CODE\n'
            'config add analysis CODE --file NAME.json\n'
            'market list|status | market info SYMBOL | market collection [SYMBOL]\n'
            'market inspect [--from ISO_MINUTE] [--to ISO_MINUTE] [--json] [--last]\n'
            'market inspect [--hourly] [--resume-from ISO_MINUTE] (timestamps default to KST)\n'
            'account list | account status ID | account stream ID | account create-virtual ID\n'
            'account generate-aaf ID (keys/password are prompted privately; local file only)\n'
            'account activate-aaf ID [--register] (UID and password are prompted privately)\n'
            'account start-two-symbol (REAL two-symbol monitor; password prompted privately)\n'
            'account stop-two-symbol (early Master OFF only; inspect residual positions)\n'
            'First activation: use --register; existing account: omit --register. Generation does not activate.')
    completions = {'diagnostics': {name: None for name in DIAGNOSTIC_OPTIONS},
                   'analyzer': {name: None for name in ('status', 'list', 'placement', 'set', 'rebalance')},
                   'analysis': {name: None for name in ('list', 'status', 'restart', 'add', 'remove', 'start')},
                   'market': {**{name: None for name in ('list', 'status', 'info', 'collection')},
                              'inspect': {name: None for name in ('--from', '--to', '--json', '--last', '--hourly', '--resume-from', '--help')}},
                   'account': {name: None for name in ('list', 'status', 'stream', 'create-virtual', 'generate-aaf', 'activate-aaf',
                                                       'start-two-symbol', 'stop-two-symbol')},
                   'config': {'list': None, 'detail': None, 'show': None, 'add': {'analysis': None}}}

    def __init__(self, console):
        self.console = console
        self.operation = None
        self.awaitingAcceptance = False
        self._launches = {}
        self._launchLock = threading.Lock()
        self._inspectionLock = threading.Lock()
        from live.core.cli.monitor import MonitorLaunch
        self.monitor = MonitorLaunch(console)

    async def readCommand(self, line, ask):
        try:
            words = shlex.split(line)
        except ValueError:
            if _privateCommand(line):
                self.console.notify('Input rejected: close all quotes and enter credentials only at private prompts. No request was sent.')
                return True
            return False
        if words in (['exit'], ['quit']) and self.monitor.active:
            self.console.notify('Two-symbol monitor is active. Use account stop-two-symbol and inspect residual positions before exit. Ctrl+D also shuts down Core and may prevent confirmed OFF.')
            return True
        if words[:2] == ['account', 'start-two-symbol']:
            if len(words) != 2:
                self.console.notify('Use account start-two-symbol without arguments. Enter the password only at its private prompt.')
            else:
                def submitMonitor(password):
                    with self._launchLock:
                        if self.console._closed.is_set() or self.console._shutdownRequested.is_set():
                            return False
                        token = object()
                        self._launches[token] = ('two-symbol', password)
                        try:
                            self.console._commands.put_nowait(('live-launch', token))
                            return True
                        except queue.Full:
                            self._launches.pop(token, None)
                            self.console.notify('Command queue is full; no monitor was started.')
                            return False
                await self.monitor.prompt(ask, submitMonitor)
            return True
        if words[:2] == ['account', 'stop-two-symbol']:
            if len(words) != 2:
                self.console.notify('Use account stop-two-symbol without arguments.')
            else:
                self._stopMonitor()
            return True
        if words[:2] == ['market', 'inspect']:
            self._startInspection(words[2:])
            return True
        if len(words) < 2 or not ((words[0] == 'analysis' and words[1] in ('add', 'remove', 'start')) or
                                   (words[0] == 'account' and words[1] in ('create-virtual', 'generate-aaf', 'activate-aaf')) or words[:3] == ['config', 'add', 'analysis']):
            return False
        if words[:2] == ['account', 'generate-aaf']:
            if len(words) != 3:
                self.console.notify('Use account generate-aaf ID. Enter keys and password only at private prompts; no file was generated.')
            else:
                await generatePrompt(self.console.pathProject, words[2], ask, self.console.notify)
            return True
        aafError = None
        if words[:2] == ['account', 'activate-aaf']:
            aafError = ('AAF input rejected. Use account activate-aaf ID [--register] with a valid account ID. '
                        'Enter UID and password only at private prompts; no request was sent.')
        try:
            if words[:3] == ['config', 'add', 'analysis']:
                if len(words) != 6 or words[4] != '--file':
                    raise ValueError('Use config add analysis CODE --file NAME.json.')
                code = identifier(words[3])
                configuration = readInput(self.console.pathProject, words[5], configuration = True)
                preview = {'code': code, 'intervalIDs': sorted(key for key in configuration if type(key) is int)}
                if 'combined' in configuration:
                    preview['combinedAnalyses'] = sorted(configuration['combined'])
                self.console.show(preview)
                requests = [('addCurrencyAnalysisConfiguration', {
                    'currencyAnalysisConfigurationCode': code, 'currencyAnalysisConfiguration': configuration})]
                label = 'Register analysis configuration ' + code
            elif words[:2] == ['account', 'activate-aaf']:
                if len(words) not in (3, 4) or (len(words) == 4 and words[3] != '--register'):
                    raise ValueError('Use account activate-aaf ID [--register].')
                localID = identifier(words[2])
                aafError = ('AAF file rejected. Check that sys/data/common/aaf (or legacy sys/data) contains a readable, valid AAF for this exact account ID '
                            'with one unambiguous latest generation; no request was sent.')
                params = {'localID': localID, **readAAF(self.console.pathProject, localID)}
                if len(words) == 4:
                    aafError = ('AAF UID rejected. Enter decimal digits for a UID between 1 and 9223372036854775807 '
                                'at the private prompt; no request was sent.')
                    uid = await ask('Account UID (hidden): ', secret = True)
                    if not isinstance(uid, str) or not 1 <= len(uid) <= 19 or not uid.isascii() or not uid.isdecimal():
                        raise ValueError('Invalid account UID.')
                    uid = int(uid)
                    if not 1 <= uid <= 2**63 - 1:
                        raise ValueError('Invalid account UID.')
                    params['uid'] = uid
                aafError = 'AAF password rejected. Enter 1..72 UTF-8 bytes at the private prompt; no request was sent.'
                password = await ask('Activation password (hidden): ', secret = True)
                if not isinstance(password, str) or not 1 <= len(password.encode('utf-8')) <= 72:
                    raise ValueError('Password must contain 1..72 UTF-8 bytes.')
                params['password'] = password
                requests = [('activateAccountAAF', params)]
                label = ('Register and activate account ' if len(words) == 4 else 'Activate account ') + localID + ' from AAF'
                label += ' (Master Trade stays OFF; margin/leverage settings may be synchronized)'
                aafError = 'AAF confirmation rejected; no request was sent.'
            elif words[:2] == ['account', 'create-virtual']:
                if len(words) != 3:
                    raise ValueError('Use account create-virtual ID.')
                localID = identifier(words[2])
                password = await ask('Virtual account password (hidden): ', secret = True)
                if not isinstance(password, str) or not 1 <= len(password.encode('utf-8')) <= 72:
                    raise ValueError('Password must contain 1..72 UTF-8 bytes.')
                requests = [('addVirtualAccount', {'localID': localID, 'password': password})]
                label = 'Create virtual account ' + localID
            elif words[1] == 'remove':
                if len(words) != 3:
                    raise ValueError('Use analysis remove CODE.')
                code = identifier(words[2])
                requests = [('removeCurrencyAnalysis', {'currencyAnalysisCode': code})]
                label = 'Remove analysis ' + code
            else:
                if words[1] == 'add':
                    if len(words) != 5:
                        raise ValueError('Use analysis add SYMBOL CODE CONFIG.')
                    rows = validate(dict(zip(('currencySymbol', 'currencyAnalysisCode', 'currencyAnalysisConfigurationCode'), words[2:])))
                elif len(words) == 4 and words[2] == '--file':
                    rows = readInput(self.console.pathProject, words[3])
                elif len(words) == 2:
                    rows = validate({'currencySymbol': await ask('Symbol: '),
                                     'currencyAnalysisCode': await ask('Analysis code: '),
                                     'currencyAnalysisConfigurationCode': await ask('Existing configuration code: ')})
                else:
                    raise ValueError('Use analysis start [--file NAME.json].')
                requests = [('addCurrencyAnalysis', row) for row in rows]
                self.console.show(rows)
                label = 'Register ' + str(len(rows)) + ' analysis entries'
            if (await ask(label + '? [y/N]: ')).strip().lower() not in ('y', 'yes'):
                self.console.notify('Canceled; no request was sent.')
                return True
            with self._launchLock:
                if self.console._closed.is_set() or self.console._shutdownRequested.is_set():
                    return True
                token = object()
                self._launches[token] = requests
                try:
                    self.console._commands.put_nowait(('live-launch', token))
                except queue.Full:
                    self._launches.pop(token, None)
                    self.console.notify('Command queue is full; no request was sent.')
        except (KeyboardInterrupt, EOFError):
            self.console.notify('Canceled; no request was sent.')
        except (ValueError, TypeError, OSError, OverflowError, RecursionError):
            self.console.notify(aafError or 'Live input rejected. Check command syntax, identifiers and allowed JSON fields; no request was sent.')
        return True

    def dispatchLaunch(self, token):
        with self._launchLock:
            requests = self._launches.pop(token, None)
        if requests is None:
            raise ValueError('Unknown or already dispatched live input')
        if isinstance(requests, tuple) and len(requests) == 2 and requests[0] == 'two-symbol':
            self.monitor.start(requests[1])
            return
        self._sendNext(requests, 0)

    def _stopMonitor(self):
        with self._launchLock:
            for token, request in list(self._launches.items()):
                if isinstance(request, tuple) and len(request) == 2 and request[0] == 'two-symbol':
                    self._launches.pop(token, None)
        self.monitor.stop()

    def _sendNext(self, requests, index):
        if self.console._closed.is_set() or self.console._shutdownRequested.is_set() or index >= len(requests):
            return
        function, params = requests[index]
        if function == 'activateAccountAAF':
            self.console.request('AAF activation', function, params, self._aafCompleted, sensitive = True)
            return
        code = params.get('currencyAnalysisCode', params.get('localID', params.get('currencyAnalysisConfigurationCode')))
        def completed(result):
            if not isinstance(result, dict) or type(result.get('result')) is not bool:
                self.console.notify(str(code) + ': outcome unknown; stopped batch with ' + str(len(requests) - index - 1) + ' entries unsent. Inspect status. No retry was sent.')
                return
            if function == 'addCurrencyAnalysisConfiguration' and result['result']:
                self.console.notify(str(code) + ': manager accepted configuration in memory; disk persistence is not confirmed. Inspect config list/detail.')
            else:
                self.console.notify(str(code) + (': manager confirmed success.' if result['result'] else ': manager rejected request. No retry was sent.'))
            self._sendNext(requests, index + 1)
        self.console.request('Live mutation', function, params, completed, sensitive = True)

    def _aafCompleted(self, result):
        diagnostics = safeActivationError(result)
        fields = {'result', 'failType', *diagnostics}
        valid = (type(result) is dict and set(result) == fields and
                 type(result['result']) is bool and
                 (result['failType'] is None if result['result'] else
                  type(result['failType']) is str and result['failType'] in _AAF_FAILURES))
        if not valid:
            self.console.notify('AAF activation: outcome unknown. Inspect account status. No retry was sent.')
        elif result['result']:
            self.console.notify('AAF activation: manager confirmed success. Master Trade is OFF.')
        elif result['failType'] == 'REGISTRATIONREQUIRED':
            self.console.notify('AAF activation: account registration is required. Use account activate-aaf ID --register. No retry was sent.')
        elif result['failType'] == 'ACTIVATIONERROR' and diagnostics:
            self.console.notify('AAF activation: ' + diagnostics['errorStage'] + ' / ' + diagnostics['errorCode'] + '. '
                                + _AAF_ERROR_HELP[diagnostics['errorCode']] + ' No retry was sent.')
        else:
            self.console.notify('AAF activation: manager rejected request (' + result['failType'] + '). No retry was sent.')

    def execute(self, command, args):
        if command == 'account' and args[:1] == ['start-two-symbol']:
            raise ValueError('Use the interactive account start-two-symbol command and its private password prompt.')
        if command == 'account' and args == ['stop-two-symbol']:
            self._stopMonitor()
            return True
        if command == 'market' and args[:1] == ['inspect']:
            self._startInspection(args[1:])
            return True
        if command == 'account' and args[:1] == ['stream']:
            if len(args) != 2:
                raise ValueError('Use account stream ID.')
            localID = identifier(args[1])
            def showStream(result):
                report = _streamDiagnostics(result)
                if report is None:
                    self.console.notify('Account stream diagnostics unavailable.')
                else:
                    self.console.show(report)
            self.console.request('Account stream diagnostics', 'getAccountStreamDiagnostics',
                                 {'localID': localID}, showStream, target = 'BINANCEAPI', sensitive = True)
            return True
        if command == 'config' and args[:1] in (['list'], ['detail']):
            if not ((len(args) == 2 and args[0] == 'list') or (len(args) == 3 and args[0] == 'detail')) or args[1] not in ('analysis', 'trade'):
                raise ValueError(self.help)
            def showConfigurations(result):
                if isinstance(result, dict) and result.get('result') is True:
                    rows = []
                    for item in result.get('items', []):
                        row = safeFields(item, ('code', 'kind', 'nIntervals', 'leverage', 'isolated', 'orderType',
                                                'orderOffset', 'direction', 'fullStopLossImmediate', 'fullStopLossClose',
                                                'postStopLossReentry', 'teff_functionType', 'strategyType'))
                        if isinstance(item, dict) and isinstance(item.get('intervalIDs'), list):
                            row['intervalIDs'] = [value for value in item['intervalIDs'] if type(value) is int]
                        rows.append(row)
                    self.console.show(rows)
                else:
                    self.console.notify('Live configurations unavailable.')
            self.console.request('Live configurations', 'getLiveConfigurations',
                                 {'kind': args[1], 'code': identifier(args[2]) if len(args) == 3 else None}, showConfigurations)
            return True
        if command == 'market' and args[:1] == ['collection']:
            if len(args) > 2:
                raise ValueError(self.help)
            def showCollection(result):
                if isinstance(result, dict) and result.get('result') is True:
                    self.console.show([safeFields(row, ('symbol', 'collectingStream', 'collectingHistorical')) for row in result.get('items', [])])
                else:
                    self.console.notify('Collection status unavailable.')
            self.console.request('Collection status', 'getLiveStatus',
                                 {'section': 'collection', 'code': identifier(args[1]) if len(args) == 2 else None}, showCollection)
            return True
        if (command == 'config' and args[:1] == ['add']) or (command == 'analysis' and args[:1] in (['add'], ['remove'], ['start'])) or (command == 'account' and args[:1] in (['create-virtual'], ['generate-aaf'], ['activate-aaf'])):
            raise ValueError('Use the interactive live console to collect input and confirm this mutation.')
        if command in ('analysis', 'market', 'account'):
            return self._liveStatus(command, args)
        if command not in ('analyzer', 'analyzers'):
            return False
        if len(args) == 1 and args[0] in ('status', 'list', 'placement'):
            view = args[0]

            def show(result):
                if not isinstance(result, dict) or not result.get('result'):
                    self.console.notify(f'Analyzer {view}: status unavailable ({result}).')
                    return
                if view == 'list':
                    self.console.show(result.get('analyzers', {'message': 'Detailed analyzer list is unavailable',
                                                              'nRunningAnalyzers': result.get('nRunningAnalyzers')}))
                elif view == 'placement':
                    self.console.show({'analyzers': result.get('analyzers', []), 'placement': result.get('placement')})
                else:
                    self.console.show(result)

            self.console.request(f'Analyzer {view}', 'getAnalyzerStatus', {}, show)
        elif (len(args) == 2 and args[0] == 'set') or args == ['rebalance']:
            params = {}
            if args[0] == 'set':
                count = int(args[1])
                if not 1 <= count <= 20:
                    raise ValueError('Analyzer count must be between 1 and 20')
                params['nAnalyzers'] = count
            if self.awaitingAcceptance or self.operation is not None:
                raise ValueError('An analyzer operation is awaiting its result; use analyzer status')
            self.awaitingAcceptance = True
            self.console.request('Analyzer ' + args[0],
                                 'setAnalyzerCount' if args[0] == 'set' else 'rebalanceAnalyzers',
                                 params, self._accepted)
        else:
            raise ValueError(self.help)
        return True

    def _startInspection(self, arguments):
        """Keep database scans off MAIN and the interactive input event loop."""
        if not self._inspectionLock.acquire(blocking=False):
            self.console.notify('Collection inspection is already running; wait for its report.')
            return

        def inspect():
            try:
                from live.core.inspection.command import runInspection
                output, _ = runInspection(self.console.pathProject, arguments)
                if not self.console._closed.is_set():
                    self.console.notify(output)
            except Exception as error:
                if not self.console._closed.is_set():
                    import json
                    if '--json' in arguments:
                        self.console.notify(json.dumps({'status': 'error', 'errorType': type(error).__name__}))
                    else:
                        detail = str(error) if isinstance(error, ValueError) else type(error).__name__
                        self.console.notify('Collection inspection failed: ' + detail)
            finally:
                self._inspectionLock.release()

        try:
            threading.Thread(target=inspect, name='live-collection-inspection', daemon=True).start()
        except Exception:
            self._inspectionLock.release()
            self.console.notify('Collection inspection could not start; no checkpoint was changed.')

    def _liveStatus(self, section, args):
        if section == 'analysis' and len(args) == 2 and args[0] == 'restart':
            def restarted(result):
                if isinstance(result, dict):
                    self.console.show(safeFields(result, ('result', 'message', 'code')))
                else:
                    self.console.notify('Analysis restart was not confirmed; inspect analysis status before retrying.')
            self.console.request('Analysis restart', 'restartCurrencyAnalysis',
                                 {'currencyAnalysisCode': args[1]}, restarted)
            return True
        valid = (len(args) == 1 and args[0] in ('list', 'status')) or (
            len(args) == 2 and args[0] in ('status', 'info') and (args[0] != 'info' or section == 'market'))
        if not valid:
            raise ValueError(self.help)
        fields = {'analysis': ('code', 'symbol', 'status', 'analyzer'),
                  'market': ('symbol', 'status'),
                  'account': ('id', 'virtual', 'status', 'tradeStatus')}[section]

        def show(result):
            if not isinstance(result, dict) or not result.get('result'):
                self.console.notify(f'{section.title()} status unavailable.')
                return
            self.console.show([safeFields(item, fields) for item in result.get('items', [])])

        self.console.request(section.title() + ' status', 'getLiveStatus',
                             {'section': section, 'code': args[1] if len(args) == 2 else None}, show)
        return True

    def _accepted(self, result):
        self.awaitingAcceptance = False
        if not isinstance(result, dict) or not result.get('result') or type(result.get('operationID')) is not int:
            self.console.notify(f'Analyzer operation was not confirmed: {result}. Use analyzer status before another mutation.')
            return
        now = self.console.clock()
        self.operation = {'id': result['operationID'], 'deadline': now + 120, 'nextPoll': now, 'pending': False}
        self.console.notify(f"Analyzer operation {result['operationID']} accepted by manager; awaiting completion.")

    def process(self, now):
        if self.console._closed.is_set() or self.console._shutdownRequested.is_set():
            return
        self.monitor.process(now)
        operation = self.operation
        if operation is None:
            return
        if now >= operation['deadline']:
            self.console.notify(f"Analyzer operation {operation['id']}: completion wait expired; outcome unknown. Use analyzer status. No mutation retry was sent.")
            self.operation = None
        elif not operation['pending'] and now >= operation['nextPoll']:
            operation['pending'] = True
            if not self.console.request('Analyzer operation status', 'getAnalyzerStatus', {},
                                        lambda result: self._status(result, operation), quiet = True):
                if self.console._closed.is_set() or self.console._shutdownRequested.is_set():
                    operation['pending'] = False
                else:
                    self.operation = None

    def _status(self, result, operation):
        if operation is not self.operation:
            return
        operation['pending'] = False
        if not isinstance(result, dict) or not result.get('result'):
            self.console.notify(f"Analyzer operation {operation['id']}: status unavailable; outcome unknown ({result}). Use analyzer status.")
            self.operation = None
            return
        final = result.get('lastResult')
        if isinstance(final, dict) and final.get('operationID') == operation['id']:
            self.console.notify(f"Analyzer operation {operation['id']} completed:")
            self.console.show(final)
            self.operation = None
        elif result.get('operationID') != operation['id'] or not result.get('busy'):
            self.console.notify(f"Analyzer operation {operation['id']}: matching completion is unavailable; use analyzer status.")
            self.operation = None
        else:
            operation['nextPoll'] = self.console.clock() + 0.5

    def cancelInputs(self):
        with self._launchLock:
            self._launches.clear()
        notice = None
        if self.operation is not None:
            notice = f"Analyzer operation {self.operation['id']}: shutdown stopped waiting; outcome may be unknown. No retry was sent."
        self.operation = None
        self.awaitingAcceptance = False
        monitorNotice = self.monitor.cancel()
        if monitorNotice:
            notice = (notice + '\n' if notice else '') + monitorNotice
        return notice
