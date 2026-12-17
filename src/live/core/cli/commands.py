"""Live CLI commands for explicitly allowed IPC operations and launch workflows."""
import queue
import shlex
import threading
from common.cli.console import _privateCommand, safeFields
from live.core.cli.aaf import readAAF
from live.core.cli.generate_aaf import generatePrompt
from live.core.cli.launch import identifier, readInput, validate


_AAF_FAILURES = {'REGISTRATIONREQUIRED', 'INVALIDPARAMETERS', 'UIDNOTALLOWED', 'VIRTUALACCOUNT',
                 'ALREADYACTIVE', 'ONGOINGREQUEST', 'INVALIDSTATE', 'INVALIDPASSWORD',
                 'DECRYPTIONFAILED', 'DUPLICATEUID', 'REGISTRATIONFAILED', 'ACTIVATIONFAILED',
                 'INVALIDRESPONSE', 'REQUESTFAILED', 'CLEANUPFAILED', 'TIMEOUT',
                 'SERVERUNAVAILABLE', 'ORDERSTATUSPENDING', 'MAXACTIVATIONREACHED', 'UIDMISMATCH',
                 'FUTURESDISABLED', 'UNEXPECTEDERROR'}


class LiveCommands:
    help = ('analyzer status|list|placement | analyzer set N (1..20) | analyzer rebalance\n'
            'analysis list | analysis status CODE | analysis restart CODE\n'
            'analysis add SYMBOL CODE CONFIG | analysis remove CODE | analysis start [--file NAME.json]\n'
            'config list analysis|trade | config detail analysis|trade CODE\n'
            'config add analysis CODE --file NAME.json\n'
            'market list|status | market info SYMBOL | market collection [SYMBOL]\n'
            'account list | account status ID | account create-virtual ID\n'
            'account generate-aaf ID (keys/password are prompted privately; local file only)\n'
            'account activate-aaf ID [--register] (UID and password are prompted privately)\n'
            'First activation: use --register; existing account: omit --register. Generation does not activate.')
    completions = {'analyzer': {name: None for name in ('status', 'list', 'placement', 'set', 'rebalance')},
                   'analysis': {name: None for name in ('list', 'status', 'restart', 'add', 'remove', 'start')},
                   'market': {name: None for name in ('list', 'status', 'info', 'collection')},
                   'account': {name: None for name in ('list', 'status', 'create-virtual', 'generate-aaf', 'activate-aaf')},
                   'config': {'list': None, 'detail': None, 'show': None, 'add': {'analysis': None}}}

    def __init__(self, console):
        self.console = console
        self.operation = None
        self.awaitingAcceptance = False
        self._launches = {}
        self._launchLock = threading.Lock()

    async def readCommand(self, line, ask):
        try:
            words = shlex.split(line)
        except ValueError:
            if _privateCommand(line):
                self.console.notify('Input rejected: close all quotes and enter credentials only at private prompts. No request was sent.')
                return True
            return False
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
        self._sendNext(requests, 0)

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
        valid = (type(result) is dict and set(result) == {'result', 'failType'} and
                 type(result['result']) is bool and
                 (result['failType'] is None if result['result'] else
                  type(result['failType']) is str and result['failType'] in _AAF_FAILURES))
        if not valid:
            self.console.notify('AAF activation: outcome unknown. Inspect account status. No retry was sent.')
        elif result['result']:
            self.console.notify('AAF activation: manager confirmed success. Master Trade is OFF.')
        elif result['failType'] == 'REGISTRATIONREQUIRED':
            self.console.notify('AAF activation: account registration is required. Use account activate-aaf ID --register. No retry was sent.')
        else:
            self.console.notify('AAF activation: manager rejected request (' + result['failType'] + '). No retry was sent.')

    def execute(self, command, args):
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
        return notice
