"""MAIN-owned command dispatch with a separate, cancellable terminal input loop."""
import asyncio
import json
import math
import os
import queue
import shlex
import sys
import threading
import time
from contextlib import closing


_PROGRAMS = ('live-core', 'live-gui', 'research-core', 'research-gui')
_IPC_NUMBERS = ('port', 'connectTimeout_s', 'requestTimeout_s', 'reconnectInterval_s',
                'prdResyncInterval_s', 'maxMessageBytes')
_COMMANDS = {'TRADEMANAGER': {'getAnalyzerStatus', 'setAnalyzerCount', 'rebalanceAnalyzers',
                             'getLiveStatus', 'restartCurrencyAnalysis', 'getResearchJobStatus'},
             'SIMULATIONMANAGER': {'getSimulatorStatus', 'setSimulatorActivation'},
             'DATAMANAGER': {'readMarketDBStatus'}}
_MUTATIONS = {'setAnalyzerCount', 'rebalanceAnalyzers', 'restartCurrencyAnalysis',
              'setSimulatorActivation', 'addSimulation', 'runTraining',
              'addCurrencyAnalysis', 'removeCurrencyAnalysis', 'addVirtualAccount',
              'addCurrencyAnalysisConfiguration', 'activateAccountAAF'}
_PROGRAM_COMMANDS = {('live-core', 'TRADEMANAGER'): {'getLiveConfigurations',
                                                      'addCurrencyAnalysis',
                                                      'removeCurrencyAnalysis',
                                                      'addVirtualAccount',
                                                      'addCurrencyAnalysisConfiguration',
                                                      'activateAccountAAF'},
                     ('live-core', 'BINANCEAPI'): {'getAccountStreamDiagnostics'},
                     ('research-core', 'SIMULATIONMANAGER'): {'getSimulationResultPage'},
                     ('research-core', 'TRADEMANAGER'): {'getResearchTrainingResult'}}
_LOCAL_IPC_FIELDS = ('processName', 'running', 'remoteReady', 'sentMessages', 'receivedMessages',
                     'pendingRequests', 'pendingMTRequests', 'estimatedQueueSize')


def _privateCommand(line):
    try:
        words = shlex.split(line)
    except ValueError:
        # Recover partial tokens without retaining credential-bearing AAF input.
        # Keep malformed, unrelated commands under the ordinary history policy.
        lexer = shlex.shlex(line, posix = True)
        lexer.whitespace_split = True
        lexer.commenters = ''
        words = []
        try:
            words.extend(lexer)
        except ValueError:
            words.append(lexer.token)
        words = [part for word in words for part in word.split()]
    return (len(words) >= 2 and words[0].lower() == 'account' and
            words[1].lower() in ('activate-aaf', 'generate-aaf'))


def safeFields(item, fields):
    if not isinstance(item, dict):
        return {}
    return {field: item[field] for field in fields
            if field in item and (item[field] is None or type(item[field]) in (str, bool, int, float))}


def safeConfig(config):
    # Only known leaves are allowed. Unknown nested settings may contain credentials.
    result = {}
    diagnostics = config.get('diagnostics')
    if isinstance(diagnostics, dict):
        from common.diagnostics.settings import defaultSettings
        result['diagnostics'] = {key: value for key, value in safeFields(diagnostics, defaultSettings()).items()
                                 if type(value) is bool or (type(value) in (int, float) and math.isfinite(value))}
    for name in ('nAnalyzers', 'nSimulators', 'SACMaxAttempts', 'SACInterval_s'):
        value = config.get(name)
        if type(value) in (int, float) and math.isfinite(value):
            result[name] = value
    ipc = config.get('IPC', {})
    if isinstance(ipc, dict):
        selected = {name: ipc[name] for name in _IPC_NUMBERS
                    if type(ipc.get(name)) in (int, float) and math.isfinite(ipc[name])}
        if ipc.get('host') in ('localhost', '127.0.0.1'):
            selected['host'] = ipc['host']
        if ipc.get('programID') in _PROGRAMS:
            selected['programID'] = ipc['programID']
        ports = ipc.get('ports', {})
        if isinstance(ports, dict):
            selected['ports'] = {name: ports[name] for name in _PROGRAMS
                                 if type(ports.get(name)) is int}
        result['IPC'] = selected
    cli = config.get('CLI', {})
    if isinstance(cli, dict):
        result['CLI'] = {name: cli[name] for name in ('historySize', 'autoComplete', 'showCriticalErrors')
                         if type(cli.get(name)) is (int if name == 'historySize' else bool)}
    for section, fields in (('Logging', ('level', 'maxFileSize_MB', 'retentionDays', 'traceRetentionDays',
                                        'abnormalRetentionDays', 'maxTotalLogs_GB', 'queueSize', 'flushInterval_s')),
                            ('LogViewer', ('initialLines', 'refreshInterval_ms'))):
        settings = config.get(section, {})
        if isinstance(settings, dict):
            result[section] = {name: value for name, value in safeFields(settings, fields).items()
                               if (name == 'level' and value in ('TRACE', 'DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'))
                               or (name != 'level' and type(value) in (int, float) and math.isfinite(value))}
    return result


class CoreConsole:
    def __init__(self, pathProject, programID, programConfig, ipcA, processes, terminate,
                 output = None, input = None, logViewer = None, clock = time.monotonic):
        if programID not in ('live-core', 'research-core'):
            raise ValueError('CoreConsole requires live-core or research-core')
        self.programID = programID
        self.pathProject = pathProject
        self.config = programConfig
        self.ipcA = ipcA
        self.processes = processes
        self.terminate = terminate
        self.output = sys.__stdout__ if output is None else output
        self.input = sys.__stdin__ if input is None else input
        self.clock = clock
        self._commands = queue.Queue(maxsize = 128)
        self._submissionLock = threading.Lock()
        self._diagnosticsLock = threading.Lock()
        self._closed = threading.Event()
        self._shutdownRequested = threading.Event()
        self._viewerClosed = False
        self._thread = None
        self._loop = None
        self._inputTask = None
        self._messages = None
        self._pending = {}
        self._serial = 0
        self._cpuProcesses = {}
        self._nextHealthCheck = 0
        self._reportedExits = set()
        self._exitRequested = False
        self._ipcWatching = False
        self._ipcWatchPeer = None
        self._ipcNextProbe = 0
        self._ipcAwaiting = set()
        self._ipcPings = set()
        self._ipcHealth = {}
        settings = programConfig.get('CLI', {})
        self.settings = settings if isinstance(settings, dict) else {}
        ipcSettings = programConfig.get('IPC', {})
        timeout = ipcSettings.get('requestTimeout_s', 10) if isinstance(ipcSettings, dict) else 10
        self.replyTimeout = min(30.0, max(1.0, float(timeout))) if type(timeout) in (int, float) and math.isfinite(timeout) else 10.0
        if logViewer is None:
            from common.logs.viewer_manager import LogViewerManager
            logViewer = LogViewerManager(pathProject, programID, programConfig.get('LogViewer', {}))
        self.viewer = logViewer
        if programID == 'live-core':
            from live.core.cli.commands import LiveCommands
            self.role = LiveCommands(self)
        else:
            from research.core.cli.commands import ResearchCommands
            self.role = ResearchCommands(self)

    def _write(self, text):
        if self.output is not None:
            self.output.write(str(text) + '\n')
            self.output.flush()

    def notify(self, text):
        loop, messages = self._loop, self._messages
        if loop is not None and messages is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(messages.put_nowait, str(text))
                return
            except RuntimeError:
                pass
        self._write(text)

    def start(self):
        if self._closed.is_set() or self._thread is not None:
            return
        if not (self.input and self.output and self.input.isatty() and self.output.isatty()):
            self.notify('Interactive CLI disabled: terminal input/output is unavailable.')
            return
        self.notify(f'{self.programID} console. Type help; Ctrl+C cancels input, Ctrl+D / exit shuts down.')
        self.show(self.processRows())
        self._thread = threading.Thread(target = self._inputMain, name = f'{self.programID}-console', daemon = True)
        self._thread.start()

    def _inputMain(self):
        try:
            asyncio.run(self._readCommands())
        except Exception as error:
            try:
                self._commands.put_nowait(('notice', f'Interactive CLI stopped: {error}'))
            except queue.Full:
                self._write(f'Interactive CLI stopped: {error}')
        finally:
            self._loop = None
            self._messages = None
            self._inputTask = None

    async def _readCommands(self):
        from prompt_toolkit import PromptSession
        from prompt_toolkit.application import run_in_terminal
        from prompt_toolkit.application.current import set_app
        from prompt_toolkit.completion import NestedCompleter
        from prompt_toolkit.history import History
        from prompt_toolkit.history import DummyHistory
        from prompt_toolkit.input import create_input
        from prompt_toolkit.output import create_output
        from collections import deque

        limit = self.settings.get('historySize', 200)
        limit = max(0, min(10000, limit)) if type(limit) is int else 200

        class CommandHistory(History):
            def __init__(self):
                super().__init__()
                self.items = deque(maxlen = limit)

            def load_history_strings(self):
                return reversed(self.items)

            def store_string(self, value):
                if not _privateCommand(value):
                    self.items.append(value)

            def append_string(self, value):
                if limit and not _privateCommand(value):
                    super().append_string(value)
                    del self._loaded_strings[limit:]

        commands = {'help': None, 'status': None, 'process': {'list': None, 'status': None},
                    'database': {'status': None}, 'exchange': {'status': None},
                    'ipc': {'status': None, 'ping': None, 'watch': {'off': None}, 'process': None},
                    'config': {'show': None}, 'clear': None, 'exit': None,
                    'logs': {name: None for name in ('open', 'close', 'status', 'filter', 'clear',
                                                     'pause', 'resume', 'reset', 'process', 'level', 'search', 'tail')}}
        commands.update(self.role.completions)
        completer = NestedCompleter.from_nested_dict(commands) if self.settings.get('autoComplete', True) else None
        # Explicit streams keep the logger's captured stdout/stderr intact.
        with closing(create_input(stdin = self.input)) as terminalInput:
            history = CommandHistory()
            terminalOutput = create_output(stdout = self.output)
            session = PromptSession(input = terminalInput, output = terminalOutput,
                                    history = history, completer = completer,
                                    complete_while_typing = False)
            wizard = None
            activeSession = session
            self._loop = asyncio.get_running_loop()
            self._inputTask = asyncio.current_task()
            self._messages = asyncio.Queue()
            messages = self._messages

            async def displayMessages():
                while True:
                    message = await messages.get()
                    if message is None:
                        return
                    with set_app(activeSession.app):
                        await run_in_terminal(lambda: self._write(message))

            display = asyncio.create_task(displayMessages())

            async def ask(label, secret = False):
                # Every wizard answer, especially the control key, bypasses command history.
                nonlocal wizard, activeSession
                if wizard is None:
                    wizard = PromptSession(input = terminalInput, output = terminalOutput,
                                           history = DummyHistory(), completer = None)
                activeSession = wizard
                try:
                    return await wizard.prompt_async(label, handle_sigint = False, is_password = secret)
                finally:
                    wizard.default_buffer.reset()
                    activeSession = session

            try:
                while not self._closed.is_set():
                    try:
                        line = await session.prompt_async(f'{self.programID}> ', handle_sigint = False,
                                                          completer = completer,
                                                          is_password = False)
                        if await self.role.readCommand(line, ask):
                            continue
                    except KeyboardInterrupt:
                        continue
                    except EOFError:
                        self.submit('exit')
                        break
                    self.submit(line)
                    if self._shutdownRequested.is_set():
                        break
            except asyncio.CancelledError:
                pass
            finally:
                self._messages = None
                messages.put_nowait(None)
                await display

    def submit(self, line):
        try:
            words = shlex.split(line)
        except ValueError:
            words = []
        with self._submissionLock:
            if self._closed.is_set() or self._shutdownRequested.is_set():
                return False
            if len(words) == 1 and words[0].lower() in ('exit', 'quit'):
                # Shutdown must remain available even when ordinary commands fill the queue.
                self._shutdownRequested.set()
                return True
            try:
                self._commands.put_nowait(('command', line))
                return True
            except queue.Full:
                self.notify('Command queue is full; wait for pending commands.')
                return False

    def process(self):
        if self._closed.is_set() or self._exitRequested:
            return
        if self._shutdownRequested.is_set():
            self._shutdown()
            return
        # Bound work per MAIN tick so commands cannot starve existing IPC work.
        for _ in range(16):
            if self._shutdownRequested.is_set():
                self._shutdown()
                return
            try:
                kind, value = self._commands.get_nowait()
            except queue.Empty:
                break
            if kind == 'notice':
                self.notify(value)
            elif kind == 'live-launch' and self.programID == 'live-core':
                try:
                    self.role.dispatchLaunch(value)
                except (ValueError, TypeError):
                    self.notify('Live start rejected: validated input is no longer available.')
            elif kind == 'research-launch' and self.programID == 'research-core':
                try:
                    self.role.dispatchLaunch(value)
                except (ValueError, TypeError):
                    self.notify('Research start rejected: validated input is no longer available.')
            else:
                try:
                    self._execute(value)
                except (ValueError, TypeError) as error:
                    self.notify(f'Command error: {error}')
                except Exception as error:
                    self.notify(f'Command failed: {error}')
            if self._exitRequested:
                return
        if self._shutdownRequested.is_set():
            self._shutdown()
            return
        now = self.clock()
        if self.settings.get('showCriticalErrors', True) and now >= self._nextHealthCheck:
            self._nextHealthCheck = now + 1
            for name, process in tuple(self.processes.items()):
                if name not in self._reportedExits and not process.is_alive():
                    self._reportedExits.add(name)
                    self.notify(f'Critical: child process {name} exited unexpectedly. Inspect log open for details.')
        for token, request in list(self._pending.items()):
            if now >= request['deadline']:
                self._pending.pop(token)
                self.ipcA.cancelFAR(request['rid'])
                self.notify(f"{request['label']}: reply timed out; outcome may be unknown. No retry was sent.")
                request['callback'](None)
        self.role.process(now)
        self._processIPC(now)

    def request(self, label, functionID, params, callback, target = 'TRADEMANAGER', quiet = False,
                sensitive = False):
        researchStart = self.programID == 'research-core' and (target, functionID) in (
            ('SIMULATIONMANAGER', 'addSimulation'), ('TRADEMANAGER', 'runTraining'))
        programCommand = functionID in _PROGRAM_COMMANDS.get((self.programID, target), set())
        localIPC = (functionID == 'getLocalIPCStatus' and type(params) is dict and not params
                    and self._localIPCTarget(target))
        if not researchStart and not localIPC and not programCommand and functionID not in _COMMANDS.get(target, set()):
            raise ValueError('This IPC operation is not available from the console')
        if self._closed.is_set() or self._shutdownRequested.is_set():
            return False
        if len(self._pending) >= 32:
            self.notify('Too many pending requests; wait for replies.')
            callback(None)
            return False
        self._serial += 1
        token = self._serial

        def onReply(responder, requestID, result):
            request = self._pending.pop(token, None)
            if request is not None and not self._closed.is_set():
                if responder != target:
                    self.notify(f'{label}: unexpected responder' + ('' if sensitive else f' {responder}'))
                    callback(None)
                else:
                    callback(result)

        try:
            with self._submissionLock:
                if self._closed.is_set() or self._shutdownRequested.is_set():
                    return False
                rid = self.ipcA.sendFAR(targetProcess = target, functionID = functionID,
                                        functionParams = params, farrHandler = onReply)
                if rid is not None:
                    self._pending[token] = {'rid': rid, 'deadline': self.clock() + self.replyTimeout,
                                            'label': label, 'callback': callback,
                                            'mutation': functionID in _MUTATIONS}
        except Exception as error:
            detail = error.__class__.__name__ if sensitive else str(error)
            self.notify(f'{label}: request failed ({detail}); outcome may be unknown. No retry was sent.')
            callback(None)
            return False
        if rid is None:
            self.notify(f'{label}: request could not be sent. No retry was sent.')
            callback(None)
            return False
        if not quiet:
            self.notify(f'{label}: request accepted locally (request {token}); awaiting manager reply.')
        return True

    def show(self, value):
        if isinstance(value, list) and value and all(isinstance(row, dict) for row in value):
            columns = list(dict.fromkeys(key for row in value for key in row))
            if all(item is None or type(item) in (str, int, float, bool) for row in value for item in row.values()):
                lines = [[str(row.get(key)) if row.get(key) is not None else '-' for key in columns] for row in value]
                widths = [max(len(column), *(len(line[i]) for line in lines)) for i, column in enumerate(columns)]
                self.notify('\n'.join('  '.join(cell.ljust(width) for cell, width in zip(line, widths))
                                      for line in [columns, *lines]))
                return
        self.notify(json.dumps(value, ensure_ascii = False, indent = 2, default = str))

    def _execute(self, line):
        words = shlex.split(line)
        if not words:
            return
        command, args = words[0].lower(), words[1:]
        if command in ('exit', 'quit') and not args:
            self._shutdownRequested.set()
        elif command == 'help' and not args:
            self.notify('help | status | process list | process status [NAME] | config show | clear | exit\n'
                        'ipc status | ipc ping [PEER] | ipc watch [PEER] | ipc watch off | ipc process NAME\n'
                        'database status | exchange status (local worker only)\n'
                        'log open|close|status|clear|pause|resume|reset\n'
                        'log filter [--process NAME|ALL] [--level TRACE|DEBUG|INFO|WARNING|ERROR|CRITICAL] [--search "TEXT"] [--lines N]\n'
                        + self.role.help)
        elif command == 'status' and not args:
            self.notify(f'{self.programID}; pending IPC replies: {len(self._pending)}. CPU sample appears after the first status request.')
            self.show(self.processRows())
            if getattr(self, 'diagnosticsRuntime', None) is not None:
                self.show({'diagnostics': self.diagnosticsRuntime.status})
        elif command == 'diagnostics':
            self._diagnostics(args)
        elif command in ('process', 'processes') and args and args[0] in ('list', 'status') and len(args) <= 2:
            rows = self.processRows()
            if len(args) == 2:
                rows = [row for row in rows if row['name'] == args[1].upper()]
                if not rows:
                    raise ValueError('Unknown process name; use process list')
            self.show(rows)
        elif command == 'ipc' and args == ['status']:
            self.show({'program': self.programID, 'process': getattr(self.ipcA, 'processName', 'MAIN'),
                       'pendingReplies': len(self._pending), 'configured': safeConfig(self.config).get('IPC', {}),
                       'watchEnabled': self._ipcWatching, 'status': self.ipcA.getIPCStatus(),
                       'peerHealth': 'On-demand snapshots; no permanent connection is maintained.'})
        elif command == 'ipc' and args and args[0] in ('ping', 'watch') and len(args) <= 2:
            peer = args[1] if len(args) == 2 else None
            if args[0] == 'watch' and peer == 'off':
                self._ipcWatching = False
                self.notify('IPC watch disabled; no further heartbeat probes will be sent.')
            elif args[0] == 'ping':
                self._scheduleIPCProbe(peer, ping = True)
            else:
                self._ipcPeerNames(peer)
                self._ipcWatching = True
                self._ipcWatchPeer = peer
                self._ipcNextProbe = self.clock()
                self._ipcHealth.clear()
                self.notify('IPC watch enabled: authenticated readiness heartbeat every 5 seconds.')
        elif command == 'ipc' and len(args) == 2 and args[0] == 'process':
            target = args[1].upper()
            if not self._localIPCTarget(target):
                raise ValueError('Choose MAIN or a currently active local process; remote addresses are not allowed')
            def showLocal(result):
                if isinstance(result, dict):
                    self.show(safeFields(result, _LOCAL_IPC_FIELDS))
                else:
                    self.notify(f'IPC process {target}: status unavailable.')
            self.request(f'IPC process {target}', 'getLocalIPCStatus', {}, showLocal, target = target)
        elif command == 'config' and args == ['show']:
            self.show(safeConfig(self.config))
        elif command in ('database', 'db') and args == ['status']:
            def showDatabase(result):
                if not isinstance(result, dict):
                    self.notify('Database status is unavailable.')
                    return
                self.show({'result': result.get('result'), 'dbStatus': safeFields(result.get('dbStatus'),
                           ('location', 'driveSize_total', 'driveSize_used', 'driveSize_free', 'size_total',
                            'size_beforeCompression', 'size_afterCompression'))})
            self.request('Database status', 'readMarketDBStatus', {}, showDatabase, target = 'DATAMANAGER')
        elif command == 'exchange' and args == ['status']:
            self.show({'scope': 'Local worker state only; exchange connectivity is not queried.',
                       'processes': [row for row in self.processRows() if row['name'] in ('BINANCEAPI', 'DATAMANAGER')]})
        elif command == 'clear' and not args:
            self.notify('\x1b[2J\x1b[H' if self.output is not None and self.output.isatty() else '')
        elif command in ('logs', 'log'):
            self._logs(args)
        elif not self.role.execute(command, args):
            raise ValueError('Unknown command or arguments; type help')

    def _localIPCTarget(self, target):
        if not isinstance(target, str) or '/' in target:
            return False
        if target == 'MAIN':
            return True
        if target in self.processes:
            return self.processes[target].is_alive()
        if self.programID == 'live-core' and target.startswith('ANALYZER') and target[8:].isdigit():
            queues = self.ipcA.getIPCStatus().get('localQueues', {})
            return queues.get(target, {}).get('active') is True
        return False

    def _diagnostics(self, args):
        if not self._diagnosticsLock.acquire(False):
            self.notify('Diagnostics inspection is already running; wait for its report.')
            return
        def inspect():
            try:
                from common.diagnostics.cli import runDiagnostics
                output, _ = runDiagnostics(self.pathProject, self.programID.removesuffix('-core'), args)
                if not self._closed.is_set():
                    self.notify(output)
            except Exception as error:
                if not self._closed.is_set():
                    self.notify('Diagnostics unavailable: ' + type(error).__name__)
            finally:
                self._diagnosticsLock.release()
        try:
            threading.Thread(target = inspect, name = 'diagnostics-inspection', daemon = True).start()
        except Exception:
            self._diagnosticsLock.release()
            self.notify('Diagnostics unavailable: inspection could not start.')

    def _ipcPeerNames(self, peer):
        status = self.ipcA.getIPCStatus()
        transport = status.get('transport') or {}
        peers = transport.get('peers', {})
        if peer is not None and peer not in peers:
            raise ValueError('IPC peer is not configured or the local endpoint is not started')
        return [peer] if peer is not None else list(peers)

    def _scheduleIPCProbe(self, peer, ping = False):
        names = self._ipcPeerNames(peer)
        with self._submissionLock:
            if self._closed.is_set() or self._shutdownRequested.is_set():
                return
            scheduled = self.ipcA.probePeers(peer)
        transport = self.ipcA.getIPCStatus().get('transport') or {}
        stats = transport.get('peers', {})
        waiting = {name for name in names if scheduled or stats.get(name, {}).get('probePending')}
        self._ipcAwaiting.update(waiting)
        if ping:
            self._ipcPings.update(waiting)
            self.notify(f'IPC ping: {scheduled} probe(s) scheduled; {len(waiting)} peer result(s) pending.'
                        if waiting else 'IPC ping: no probe scheduled; endpoint may be stopped or unconfigured.')

    def _processIPC(self, now):
        if self._closed.is_set() or self._shutdownRequested.is_set():
            return
        if self._ipcAwaiting:
            transport = self.ipcA.getIPCStatus().get('transport') or {}
            peers = transport.get('peers', {})
            for peer in tuple(self._ipcAwaiting):
                stats = peers.get(peer, {})
                if stats.get('probePending'):
                    continue
                self._ipcAwaiting.discard(peer)
                outcome = stats.get('lastProbeOutcome')
                ready = outcome == 'ready'
                if peer in self._ipcPings:
                    self._ipcPings.discard(peer)
                    self.show({'peer': peer, 'probe': outcome or 'unavailable',
                               'rtt_s': stats.get('lastProbeRTT_s')})
                if self._ipcWatching and self._ipcWatchPeer in (None, peer):
                    previous = self._ipcHealth.get(peer)
                    if previous is None or previous != ready:
                        state = ('restored' if ready else 'lost') if previous is not None else ('ready' if ready else 'unavailable')
                        self.notify(f'IPC watch: {peer} {state}.')
                    self._ipcHealth[peer] = ready
        if self._ipcWatching and now >= self._ipcNextProbe:
            self._ipcNextProbe = now + 5.0
            self._scheduleIPCProbe(self._ipcWatchPeer)

    def _logs(self, args):
        if not args:
            raise ValueError('Use logs open|close|status|filter|clear|pause|resume|reset')
        action, values = args[0].lower(), args[1:]
        options = {}
        if action in ('process', 'level', 'search', 'tail'):
            if len(values) != 1:
                raise ValueError(f'Use logs {action} VALUE; quote search text containing spaces')
            options['lines' if action == 'tail' else action] = values[0]
            action = 'filter'
        elif action == 'filter' or (action == 'open' and values):
            if len(values) % 2:
                raise ValueError('Log filters require name/value pairs; quote search text')
            for key, value in zip(values[::2], values[1::2]):
                key = key.removeprefix('--')
                if key not in ('process', 'level', 'search', 'lines'):
                    raise ValueError(f'Unknown log filter: {key}')
                options[key] = value
        elif action not in ('open', 'close', 'status', 'clear', 'pause', 'resume', 'reset') or values:
            raise ValueError('Unknown log action or arguments; type help')
        if 'lines' in options:
            options['lines'] = int(options['lines'])
        self.notify(self.viewer.command(action, **options))

    def processRows(self):
        import psutil
        rows = []
        named = [('MAIN', None), *sorted(self.processes.items())]
        for name, child in named:
            pid = os.getpid() if child is None else child.pid
            alive = True if child is None else child.is_alive()
            row = {'name': name, 'pid': pid, 'alive': alive, 'cpuPercent': None, 'memoryMiB': None}
            if alive and pid:
                try:
                    process = self._cpuProcesses.get(pid)
                    if process is None:
                        process = self._cpuProcesses[pid] = psutil.Process(pid)
                        process.cpu_percent(None)
                    else:
                        row['cpuPercent'] = process.cpu_percent(None)
                    row['memoryMiB'] = round(process.memory_info().rss / (1024 * 1024), 2)
                except (psutil.Error, OSError) as error:
                    row['metrics'] = f'Unavailable: {error.__class__.__name__}'
            rows.append(row)
        return rows

    def _shutdown(self):
        self._exitRequested = True
        self.notify('Graceful shutdown requested.')
        self.stopInput()
        try:
            self.terminate()
        except Exception as error:
            self.notify(f'Shutdown request failed ({type(error).__name__}); core cleanup must continue. No retry was sent.')
            # MAIN owns cleanup. Swallowing this error would leave a frozen console
            # attached to a still-running core with no way to request exit again.
            raise

    def stopInput(self):
        with self._submissionLock:
            if self._closed.is_set():
                return
            self._closed.set()
            self._shutdownRequested.set()
            self._ipcWatching = False
            self._ipcAwaiting.clear()
            self._ipcPings.clear()
        notices = []
        for request in self._pending.values():
            self.ipcA.cancelFAR(request['rid'])
            if request['mutation']:
                notices.append(f"{request['label']}: shutdown stopped waiting; outcome may be unknown. No retry was sent.")
        self._pending.clear()
        operationNotice = self.role.cancelInputs()
        if operationNotice:
            notices.append(operationNotice)
        with self._submissionLock:
            while True:
                try:
                    self._commands.get_nowait()
                except queue.Empty:
                    break
        loop, task = self._loop, self._inputTask
        if loop is not None and task is not None:
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:
                pass
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(3)
            if self._thread.is_alive():
                self._write('Console input thread did not stop within 3 seconds.')
        for notice in notices:
            self._write(notice)

    def close(self):
        self.stopInput()
        if self._viewerClosed:
            return
        self._viewerClosed = True
        try:
            result = self.viewer.close(final = True)
            if isinstance(result, str) and result != 'Log viewer is closed.':
                self._write(result)
        except Exception as error:
            self._write(f'Log viewer cleanup failed: {error}')
