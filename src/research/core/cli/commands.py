"""Research process inspection and explicitly confirmed research job launch."""
import queue
import re
import threading

from common.cli.console import safeFields
from research.core.cli.launch import parseStart, readInput


class ResearchCommands:
    help = ('simulator list | simulator status [NAME] | simulator enable|disable INDEX|all\n'
            'simulation list|queue | simulation status ID | simulation start [--file NAME.json]\n'
            'simulation result ID [summary|trades|reports] [OFFSET]\n'
            'model list | model info ID | training list | training status ID\n'
            'training queue | training result MODEL_ID [OFFSET] | training start [--file NAME.json]\n'
            'start: step-by-step input, or UTF-8 JSON in scripts/research/{simulation,training}/; Ctrl+C cancels')
    completions = {'simulator': {name: None for name in ('list', 'status', 'enable', 'disable')},
                   'simulation': {'list': None, 'queue': None, 'status': None, 'result': None, 'start': {'--file': None}},
                   'model': {'list': None, 'info': None}, 'training': {'list': None, 'queue': None, 'status': None, 'result': None, 'start': {'--file': None}}}

    def __init__(self, console):
        self.console = console
        self._launches = {}
        self._launchLock = threading.Lock()

    async def readCommand(self, line, ask):
        """Run exclusively in the existing input loop, never interrupting another prompt."""
        try:
            start = parseStart(line)
        except ValueError as error:
            self.console.notify('Research start input error: ' + str(error))
            return True
        if start is None:
            return False
        kind, name = start
        secret = None
        try:
            from research.core.cli import simulation_input, training_input
            module = simulation_input if kind == 'simulation' else training_input
            data = readInput(self.console.pathProject, kind, name) if name is not None else await module.prompt(ask)
            if kind == 'training':
                if isinstance(data, dict) and isinstance(data.get('controlKey'), str):
                    secret = data['controlKey']
                data = training_input.validate(data, requireControlKey = False)
                if 'controlKey' not in data:
                    data['controlKey'] = await ask('Control key (hidden): ', secret = True)
                secret = data.get('controlKey') if isinstance(data.get('controlKey'), str) else None
            params = module.validate(data)
            # No configuration dump: the confirmation and all results exclude credentials.
            if (await ask(f'Start {kind}? [y/N]: ')).strip().lower() not in ('y', 'yes'):
                self.console.notify(kind.title() + ' start canceled; no request was sent.')
                return True
            with self._launchLock:
                if self.console._closed.is_set() or self.console._shutdownRequested.is_set():
                    return True
                token = object()
                self._launches[token] = (kind, params)
                try:
                    self.console._commands.put_nowait(('research-launch', token))
                except queue.Full:
                    self._launches.pop(token, None)
                    self.console.notify('Command queue is full; research start was not sent. Enter start again when ready.')
        except (KeyboardInterrupt, EOFError):
            self.console.notify(kind.title() + ' start canceled; no request was sent.')
        except (ValueError, TypeError, OSError, OverflowError, RecursionError, RuntimeError) as error:
            # JSON decoder exceptions and filesystem messages can contain the input or key.
            if isinstance(error, (OSError, UnicodeError, RuntimeError)):
                message = 'The JSON input file could not be read from the allowed research directory.'
            elif isinstance(error, (OverflowError, RecursionError)):
                message = 'Input numbers or nested objects exceed the supported size.'
            else:
                message = str(error)
                if secret:
                    message = message.replace(secret, '[hidden]')
            self.console.notify(kind.title() + ' start input error: ' + message)
        return True

    def dispatchLaunch(self, token):
        with self._launchLock:
            prepared = self._launches.pop(token, None)
        if self.console._closed.is_set() or self.console._shutdownRequested.is_set():
            return
        if prepared is None:
            raise ValueError('Unknown or already dispatched research input')
        kind, params = prepared
        response = 'ADDREQUEST' if kind == 'simulation' else 'RUNTRAININGREQUEST'

        def confirmed(result):
            if isinstance(result, dict) and result.get('responseOn') == response and result.get('result') is True:
                message = kind.title() + ' start accepted into the manager queue; use ' + kind + ' list/status to inspect progress.'
                if kind == 'simulation':
                    code, simulator = result.get('simulationCode'), result.get('simulator')
                    if isinstance(code, str) and re.fullmatch(r'[A-Za-z0-9_-]{1,100}', code):
                        message += ' Simulation code: ' + code + '.'
                    if isinstance(simulator, str) and re.fullmatch(r'SIMULATOR[0-9]{1,6}', simulator):
                        message += ' Assigned simulator: ' + simulator + '.'
                if kind == 'simulation' and result.get('active') is False:
                    simulator = result.get('simulator')
                    suffix = simulator.removeprefix('SIMULATOR') if isinstance(simulator, str) else ''
                    enable = 'simulator enable ' + suffix if re.fullmatch(r'[0-9]{1,6}', suffix) else 'simulator enable all'
                    message += ' Queued while its simulator is disabled; use ' + enable + ' to start automatically.'
                elif kind == 'simulation' and result.get('active') is True:
                    message += ' Its simulator is enabled; execution starts automatically when available.'
                self.console.notify(message)
            elif isinstance(result, dict) and result.get('responseOn') == response and result.get('result') is False:
                if kind == 'simulation' and result.get('reason') == 'INVALID_ANALYSIS':
                    guidance = 'Check currency analysis settings: indicator parameters may be invalid or no indicator lines are active.'
                else:
                    guidance = ('Check duplicate simulation codes and simulator enable/status.' if kind == 'simulation' else
                                'Check the existing model, control key, market data and whether this model is already training.')
                self.console.notify(kind.title() + ' start rejected by manager. ' + guidance + ' No retry was sent.')
            else:
                self.console.notify(kind.title() + ' start was not confirmed; outcome may be unknown. No retry was sent.')

        self.console.request(kind.title() + ' start', 'addSimulation' if kind == 'simulation' else 'runTraining',
                             params, confirmed, target = 'SIMULATIONMANAGER' if kind == 'simulation' else 'TRADEMANAGER',
                             sensitive = True)

    def execute(self, command, args):
        if command in ('simulation', 'training') and args[:1] == ['result']:
            return self._result(command, args)
        if command in ('simulation', 'training') and args[:1] == ['start']:
            raise ValueError('Use start from the interactive research console; input was not collected and no request was sent.')
        if command in ('model', 'training'):
            return self._jobs(command, args)
        if command not in ('simulator', 'simulators', 'simulation'):
            return False
        if command != 'simulation' and len(args) == 2 and args[0] in ('enable', 'disable'):
            index = 'all' if args[1].lower() == 'all' else int(args[1])
            if type(index) is int and index < 0:
                raise ValueError('Simulator index must be nonnegative or all')
            activation = args[0] == 'enable'

            def activated(result):
                if isinstance(result, dict) and result.get('responseOn') == 'SIMULATORACTIVATION' and result.get('result') is activation:
                    self.console.notify('Simulator activation confirmed: ' + str(result.get('message', '')))
                else:
                    self.console.notify('Simulator activation was not confirmed; use simulator status. No retry was sent.')

            self.console.request('Simulator activation', 'setSimulatorActivation',
                                 {'targetSimulatorIndex': index, 'activation': activation}, activated,
                                 target = 'SIMULATIONMANAGER')
            return True
        if (not args or args[0] not in ('list', 'queue', 'status') or len(args) > 2
                or (args[0] in ('list', 'queue') and len(args) != 1)
                or (command != 'simulation' and args[0] == 'queue')):
            raise ValueError(self.help)

        def show(result):
            if not isinstance(result, dict) or not result.get('result'):
                self.console.notify('Simulation manager status unavailable; local worker state follows.')
                self.console.show([row for row in self.console.processRows() if row['name'].startswith('SIMULATOR')])
                return
            if command == 'simulation':
                simulations = result.get('simulations', {})
                rows = [{'code': code, **safeFields(item, ('status', 'simulator', 'completion'))}
                        for code, item in simulations.items() if isinstance(item, dict)
                        and (args[0] != 'queue' or item.get('status') == 'QUEUED')]
                key = 'code'
            else:
                rows = []
                for item in result.get('simulators', []):
                    row = safeFields(item, ('name', 'active'))
                    row['simulations'] = [value for value in item.get('simulations', []) if isinstance(value, str)]
                    rows.append(row)
                key = 'name'
            if len(args) == 2:
                identifier = args[1] if key == 'code' else args[1].upper()
                rows = [row for row in rows if row.get(key) == identifier]
                if not rows:
                    self.console.notify('Requested simulation or simulator was not found.')
            self.console.show(rows)

        self.console.request('Simulation manager status', 'getSimulatorStatus', {}, show, target = 'SIMULATIONMANAGER')
        return True

    def _jobs(self, command, args):
        if not ((args == ['list']) or (command == 'training' and args == ['queue']) or (len(args) == 2 and args[0] == ('info' if command == 'model' else 'status'))):
            raise ValueError(self.help)
        fields = ('type', 'nKlines', 'generationTime', 'status', 'completion', 'completion_ETC_s') if command == 'model' else (
            'processType', 'neuralNetworkCode', 'status', 'completion', 'completion_ETC_s', 'symbol', 'targetCurrencySymbol',
            'nEpochs', 'batchSize', 'learningRate', 'generationTime')

        def show(result):
            if not isinstance(result, dict) or not result.get('result'):
                self.console.notify('Research job status unavailable.')
                return
            source = result.get('neuralNetworks' if command == 'model' else 'processes', {})
            rows = [{'code': code, **safeFields(item, fields)} for code, item in source.items()
                    if (len(args) == 1 or code == args[1])
                    and (args[0] != 'queue' or isinstance(item, dict) and item.get('status') == 'QUEUED')
                    and (command != 'training' or not isinstance(item, dict) or item.get('processType') in (None, 'TRAINING'))]
            if len(args) == 2 and not rows:
                self.console.notify('Requested research item was not found.')
            self.console.show({'items': rows, 'jobError': result.get('lastError') is not None,
                               'storageError': result.get('storageError') is not None})

        self.console.request(command.title() + ' status', 'getResearchJobStatus', {}, show)
        return True

    def _result(self, command, args):
        if not 2 <= len(args) <= (4 if command == 'simulation' else 3):
            raise ValueError(self.help)
        if command == 'simulation':
            view = args[2] if len(args) >= 3 else 'summary'
            if view not in ('summary', 'trades', 'reports'):
                raise ValueError(self.help)
            offset = int(args[3]) if len(args) == 4 else 0
            params = {'simulationCode': args[1], 'dataName': view, 'offset': offset, 'limit': 20}
            target, function = 'SIMULATIONMANAGER', 'getSimulationResultPage'
        else:
            offset = int(args[2]) if len(args) == 3 else 0
            params = {'neuralNetworkCode': args[1], 'offset': offset}
            target, function = 'TRADEMANAGER', 'getResearchTrainingResult'
        if offset < 0:
            raise ValueError('Result offset must be nonnegative')

        def show(result):
            if not isinstance(result, dict) or result.get('result') is not True:
                self.console.notify('Result unavailable. Simulation results require a completed, saved .bin; training results use a model ID.')
                return
            self.console.show({key: result[key] for key in ('view', 'offset', 'total', 'nextOffset', 'items') if key in result})

        self.console.request(command.title() + ' result', function, params, show, target = target)
        return True

    def process(self, now):
        pass

    def cancelInputs(self):
        with self._launchLock:
            self._launches.clear()
