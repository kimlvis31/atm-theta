"""Research process inspection and explicitly confirmed research job launch."""
from collections import deque
import queue
import re
import shlex
import threading

from common.cli.console import safeFields
from common.diagnostics.cli import OPTIONS as DIAGNOSTIC_OPTIONS
from research.core.cli.launch import parseStart, readInput


def precision_selection(data,*,kind='simulation',requested=None,groups=None):
    """Only public numeric precision choices belong in the CLI confirmation."""
    fields=('precision','enginePrecision','analysisPrecision','strategyParameterPrecision','inferencePrecision')
    original={name:(requested or data).get(name) for name in fields}
    if kind=='simulation' and data.get('device','CPU')=='CPU':
        return dict(requested=original,selected=dict(engine='existing CPU',analysis='existing CPU',
            inferencePrecision=data.get('inferencePrecision',32)),adjustments=[])
    if groups is None:
        from research.core.simulation.gpu.precision import resolve_precision_groups
        groups=resolve_precision_groups(kind,(requested or data).get('precision'),
            engine_precision=(requested or data).get('enginePrecision'),
            analysis_precision=(requested or data).get('analysisPrecision'),
            strategy_parameter_precision=(requested or data).get('strategyParameterPrecision'),
            inference_precision=(requested or data).get('inferencePrecision'))
    return dict(requested=original,selected=groups.metadata(),adjustments=list(groups.adjustments))


class ResearchCommands:
    help = ('diagnostics [--period 1h|--from ISO_MINUTE --to ISO_MINUTE] [--level LEVEL] [--unresolved|--recovery] [--incidents|--frequencies] [--timeseries|--graph] [--json] (details: diagnostics --help; KST)\n'
            'simulator list | simulator status [NAME] | simulator enable|disable INDEX|all\n'
            'simulation list|queue | simulation status ID | simulation start [--file NAME.json]\n'
            'simulation batch start [--file NAME.json] | simulation batch status\n'
            'simulation result ID [summary|trades|reports|analysis] [OFFSET] | simulation compare ID ID [ID ...]\n'
            'model list | model info ID | training list | training status ID\n'
            'training queue | training result MODEL_ID [OFFSET] | training start [--file NAME.json]\n'
            'optimization start --file NAME.json | optimization list|queue | optimization status|result|pause|resume|cancel [CODE]\n'
            'simulation gpu start --file NAME.json | simulation gpu status|result|stop\n'
            'GPU jobs: offline CUDA only; JSON inside scripts/research/optimization/; paths stay inside this project\n'
            'optimization indicator fields: interval.analysisCode.parameter (data.market.analysisSettings)\n'
            'Precision JSON: enginePrecision, analysisPrecision, strategyParameterPrecision, inferencePrecision; analysis/strategy parameters are capped by engine\n'
            'GPU simulation: engine/analysis FP32/FP64; strategy parameters FP16/FP32/FP64. Optimization: engine/analysis FP32; strategy parameters FP16/FP32\n'
            'Strategy arithmetic follows enginePrecision; balance-trend statistics remain FP64\n'
            'Neural inference: default FP32; CPU FP16/FP32; supported GPU FP8/FP16/FP32, unsupported kernels fail explicitly\n'
            'JSON precision accepts FP32/FP64 only; analysisPrecision FP16 is raised to FP32; strategyParameterPrecision accepts FP16 independently\n'
            'training start: enter safetensors:SOURCE for a new output, CPU/CUDA training device and optional analysisConfig JSON\n'
            'start: step-by-step input, or UTF-8 JSON in scripts/research/{simulation,training}/; Ctrl+C cancels')
    completions = {'diagnostics': {name: None for name in DIAGNOSTIC_OPTIONS},
                   'simulator': {name: None for name in ('list', 'status', 'enable', 'disable')},
                   'simulation': {'list': None, 'queue': None, 'status': None, 'result': None, 'compare': None,
                                  'batch': {'start': {'--file': None}, 'status': None}, 'start': {'--file': None}},
                   'optimization': {'start': {'--file': None}, 'list': None, 'queue': None, 'status': None,
                                    'result': None, 'pause': None, 'resume': None, 'cancel': None, 'stop': None},
                   'model': {'list': None, 'info': None}, 'training': {'list': None, 'queue': None, 'status': None, 'result': None, 'start': {'--file': None}}}
    completions['simulation']['gpu'] = {'start': {'--file': None}, 'status': None, 'result': None, 'stop': None}

    def __init__(self, console):
        self.console = console
        self._launches = {}
        self._launchLock = threading.Lock()
        self._batch = None
        from .gpu_jobs import GPUJobs
        self._gpu = GPUJobs()
        from .gpu_jobs import OptimizationJobs
        self._optimization = OptimizationJobs(console.pathProject)
        self._optimizationStates = {}
        self._gpuLastStatus = 'IDLE'

    async def readCommand(self, line, ask):
        """Run exclusively in the existing input loop, never interrupting another prompt."""
        gpu = re.match(r'^\s*(optimization\s+start|simulation\s+gpu\s+start)(?:\s+|$)', line)
        if gpu:
            try:
                from .gpu_jobs import prepare
                words=shlex.split(line[gpu.end():],posix=False)
                if len(words)!=2 or words[0]!='--file':
                    raise ValueError('Use optimization start --file NAME.json or simulation gpu start --file NAME.json')
                name=words[1].strip('\"\'')
                kind='optimization' if gpu.group(1).startswith('optimization') else 'simulation'
                prepared=prepare(self.console.pathProject,name,kind)
                prepared['ipcA'] = getattr(self.console, 'ipcA', None)
                self.console.show({'jobCode':prepared['input'].get('jobCode','gpu_job'),
                                   'kind':kind,'symbols':list(prepared['input']['symbols']),
                                   'requestedPrecision':prepared.get('_requestedPrecisions',{}).get('precision'),
                                   'precisionSelection':precision_selection(dict(prepared['input'],device='GPU'),kind=kind,
                                       requested=prepared.get('_requestedPrecisions'),groups=prepared.get('_precisionGroups')),
                                   'scope':'Local offline GPU job; shared quote wallet; no live trading'})
                if (await ask('Start offline GPU '+kind+'? [y/N]: ')).strip().lower() not in ('y','yes'):
                    self.console.notify('GPU start canceled.');return True
                with self._launchLock:
                    if self.console._closed.is_set() or self.console._shutdownRequested.is_set():return True
                    token=object();self._launches[token]=('gpu',prepared)
                    try:self.console._commands.put_nowait(('research-launch',token))
                    except queue.Full:
                        self._launches.pop(token,None)
                        self.console.notify('Command queue is full; GPU job was not started.')
            except (KeyboardInterrupt,EOFError):self.console.notify('GPU start canceled.')
            except (ValueError,TypeError,OSError,KeyError) as error:
                self.console.notify('GPU input error: '+str(error))
            return True
        try:
            batch = re.match(r'^\s*simulation\s+batch\s+start(?:\s+|$)', line)
            start = parseStart('simulation start ' + line[batch.end():]) if batch else parseStart(line)
            if batch and start is not None:
                start = ('batch', start[1])
        except ValueError as error:
            self.console.notify('Research start input error: ' + str(error))
            return True
        if start is None:
            return False
        kind, name = start
        secret = None
        try:
            from research.core.cli import simulation_input, strategy_batch, training_input
            module = {'simulation': simulation_input, 'training': training_input, 'batch': strategy_batch}[kind]
            if kind == 'batch':
                with self._launchLock:
                    if (self._batch and not self._batch['finished']) or any(item[0] == 'batch' for item in self._launches.values()):
                        raise ValueError('A simulation batch is already being submitted; use simulation batch status.')
                name = name if name is not None else (await ask('Batch JSON filename inside scripts/research/simulation/: ')).strip()
                if not name:
                    raise ValueError('Choose a batch JSON input file.')
            data = readInput(self.console.pathProject, 'simulation' if kind == 'batch' else kind, name) if name is not None else await module.prompt(ask)
            if kind == 'training':
                if isinstance(data, dict) and isinstance(data.get('controlKey'), str):
                    secret = data['controlKey']
                data = training_input.validate(data, requireControlKey = False)
                if 'controlKey' not in data and 'outputNeuralNetworkCode' not in data:
                    data['controlKey'] = await ask('Control key (hidden): ', secret = True)
                secret = data.get('controlKey') if isinstance(data.get('controlKey'), str) else None
            params = module.validate(data)
            if kind=='simulation':
                self.console.show({'precisionSelection':precision_selection(params,requested=data)})
            if kind == 'batch':
                self.console.show({'batchCode': params['batchCode'], 'simulationCodeRanges': params['runs'].codeRanges(),
                                   'runCount': len(params['runs']),
                                   'precisionSelection':precision_selection(params['runs'][0],requested=data['baseSimulation']),
                                   'scope': 'Existing historical simulation queue; simulator activation is unchanged.'})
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
        if kind == 'gpu':
            if params['kind'] == 'optimization':
                code = self._optimization.start(params)
                self.console.show({'optimizationCode': code})
            else:
                self._gpu.start(params)
            self.console.notify('Optimization queued; use optimization status/result.' if params['kind'] == 'optimization'
                                else 'GPU simulation started; use simulation gpu status/result/stop.')
            return
        if kind == 'batch':
            if self._batch and not self._batch['finished']:
                raise ValueError('A simulation batch is already being submitted')
            self._batch = {'batchCode': params['batchCode'], 'runs': params['runs'], 'next': 0,
                           'accepted': [], 'waiting': False, 'finished': False, 'stoppedCode': None}
            self.console.notify('Batch validated; variants will be submitted one at a time to the existing simulation manager.')
            return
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
                if kind == 'training':
                    outputCode = result.get('outputNeuralNetworkCode')
                    if isinstance(outputCode, str) and re.fullmatch(r'[A-Za-z0-9_-]{1,100}', outputCode):
                        message += ' Output model code: ' + outputCode + '.'
                self.console.notify(message)
            elif isinstance(result, dict) and result.get('responseOn') == response and result.get('result') is False:
                if kind == 'simulation' and result.get('reason') == 'INVALID_ANALYSIS':
                    guidance = 'Check currency analysis settings: indicator parameters may be invalid or no indicator lines are active.'
                elif kind == 'training' and result.get('message') == 'CUDA was explicitly requested, but CUDA is unavailable':
                    guidance = 'CUDA was requested but is unavailable. Choose trainingDevice cpu or auto, or check the CUDA installation.'
                elif kind == 'training' and isinstance(result.get('message'),str) and result['message'].startswith('trainingPrecision=16 '):
                    guidance = 'FP16 training is unavailable for this device or model. Select trainingPrecision FP32 or a supported CPU/CUDA AMP device.'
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
        if command == 'optimization':
            if not args or len(args) > 2:
                raise ValueError('Use optimization list|queue|status|result|pause|resume|cancel [CODE]')
            action = args[0]
            code = args[1] if len(args) == 2 else None
            if action in ('list', 'queue') and code is None:
                output = getattr(self._optimization, action)()
            elif action in ('status', 'result', 'pause', 'resume', 'cancel', 'stop'):
                output = getattr(self._optimization, 'cancel' if action == 'stop' else action)(code)
            else:
                raise ValueError('Use optimization start --file NAME.json, list, queue, status, result, pause, resume or cancel')
            self.console.show(output)
            return True
        if command == 'simulation' and args[:1] == ['gpu']:
            values=args[1:]
            if values==['status']:self.console.show(self._gpu.status())
            elif values==['result']:self.console.show(self._gpu.result())
            elif values==['stop']:
                self.console.show(self._gpu.stop())
                self.console.notify('Stop requested; the current GPU batch finishes before the job stops.')
            else:raise ValueError('Use start --file NAME.json, status, result or stop for offline GPU jobs.')
            return True
        if command == 'simulation' and args[:1] == ['batch']:
            if args == ['batch', 'status']:
                self._showBatch()
                return True
            if args[:2] == ['batch', 'start']:
                raise ValueError('Use batch start from the interactive research console; no request was sent.')
            raise ValueError(self.help)
        if command == 'simulation' and args[:1] == ['compare']:
            return self._compare(args[1:])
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
        fields = ('type', 'nKlines', 'generationTime', 'status', 'completion', 'completion_ETC_s',
                  'safetensors', 'formatVersion', 'analysisScope', 'sourceNeuralNetworkCode',
                  'headerStatus', 'weightsValidated', 'trainingDevice', 'trainingPrecision') if command == 'model' else (
            'processType', 'neuralNetworkCode', 'status', 'completion', 'completion_ETC_s', 'symbol', 'targetCurrencySymbol',
            'nEpochs', 'batchSize', 'learningRate', 'generationTime', 'sourceNeuralNetworkCode',
            'trainingDevice', 'trainingDeviceResolved', 'trainingPrecision')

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
            view = {'items': rows, 'jobError': result.get('lastError') is not None,
                    'storageError': result.get('storageError') is not None}
            errors = result.get('checkpointErrors')
            if isinstance(errors, dict) and errors:
                reasons = {'Checkpoint storage is not accessible',
                           'Checkpoint filenames contain invalid model codes',
                           'Checkpoint metadata is invalid or unreadable; weights were not loaded',
                           'Checkpoint path is invalid, duplicated or inaccessible',
                           'Checkpoint code conflicts with a protected DB model'}
                filtered = {code: reason if isinstance(reason, str) and reason in reasons else 'Checkpoint inspection failed'
                            for code, reason in errors.items()
                            if isinstance(code, str) and re.fullmatch(r'[A-Za-z0-9_-]{1,100}', code)
                            and (len(args) == 1 or code in (args[1], 'storage', 'invalidNames'))}
                if filtered:
                    view['checkpointErrors'] = dict(list(filtered.items())[:50])
            self.console.show(view)

        self.console.request(command.title() + ' status', 'getResearchJobStatus', {}, show)
        return True

    def _result(self, command, args):
        if not 2 <= len(args) <= (4 if command == 'simulation' else 3):
            raise ValueError(self.help)
        if command == 'simulation':
            view = args[2] if len(args) >= 3 else 'summary'
            if view not in ('summary', 'trades', 'reports', 'analysis'):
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
            self.console.show({key: result[key] for key in ('view', 'offset', 'total', 'nextOffset', 'basis', 'items') if key in result})

        self.console.request(command.title() + ' result', function, params, show, target = target)
        return True

    def process(self, now):
        for job in self._optimization.manager.list():
            previous = self._optimizationStates.get(job['code'])
            self._optimizationStates[job['code']] = job['state']
            if previous != job['state'] and job['state'] in ('completed', 'failed', 'cancelled'):
                self.console.notify('Optimization ' + job['code'] + ' ' + job['state'] + '. Use optimization result ' + job['code'] + '.')
                if job['state'] == 'failed':
                    self.console.show(job)
        gpu_status=self._gpu.status()
        if gpu_status['status']!=self._gpuLastStatus:
            self._gpuLastStatus=gpu_status['status']
            if gpu_status['status'] in ('COMPLETED','STOPPED','ERROR'):
                self.console.notify('GPU simulation '+gpu_status['status'].lower()+'. Use simulation gpu result.')
                if gpu_status['status']=='ERROR':self.console.show(gpu_status)
        batch = self._batch
        if not batch or batch['finished'] or batch['waiting'] or self.console._closed.is_set() or self.console._shutdownRequested.is_set():
            return
        if batch['next'] >= len(batch['runs']):
            batch['finished'] = True
            self.console.notify('Batch submission completed; simulations may still be queued/running. Use simulation list/status and result.')
            self._showBatch()
            return
        params = batch['runs'][batch['next']]
        batch['waiting'] = True

        def confirmed(result):
            batch['waiting'] = False
            if (isinstance(result, dict) and result.get('responseOn') == 'ADDREQUEST' and result.get('result') is True
                    and result.get('simulationCode') == params['simulationCode']):
                batch['accepted'].append(params['simulationCode'])
                batch['next'] += 1
                simulator = result.get('simulator')
                suffix = simulator.removeprefix('SIMULATOR') if isinstance(simulator, str) else ''
                if result.get('active') is False:
                    enable = 'simulator enable ' + suffix if re.fullmatch(r'[0-9]{1,6}', suffix) else 'simulator enable all'
                    state = 'Queued while its simulator is disabled; use ' + enable + ' to start automatically.'
                elif result.get('active') is True:
                    state = 'Its simulator is enabled; execution starts automatically when available.'
                else:
                    state = 'Use simulator status to inspect activation.'
                self.console.notify('Batch variant accepted: ' + params['simulationCode'] + '. ' + state)
            else:
                batch['finished'] = True
                batch['stoppedCode'] = params['simulationCode']
                batch['outcome'] = 'rejected' if isinstance(result, dict) and result.get('result') is False else 'unconfirmed'
                self.console.notify('Batch submission stopped at ' + params['simulationCode'] + ' (' + batch['outcome'] + '). '
                                    'Earlier accepted jobs remain queued/running; remaining variants were not sent. '
                                    'Check simulation list/status for duplicates, invalid analysis settings or an unknown outcome. No retry was sent.')
                self._showBatch()

        self.console.request('Batch variant start', 'addSimulation', params, confirmed,
                             target = 'SIMULATIONMANAGER', sensitive = True)

    def _showBatch(self):
        batch = self._batch
        if not batch:
            self.console.notify('No batch has been submitted in this console session.')
            return
        self.console.show({'batchCode': batch['batchCode'], 'total': len(batch['runs']), 'acceptedCodes': batch['accepted'],
                           'submissionFinished': batch['finished'], 'awaitingReply': batch['waiting'],
                           'stoppedCode': batch['stoppedCode'], 'outcome': batch.get('outcome'),
                           'remainingUnsent': len(batch['runs']) - batch['next'] - (1 if batch['waiting'] or batch['stoppedCode'] else 0)})

    def _compare(self, codes):
        if len(codes) < 2 or len(set(codes)) != len(codes):
            raise ValueError('Compare at least 2 distinct completed simulation codes')
        if any(not re.fullmatch(r'[A-Za-z0-9_-]{1,100}', code) for code in codes):
            raise ValueError('Comparison codes must use 1-100 ASCII letters, digits, underscores or hyphens')
        # Read one bounded page at a time, keeping the console request budget
        # available to status/stop commands even for a large comparison.
        pending, results = deque(codes), {}

        def unavailable(message):
            self.console.notify('Comparison unavailable: ' + message + ' No ranking was produced.')

        def fetch(offset = 0):
            if self.console._closed.is_set() or self.console._shutdownRequested.is_set():
                return
            code = pending[0]

            def show(result):
                if not isinstance(result, dict) or result.get('result') is not True:
                    unavailable(code + ' has no completed readable saved result.')
                    return
                items, total, nextOffset = result.get('items'), result.get('total'), result.get('nextOffset')
                if (type(items) is not list or len(items) > 20 or type(total) is not int or total < 0
                        or result.get('offset') != offset or offset + len(items) > total
                        or nextOffset is not None and (type(nextOffset) is not int
                            or nextOffset != offset + len(items) or not offset < nextOffset < total)):
                    unavailable(code + ' returned an invalid analysis page.')
                    return
                previous = results.get(code)
                if previous is None:
                    previous = results[code] = dict(result, items=[])
                elif (previous.get('comparisonKey') != result.get('comparisonKey') or previous['total'] != total):
                    unavailable(code + ' changed while its analysis pages were read.')
                    return
                previous['items'].extend(items)
                previous['nextOffset'] = nextOffset
                if nextOffset is not None:
                    fetch(nextOffset)
                    return
                pending.popleft()
                if pending:
                    fetch()
                    return
                from research.core.cli.result_analysis import rank
                try:
                    items = rank(results)
                except (ValueError, KeyError, TypeError, OverflowError) as error:
                    unavailable(str(error))
                    return
                self.console.show({'ranking': 'Per asset: wallet return descending, then trade-event wallet drawdown ascending; equal scores share rank.',
                                   'basis': result.get('basis'), 'items': items})

            self.console.request('Simulation comparison', 'getSimulationResultPage',
                                 {'simulationCode': code, 'dataName': 'analysis', 'offset': offset, 'limit': 20},
                                 show, target = 'SIMULATIONMANAGER')

        fetch()
        return True

    def cancelInputs(self):
        with self._launchLock:
            self._launches.clear()
        self._gpu.close()
        self._optimization.close()
