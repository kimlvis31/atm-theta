"""Research process inspection without starting simulations or trading jobs."""
from common.cli.console import safeFields


class ResearchCommands:
    help = ('simulator list | simulator status [NAME] | simulator enable|disable INDEX|all\n'
            'simulation list | simulation status ID | model list | model info ID\n'
            'training list | training status ID')
    completions = {'simulator': {name: None for name in ('list', 'status', 'enable', 'disable')},
                   'simulation': {'list': None, 'status': None},
                   'model': {'list': None, 'info': None}, 'training': {'list': None, 'status': None}}

    def __init__(self, console):
        self.console = console

    def execute(self, command, args):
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
        if not args or args[0] not in ('list', 'status') or len(args) > 2 or (args[0] == 'list' and len(args) != 1):
            raise ValueError(self.help)

        def show(result):
            if not isinstance(result, dict) or not result.get('result'):
                self.console.notify('Simulation manager status unavailable; local worker state follows.')
                self.console.show([row for row in self.console.processRows() if row['name'].startswith('SIMULATOR')])
                return
            if command == 'simulation':
                simulations = result.get('simulations', {})
                rows = [{'code': code, **safeFields(item, ('status', 'simulator', 'completion'))}
                        for code, item in simulations.items() if isinstance(item, dict)]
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
        if not ((args == ['list']) or (len(args) == 2 and args[0] == ('info' if command == 'model' else 'status'))):
            raise ValueError(self.help)
        fields = ('type', 'nKlines', 'generationTime', 'status', 'completion', 'completion_ETC_s') if command == 'model' else (
            'processType', 'neuralNetworkCode', 'status', 'completion', 'completion_ETC_s', 'symbol',
            'nEpochs', 'batchSize', 'learningRate', 'generationTime')

        def show(result):
            if not isinstance(result, dict) or not result.get('result'):
                self.console.notify('Research job status unavailable.')
                return
            source = result.get('neuralNetworks' if command == 'model' else 'processes', {})
            rows = [{'code': code, **safeFields(item, fields)} for code, item in source.items()
                    if len(args) == 1 or code == args[1]]
            if len(args) == 2 and not rows:
                self.console.notify('Requested research item was not found.')
            self.console.show({'items': rows, 'jobError': result.get('lastError') is not None,
                               'storageError': result.get('storageError') is not None})

        self.console.request(command.title() + ' status', 'getResearchJobStatus', {}, show)
        return True

    def process(self, now):
        pass
