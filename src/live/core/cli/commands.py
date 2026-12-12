"""Only the existing, explicitly allowed AnalyzerControl IPC operations."""
from common.cli.console import safeFields


class LiveCommands:
    help = ('analyzer status|list|placement | analyzer set N (1..20) | analyzer rebalance\n'
            'analysis list | analysis status CODE | analysis restart CODE\n'
            'market list|status | market info SYMBOL | account list | account status ID')
    completions = {'analyzer': {name: None for name in ('status', 'list', 'placement', 'set', 'rebalance')},
                   'analysis': {name: None for name in ('list', 'status', 'restart')},
                   'market': {name: None for name in ('list', 'status', 'info')},
                   'account': {name: None for name in ('list', 'status')}}

    def __init__(self, console):
        self.console = console
        self.operation = None
        self.awaitingAcceptance = False

    def execute(self, command, args):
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
        notice = None
        if self.operation is not None:
            notice = f"Analyzer operation {self.operation['id']}: shutdown stopped waiting; outcome may be unknown. No retry was sent."
        self.operation = None
        self.awaitingAcceptance = False
        return notice
