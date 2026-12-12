"""Analyzer count operations coordinated by the TradeManager process loop."""
from common.program_config import saveAnalyzerCount


class AnalyzerControl:
    def __init__(self, pathProject, pool, currencyAnalyses):
        self.pathProject = pathProject
        self.pool = pool
        self.currencyAnalyses = currencyAnalyses
        self.operationID = 0
        self.operation = None
        self.lastResult = None
        self.confirmedCount = pool.actualCount if pool is not None else 0
        self.confirmedNames = list(pool.names) if pool is not None else []
        if pool is not None:
            self.currencyAnalyses.setAnalyzerLiveness(lambda: list(self.pool.names))

    def status(self):
        analyses = self.currencyAnalyses.getStatus()
        children = getattr(self.pool, 'children', {}) if self.pool is not None else {}
        names = list(self.pool.names) if self.pool is not None else list(self.confirmedNames)
        analyzers = []
        for name in names:
            process = children.get(name, {}).get('process')
            analyzers.append({'name': name,
                              'pid': process.pid if process is not None else None,
                              'analyses': [analysis['code'] for analysis in analyses if analysis['analyzer'] == name]})
        return {'nAnalyzers': self.confirmedCount,
                'nRunningAnalyzers': self.pool.actualCount if self.pool is not None else 0,
                'busy': self.operation is not None,
                'operationID': self.operationID,
                'operation': dict(self.operation) if self.operation is not None else None,
                'lastResult': dict(self.lastResult) if self.lastResult is not None else None,
                'placement': self.currencyAnalyses.getAnalyzerMoveStatus(),
                'analyzers': analyzers}

    def process(self):
        if self.pool is not None:
            self.pool.process()
            self.currencyAnalyses.setLiveAnalyzerNames(self.pool.names)
        self.currencyAnalyses.processAnalyzerMoves()

    def setCount(self, count):
        if type(count) is not int or not 1 <= count <= 20:
            return {'result': False, 'message': 'nAnalyzers must be an integer between 1 and 20'}
        rejection = self.__begin('resize', count)
        if rejection is not None:
            return rejection
        acceptance = {'result': True, 'operationID': self.operationID}
        current = self.pool.actualCount
        try:
            if count == current:
                self.__finish({'result': True, 'moved': [], 'message': ''}, persist = True)
            elif count > current:
                self.pool.resize(count, lambda result: self.__onGrowth(result, current))
            else:
                names = list(self.pool.names)[:count]
                self.currencyAnalyses.resizeAnalyzers(names, self.__onShrinkPlacement)
        except Exception as error:
            self.__finish({'result': False, 'message': str(error)})
        return acceptance

    def rebalance(self):
        rejection = self.__begin('rebalance', None)
        if rejection is not None:
            return rejection
        acceptance = {'result': True, 'operationID': self.operationID}
        try:
            self.currencyAnalyses.rebalanceAnalyzers(self.__finish)
        except Exception as error:
            self.__finish({'result': False, 'message': str(error)})
        return acceptance

    def __begin(self, kind, target):
        if self.pool is None:
            return {'result': False, 'message': 'Analyzer pool is unavailable'}
        if self.operation is not None:
            if self.operation['kind'] == kind and self.operation['target'] == target:
                self.currencyAnalyses.resumeAnalyzerMoves()
                return {'result': True, 'operationID': self.operationID, 'message': 'Existing operation resumed'}
            return {'result': False, 'message': 'Analyzer operation is already in progress',
                    'operationID': self.operationID}
        if list(self.pool.names) != self.confirmedNames:
            return {'result': False, 'message': 'Analyzer child count differs from confirmed placement; restart the core to restore consistent ownership',
                    'nAnalyzers': self.confirmedCount, 'nRunningAnalyzers': self.pool.actualCount}
        self.operationID += 1
        self.operation = {'kind': kind, 'target': target, 'moved': [],
                          'expectedNames': [f'ANALYZER{i}' for i in range(target)] if kind == 'resize' else list(self.pool.names)}
        return None

    def __onGrowth(self, result, originalCount):
        if not result.get('result'):
            self.__finish(result)
            return
        if list(self.pool.names) != self.operation['expectedNames']:
            self.__finish({'result': False, 'message': 'Analyzer survivors differ from the requested process list.'})
            return
        def onPlacement(placementResult):
            if placementResult.get('result'):
                self.__finish(placementResult, persist = True)
            else:
                self.pool.resize(originalCount, lambda rollbackResult: self.__finish({
                    **placementResult,
                    'message': placementResult.get('message', '') +
                               ('' if rollbackResult.get('result') else '; rollback: ' + rollbackResult.get('message', 'failed'))}))
        self.currencyAnalyses.resizeAnalyzers(list(self.pool.names), onPlacement)

    def __onShrinkPlacement(self, result):
        if not result.get('result'):
            self.__finish(result)
            return
        self.operation['moved'] = list(result.get('moved', []))
        self.pool.resize(self.operation['target'],
                         lambda poolResult: self.__finish(poolResult, persist = bool(poolResult.get('result'))))

    def __finish(self, result, persist = False):
        if self.operation is None:
            return
        survivingNames = list(self.pool.names)
        self.currencyAnalyses.setLiveAnalyzerNames(survivingNames)
        if result.get('result') and survivingNames != self.operation['expectedNames']:
            result = {**result, 'result': False, 'message': 'Analyzer survivors differ from the requested process list.'}
        if result.get('result'):
            self.confirmedCount = len(survivingNames)
            self.confirmedNames = survivingNames
        final = {'result': bool(result.get('result')),
                 'operationID': self.operationID,
                 'nAnalyzers': self.confirmedCount,
                 'moved': list(result.get('moved', self.operation['moved'])),
                 'message': result.get('message', ''),
                 'persisted': None}
        if persist and final['result']:
            try:
                saveAnalyzerCount(self.pathProject, len(survivingNames))
                final['persisted'] = True
            except Exception as error:
                final['result'] = False
                final['persisted'] = False
                final['message'] = 'Analyzer count changed, but saving system.config failed: ' + str(error)
        self.lastResult = final
        self.operation = None
