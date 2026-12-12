import importlib
import unittest
from collections import deque
from unittest.mock import Mock, patch


class AnalyzerPlacementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = importlib.import_module('live.core.market_analysis.currency_analyses')

    def makeManager(self, owners, count = 3):
        manager = self.module.CurrencyAnalyses.__new__(self.module.CurrencyAnalyses)
        ipc = Mock()
        self.requests = []
        ipc.sendFAR.side_effect = lambda **kwargs: self.requests.append(kwargs)
        values = {'analysisMoves': None, 'analysisMoveSequence': 0, 'deferredPlacementUpdates': deque(), 'ipcA': ipc,
                  'analyzers': [{'processName': f'ANALYZER{i}', 'currencyAnalysisCodes': set(), 'currencySymbols': set()} for i in range(count)],
                  'analyzers_central': {'nAnalyzers': count, 'nCurrencyAnalysis': {}, 'averageAnalysisGenerationTime_ns': {}},
                  'currencyAnalyses': {}, 'linearizedAnalyses': {}}
        for code, owner in owners.items():
            values['currencyAnalyses'][code] = {'allocatedAnalyzer': owner, 'currencySymbol': 'BTC',
                'currencyAnalysisConfigurationCode': 'config', 'currencyAnalysisConfiguration': {'v': 1},
                'status': 'ANALYZING', 'appliedAccounts': {}}
            values['linearizedAnalyses'][code] = {'data': {1: 'old'}, 'timestamps': deque([1]), 'lastReceived': 1}
        for name, value in values.items():
            setattr(manager, '_CurrencyAnalyses__' + name, value)
        return manager

    def acknowledge(self, manager, functionID):
        requests = [request for request in list(self.requests) if request['functionID'] == functionID]
        for request in requests:
            manager._CurrencyAnalyses__far_onAnalysisMovesResponse(request['targetProcess'], request['functionParams']['moveID'],
                'prepare' if functionID == 'prepareAnalysisMoves' else 'commit', True)

    def test_rebalance_minimum_moves_and_idempotence(self):
        manager = self.makeManager({'a': 0, 'b': 0, 'c': 0, 'd': 0, 'e': 1})
        done = Mock()
        manager.rebalanceAnalyzers(done)
        self.acknowledge(manager, 'prepareAnalysisMoves')
        self.acknowledge(manager, 'commitAnalysisMoves')
        result = done.call_args.args[0]
        self.assertTrue(result['result'])
        self.assertEqual(len(result['moved']), 2)
        owners = [ca['allocatedAnalyzer'] for ca in manager._CurrencyAnalyses__currencyAnalyses.values()]
        self.assertEqual(sorted(owners.count(i) for i in range(3)), [1, 2, 2])
        done.reset_mock()
        manager.rebalanceAnalyzers(done)
        self.assertEqual(done.call_args.args[0]['moved'], [])

    def test_increase_does_not_move_and_shrink_waits_for_commit(self):
        manager = self.makeManager({'a': 0, 'b': 2})
        done = Mock()
        manager.resizeAnalyzers(['ANALYZER0', 'ANALYZER1', 'ANALYZER2', 'ANALYZER3'], done)
        self.assertEqual(done.call_args.args[0]['moved'], [])
        done.reset_mock()
        manager.resizeAnalyzers(['ANALYZER0', 'ANALYZER1'], done)
        self.assertEqual(len(manager._CurrencyAnalyses__analyzers), 4)
        self.acknowledge(manager, 'prepareAnalysisMoves')
        self.assertFalse(done.called)
        self.acknowledge(manager, 'commitAnalysisMoves')
        self.assertEqual(len(manager._CurrencyAnalyses__analyzers), 2)
        self.assertEqual(manager._CurrencyAnalyses__currencyAnalyses['b']['allocatedAnalyzer'], 0)

    def test_failed_prepare_preserves_owner_and_results(self):
        manager = self.makeManager({'a': 2})
        done = Mock()
        manager.resizeAnalyzers(['ANALYZER0'], done)
        manager._CurrencyAnalyses__far_onCurrencyAnalysisStatusUpdate('ANALYZER2', 'a', self.module.caWorker.STATUS_ERROR)
        with patch.object(self.module.auxiliaries, 'getNextIntervalTickTimestamp', side_effect = lambda intervalID, timestamp, nTicks: timestamp + nTicks):
            manager._CurrencyAnalyses__far_onAnalysisGeneration('ANALYZER2', 'a', {'OPENTIME': 2})
        request = next(r for r in self.requests if r['functionID'] == 'prepareAnalysisMoves')
        manager._CurrencyAnalyses__far_onAnalysisMovesResponse(request['targetProcess'], request['functionParams']['moveID'], 'prepare', False, 'failed')
        self.assertFalse(done.call_args.args[0]['result'])
        self.assertEqual(manager._CurrencyAnalyses__currencyAnalyses['a']['allocatedAnalyzer'], 2)
        self.assertEqual(manager._CurrencyAnalyses__linearizedAnalyses['a']['lastReceived'], 2)
        self.assertEqual(manager._CurrencyAnalyses__currencyAnalyses['a']['status'], 'ERROR')
        self.assertTrue(any(r['functionID'] == 'cancelAnalysisMoves' for r in self.requests))

    def test_stale_owner_rejected_and_attached_buffer_reset(self):
        manager = self.makeManager({'a': 2})
        receiver = Mock()
        manager._CurrencyAnalyses__currencyAnalyses['a']['appliedAccounts']['account'] = receiver
        manager.resizeAnalyzers(['ANALYZER0'], Mock())
        manager._CurrencyAnalyses__far_onCurrencyAnalysisStatusUpdate('ANALYZER2', 'a', self.module.caWorker.STATUS_ERROR)
        self.assertEqual(manager._CurrencyAnalyses__currencyAnalyses['a']['status'], 'ERROR')
        self.acknowledge(manager, 'prepareAnalysisMoves')
        self.acknowledge(manager, 'commitAnalysisMoves')
        receiver.assert_called_once_with(currencyAnalysisCode = 'a', symbol = 'BTC', linearizedAnalysis = None)
        self.assertIsNone(manager._CurrencyAnalyses__linearizedAnalyses['a']['lastReceived'])
        self.assertFalse(manager._CurrencyAnalyses__isAnalysisOwner('ANALYZER2', 'a'))
        self.assertTrue(manager._CurrencyAnalyses__isAnalysisOwner('ANALYZER0', 'a'))

    def test_commit_retry_is_bounded_and_resumable(self):
        manager = self.makeManager({'a': 2})
        done = Mock()
        manager.resizeAnalyzers(['ANALYZER0'], done)
        self.acknowledge(manager, 'prepareAnalysisMoves')
        transaction = manager._CurrencyAnalyses__analysisMoves
        for _ in range(4):
            transaction['sent'] -= 6
            manager.processAnalyzerMoves()
        self.assertEqual(transaction['attempts'], 3)
        self.assertTrue(manager.getAnalyzerMoveStatus()['awaitingRetry'])
        self.assertFalse(done.called)
        self.assertEqual(len(manager._CurrencyAnalyses__analyzers), 3)
        manager.resumeAnalyzerMoves()
        self.assertEqual(transaction['attempts'], 1)
        self.acknowledge(manager, 'commitAnalysisMoves')
        done.assert_called_once()

    def test_prepare_timeout_cancels_without_shrink(self):
        manager = self.makeManager({'a': 2})
        done = Mock()
        manager.resizeAnalyzers(['ANALYZER0'], done)
        manager._CurrencyAnalyses__analysisMoves['sent'] -= 6
        manager.processAnalyzerMoves()
        self.assertFalse(done.call_args.args[0]['result'])
        self.assertEqual(done.call_args.args[0]['nAnalyzers'], 3)
        self.assertFalse(manager.getAnalyzerMoveStatus()['busy'])

    def test_unallocated_analysis_and_configuration_are_preserved(self):
        manager = self.makeManager({'a': 0, 'b': 0, 'waiting': None})
        waiting = manager._CurrencyAnalyses__currencyAnalyses['waiting']
        waiting['status'] = 'CONFIGNOTFOUND'
        waiting['currencyAnalysisConfiguration'] = None
        configuration = manager._CurrencyAnalyses__currencyAnalyses['a']['currencyAnalysisConfiguration']
        manager.rebalanceAnalyzers(Mock())
        self.acknowledge(manager, 'prepareAnalysisMoves')
        self.acknowledge(manager, 'commitAnalysisMoves')
        self.assertIsNone(waiting['allocatedAnalyzer'])
        self.assertEqual(waiting['status'], 'CONFIGNOTFOUND')
        self.assertIsNone(waiting['currencyAnalysisConfiguration'])
        self.assertIs(manager._CurrencyAnalyses__currencyAnalyses['a']['currencyAnalysisConfiguration'], configuration)
        self.assertEqual(manager._CurrencyAnalyses__analyzers_central['nCurrencyAnalysis']['UNALLOCATED'], 1)

    def test_unrecognized_summary_and_wrong_owner_are_ignored(self):
        manager = self.makeManager({'a': 0})
        manager._CurrencyAnalyses__far_onAnalyzerSummaryUpdate('ANALYZERbad', 'averageAnalysisGenerationTime_ns')
        manager._CurrencyAnalyses__far_onAnalyzerSummaryUpdate('ANALYZER99', 'averageAnalysisGenerationTime_ns')
        manager._CurrencyAnalyses__far_onCurrencyAnalysisStatusUpdate('ANALYZER1', 'a', self.module.caWorker.STATUS_ERROR)
        manager._CurrencyAnalyses__far_onCurrencyAnalysisStatusUpdate('ANALYZER0', 'missing', self.module.caWorker.STATUS_ERROR)
        self.assertEqual(manager._CurrencyAnalyses__currencyAnalyses['a']['status'], 'ANALYZING')
        manager._CurrencyAnalyses__ipcA.getPRD.assert_not_called()
