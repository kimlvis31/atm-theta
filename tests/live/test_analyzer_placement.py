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
        values = {'deferredPlacementUpdates': deque(), 'uncertainAnalyses': set(), 'ipcA': ipc, 'commands': {},
                  'generationSequence': len(owners), 'tmConfig': {'print_Error': False, 'print_Warning': False},
                  'currencyAnalyses': {}, 'linearizedAnalyses': {}}
        for generation, (code, owner) in enumerate(owners.items(), 1):
            values['currencyAnalyses'][code] = self.module.CurrencyAnalysisRecord(
                code, 'BTC', 'config', {'v': 1}, self.module.CurrencyAnalysisStatus.ANALYZING,
                allocatedAnalyzer = owner, generationID = generation)
            values['linearizedAnalyses'][code] = {'data': {1: 'old'}, 'timestamps': deque([1]), 'lastReceived': 1}
        for name, value in values.items():
            setattr(manager, '_CurrencyAnalyses__' + name, value)
        manager._CurrencyAnalyses__allocator = self.module.AnalyzerAllocator(
            ipc, [f'ANALYZER{i}' for i in range(count)], values['currencyAnalyses'],
            manager._CurrencyAnalyses__resetAnalysis, manager._CurrencyAnalyses__announceAnalysisOwner,
            manager._CurrencyAnalyses__placementFinished, manager._CurrencyAnalyses__logger,
            hasPendingLifecycle = lambda: bool(manager._CurrencyAnalyses__commands) or bool(manager._CurrencyAnalyses__uncertainAnalyses),
            nextGeneration = manager._CurrencyAnalyses__nextGeneration)
        return manager

    def acknowledge(self, manager, functionID, preserveExisting = True):
        requests = [request for request in list(self.requests) if request['functionID'] == functionID]
        for request in requests:
            manager._CurrencyAnalyses__far_onAnalysisMovesResponse(request['targetProcess'], request['functionParams']['moveID'],
                functionID.removesuffix('AnalysisMoves'), True,
                generations = ({entry['currencyAnalysisCode']: entry['existingGenerationID' if preserveExisting else 'generationID']
                                for entry in request['functionParams']['analyses']}
                               if functionID == 'recoverAnalysisMoves' else request['functionParams']['generations']))

    def finishMove(self, manager):
        for functionID in ('prepareAnalysisMoves', 'activateAnalysisMoves', 'finalizeAnalysisMoves'):
            self.acknowledge(manager, functionID)

    def test_rebalance_minimum_moves_and_idempotence(self):
        manager = self.makeManager({'a': 0, 'b': 0, 'c': 0, 'd': 0, 'e': 1})
        done = Mock()
        manager.rebalanceAnalyzers(done)
        self.finishMove(manager)
        result = done.call_args.args[0]
        self.assertTrue(result['result'])
        self.assertEqual(len(result['moved']), 2)
        owners = [ca.allocatedAnalyzer for ca in manager._CurrencyAnalyses__currencyAnalyses.values()]
        self.assertEqual(sorted(owners.count(i) for i in range(3)), [1, 2, 2])
        done.reset_mock()
        manager.rebalanceAnalyzers(done)
        self.assertEqual(done.call_args.args[0]['moved'], [])

    def test_increase_does_not_move_and_shrink_waits_for_commit(self):
        manager = self.makeManager({'a': 0, 'b': 2})
        done = Mock()
        manager.setLiveAnalyzerNames([f'ANALYZER{i}' for i in range(4)])
        manager.resizeAnalyzers(['ANALYZER0', 'ANALYZER1', 'ANALYZER2', 'ANALYZER3'], done)
        self.assertEqual(done.call_args.args[0]['moved'], [])
        done.reset_mock()
        manager.resizeAnalyzers(['ANALYZER0', 'ANALYZER1'], done)
        self.assertEqual(len(manager._CurrencyAnalyses__allocator.analyzers), 4)
        self.acknowledge(manager, 'prepareAnalysisMoves')
        self.assertFalse(done.called)
        self.acknowledge(manager, 'activateAnalysisMoves')
        self.assertFalse(done.called)
        self.acknowledge(manager, 'finalizeAnalysisMoves')
        self.assertEqual(len(manager._CurrencyAnalyses__allocator.analyzers), 2)
        self.assertEqual(manager._CurrencyAnalyses__currencyAnalyses['b'].allocatedAnalyzer, 0)

    def test_failed_prepare_preserves_owner_and_results(self):
        manager = self.makeManager({'a': 2})
        done = Mock()
        manager.resizeAnalyzers(['ANALYZER0'], done)
        manager._CurrencyAnalyses__far_onCurrencyAnalysisStatusUpdate('ANALYZER2', 'a', self.module.caWorker.STATUS_ERROR, generationID = 1)
        with patch.object(self.module.auxiliaries, 'getNextIntervalTickTimestamp', side_effect = lambda intervalID, timestamp, nTicks: timestamp + nTicks):
            manager._CurrencyAnalyses__far_onAnalysisGeneration('ANALYZER2', 'a', {'OPENTIME': 2}, generationID = 1)
        request = next(r for r in self.requests if r['functionID'] == 'prepareAnalysisMoves')
        manager._CurrencyAnalyses__far_onAnalysisMovesResponse(request['targetProcess'], request['functionParams']['moveID'], 'prepare', False, 'failed')
        self.assertFalse(done.call_args.args[0]['result'])
        self.assertEqual(manager._CurrencyAnalyses__currencyAnalyses['a'].allocatedAnalyzer, 2)
        self.assertEqual(manager._CurrencyAnalyses__linearizedAnalyses['a']['lastReceived'], 2)
        self.assertEqual(manager._CurrencyAnalyses__currencyAnalyses['a'].status, 'ERROR')
        self.assertTrue(any(r['functionID'] == 'cancelAnalysisMoves' for r in self.requests))

    def test_stale_owner_rejected_and_attached_buffer_reset(self):
        manager = self.makeManager({'a': 2})
        receiver = Mock()
        manager._CurrencyAnalyses__currencyAnalyses['a'].appliedAccounts['account'] = receiver
        manager.resizeAnalyzers(['ANALYZER0'], Mock())
        manager._CurrencyAnalyses__far_onCurrencyAnalysisStatusUpdate('ANALYZER2', 'a', self.module.caWorker.STATUS_ERROR, generationID = 1)
        self.assertEqual(manager._CurrencyAnalyses__currencyAnalyses['a'].status, 'ERROR')
        self.finishMove(manager)
        receiver.assert_called_once_with(currencyAnalysisCode = 'a', symbol = 'BTC', linearizedAnalysis = None)
        self.assertIsNone(manager._CurrencyAnalyses__linearizedAnalyses['a']['lastReceived'])
        self.assertFalse(manager._CurrencyAnalyses__allocator.isOwner('ANALYZER2', 'a', 1))
        self.assertTrue(manager._CurrencyAnalyses__allocator.isOwner('ANALYZER0', 'a', manager._CurrencyAnalyses__currencyAnalyses['a'].generationID))

    def test_missing_activation_ack_recovers_and_unlocks(self):
        manager = self.makeManager({'a': 2})
        done = Mock()
        manager.resizeAnalyzers(['ANALYZER0'], done)
        self.acknowledge(manager, 'prepareAnalysisMoves')
        transaction = manager._CurrencyAnalyses__allocator._AnalyzerAllocator__analysisMoves
        for _ in range(3):
            transaction['sent'] -= 6
            manager.processAnalyzerMoves()
        self.assertEqual(transaction['phase'], 'rollback')
        self.assertFalse(done.called)
        self.assertEqual(len(manager._CurrencyAnalyses__allocator.analyzers), 3)
        manager.resumeAnalyzerMoves()
        self.acknowledge(manager, 'rollbackAnalysisMoves')
        self.acknowledge(manager, 'recoverAnalysisMoves')
        done.assert_called_once()
        self.assertFalse(done.call_args.args[0]['result'])
        self.assertFalse(manager.getAnalyzerMoveStatus()['busy'])
        self.assertEqual(manager._CurrencyAnalyses__currencyAnalyses['a'].allocatedAnalyzer, 2)

    def test_prepare_timeout_cancels_without_shrink(self):
        manager = self.makeManager({'a': 2})
        done = Mock()
        manager.resizeAnalyzers(['ANALYZER0'], done)
        manager._CurrencyAnalyses__allocator._AnalyzerAllocator__analysisMoves['sent'] -= 6
        manager.processAnalyzerMoves()
        self.assertFalse(done.call_args.args[0]['result'])
        self.assertEqual(done.call_args.args[0]['nAnalyzers'], 3)
        self.assertFalse(manager.getAnalyzerMoveStatus()['busy'])

    def test_unallocated_analysis_and_configuration_are_preserved(self):
        manager = self.makeManager({'a': 0, 'b': 0, 'waiting': None})
        waiting = manager._CurrencyAnalyses__currencyAnalyses['waiting']
        waiting.setStatus(self.module.CurrencyAnalysisStatus.CONFIGNOTFOUND)
        waiting.configuration = None
        configuration = manager._CurrencyAnalyses__currencyAnalyses['a'].configuration
        manager.rebalanceAnalyzers(Mock())
        self.finishMove(manager)
        self.assertIsNone(waiting.allocatedAnalyzer)
        self.assertEqual(waiting.status, 'CONFIGNOTFOUND')
        self.assertIsNone(waiting.configuration)
        self.assertIs(manager._CurrencyAnalyses__currencyAnalyses['a'].configuration, configuration)
        self.assertEqual(manager._CurrencyAnalyses__allocator.central['nCurrencyAnalysis']['UNALLOCATED'], 1)

    def test_unrecognized_summary_and_wrong_owner_are_ignored(self):
        manager = self.makeManager({'a': 0})
        manager._CurrencyAnalyses__far_onAnalyzerSummaryUpdate('ANALYZERbad', 'averageAnalysisGenerationTime_ns')
        manager._CurrencyAnalyses__far_onAnalyzerSummaryUpdate('ANALYZER99', 'averageAnalysisGenerationTime_ns')
        manager._CurrencyAnalyses__far_onCurrencyAnalysisStatusUpdate('ANALYZER1', 'a', self.module.caWorker.STATUS_ERROR, generationID = 1)
        manager._CurrencyAnalyses__far_onCurrencyAnalysisStatusUpdate('ANALYZER0', 'missing', self.module.caWorker.STATUS_ERROR, generationID = 1)
        self.assertEqual(manager._CurrencyAnalyses__currencyAnalyses['a'].status, 'ANALYZING')
        manager._CurrencyAnalyses__ipcA.getPRD.assert_not_called()

    def test_activation_ack_precedes_buffer_reset_and_source_removal(self):
        manager = self.makeManager({'a': 2})
        receiver = Mock()
        manager.attachAccount('a', 'account', receiver)
        manager.resizeAnalyzers(['ANALYZER0'], Mock())
        self.acknowledge(manager, 'prepareAnalysisMoves')
        self.assertEqual(manager._CurrencyAnalyses__linearizedAnalyses['a']['lastReceived'], 1)
        receiver.assert_not_called()
        self.assertTrue(manager._CurrencyAnalyses__allocator.isOwner('ANALYZER2', 'a', 1))
        self.assertFalse(any(r['functionID'] == 'finalizeAnalysisMoves' for r in self.requests))
        self.acknowledge(manager, 'activateAnalysisMoves')
        receiver.assert_called_once()
        self.assertTrue(manager._CurrencyAnalyses__allocator.isOwner('ANALYZER0', 'a', manager._CurrencyAnalyses__currencyAnalyses['a'].generationID))
        self.assertTrue(any(r['functionID'] == 'finalizeAnalysisMoves' for r in self.requests))

    def test_source_crash_recovers_on_live_destination(self):
        manager = self.makeManager({'a': 2})
        live = ['ANALYZER0', 'ANALYZER1', 'ANALYZER2']
        manager.setAnalyzerLiveness(lambda: live)
        done = Mock()
        manager.resizeAnalyzers(['ANALYZER0'], done)
        self.acknowledge(manager, 'prepareAnalysisMoves')
        self.acknowledge(manager, 'activateAnalysisMoves')
        live.remove('ANALYZER2')
        manager.processAnalyzerMoves()
        self.acknowledge(manager, 'rollbackAnalysisMoves')
        self.acknowledge(manager, 'recoverAnalysisMoves', preserveExisting = False)
        self.assertFalse(done.call_args.args[0]['result'])
        self.assertEqual(manager._CurrencyAnalyses__currencyAnalyses['a'].allocatedAnalyzer, 0)
        self.assertFalse(manager.getAnalyzerMoveStatus()['busy'])

    def test_destination_crash_restores_live_source(self):
        manager = self.makeManager({'a': 2})
        live = ['ANALYZER0', 'ANALYZER1', 'ANALYZER2']
        manager.setAnalyzerLiveness(lambda: live)
        done = Mock()
        manager.resizeAnalyzers(['ANALYZER0'], done)
        self.acknowledge(manager, 'prepareAnalysisMoves')
        live.remove('ANALYZER0')
        manager.processAnalyzerMoves()
        self.acknowledge(manager, 'recoverAnalysisMoves')
        self.assertEqual(manager._CurrencyAnalyses__currencyAnalyses['a'].allocatedAnalyzer, 2)
        self.assertFalse(manager.getAnalyzerMoveStatus()['busy'])
        self.assertFalse(done.call_args.args[0]['result'])

    def test_all_owners_dead_marks_error_and_unlocks(self):
        manager = self.makeManager({'a': 2})
        live = ['ANALYZER0', 'ANALYZER1', 'ANALYZER2']
        manager.setAnalyzerLiveness(lambda: live)
        done = Mock()
        manager.resizeAnalyzers(['ANALYZER0'], done)
        self.acknowledge(manager, 'prepareAnalysisMoves')
        live.clear()
        manager.processAnalyzerMoves()
        ca = manager._CurrencyAnalyses__currencyAnalyses['a']
        self.assertEqual(ca.status, 'ERROR')
        self.assertIsNone(ca.allocatedAnalyzer)
        self.assertFalse(manager.getAnalyzerMoveStatus()['busy'])
        self.assertFalse(done.call_args.args[0]['result'])

    def test_recovery_timeout_does_not_keep_operation_locked(self):
        manager = self.makeManager({'a': 2})
        manager.resizeAnalyzers(['ANALYZER0'], Mock())
        self.acknowledge(manager, 'prepareAnalysisMoves')
        for _ in range(12):
            transaction = manager._CurrencyAnalyses__allocator._AnalyzerAllocator__analysisMoves
            if transaction is None:
                break
            transaction['sent'] -= 6
            manager.processAnalyzerMoves()
        self.assertFalse(manager.getAnalyzerMoveStatus()['busy'])
        self.assertEqual(manager._CurrencyAnalyses__currencyAnalyses['a'].status, 'ERROR')

    def test_lost_idle_owner_is_failed_and_never_accepted(self):
        manager = self.makeManager({'a': 2})
        manager.setLiveAnalyzerNames(['ANALYZER0'])
        self.assertIsNone(manager._CurrencyAnalyses__currencyAnalyses['a'].allocatedAnalyzer)
        self.assertEqual(manager._CurrencyAnalyses__currencyAnalyses['a'].status, 'ERROR')
        self.assertFalse(manager._CurrencyAnalyses__allocator.isOwner('ANALYZER2', 'a', 1))

    def test_account_reset_exception_holds_failed_account_and_allows_others(self):
        manager = self.makeManager({'a': 2})
        accountA = Mock(side_effect = RuntimeError('reset failed'))
        accountB = Mock()
        manager.attachAccount('a', 'accountA', accountA)
        manager.attachAccount('a', 'accountB', accountB)
        done = Mock()
        manager.resizeAnalyzers(['ANALYZER0'], done)
        self.finishMove(manager)
        self.assertTrue(any(request['functionID'] == 'finalizeAnalysisMoves' for request in self.requests))
        self.assertTrue(done.call_args.args[0]['result'])
        self.assertFalse(manager.getAnalyzerMoveStatus()['busy'])
        analysis = manager._CurrencyAnalyses__currencyAnalyses['a']
        self.assertEqual(analysis.heldAccounts, {'accountA'})
        accountA.assert_called_once_with(currencyAnalysisCode = 'a', symbol = 'BTC', linearizedAnalysis = None)
        accountB.assert_called_once_with(currencyAnalysisCode = 'a', symbol = 'BTC', linearizedAnalysis = None)
        with patch.object(self.module.auxiliaries, 'getNextIntervalTickTimestamp', side_effect = lambda intervalID, timestamp, nTicks: timestamp + nTicks):
            manager._CurrencyAnalyses__far_onAnalysisGeneration('ANALYZER0', 'a', {'OPENTIME': 2}, generationID = analysis.generationID)
        self.assertEqual(accountA.call_count, 1)
        self.assertEqual(accountB.call_count, 2)
        self.assertEqual(accountB.call_args.kwargs['linearizedAnalysis'], {'OPENTIME': 2})

    def test_failed_activation_preserves_live_original_buffers_and_status(self):
        manager = self.makeManager({'a': 2})
        receiver = Mock()
        manager.attachAccount('a', 'account', receiver)
        done = Mock()
        manager.resizeAnalyzers(['ANALYZER0'], done)
        self.acknowledge(manager, 'prepareAnalysisMoves')
        transaction = manager._CurrencyAnalyses__allocator._AnalyzerAllocator__analysisMoves
        manager._CurrencyAnalyses__far_onAnalysisMovesResponse('ANALYZER0', transaction['id'], 'activate', False, 'activation failed')
        self.acknowledge(manager, 'rollbackAnalysisMoves')
        self.acknowledge(manager, 'recoverAnalysisMoves')
        ca = manager._CurrencyAnalyses__currencyAnalyses['a']
        self.assertEqual(ca.allocatedAnalyzer, 2)
        self.assertEqual(ca.status, 'ANALYZING')
        self.assertEqual(manager._CurrencyAnalyses__linearizedAnalyses['a']['lastReceived'], 1)
        self.assertEqual(manager._CurrencyAnalyses__linearizedAnalyses['a']['data'], {1: 'old'})
        receiver.assert_not_called()
        self.assertFalse(done.call_args.args[0]['result'])
        refresh = next(request for request in self.requests if request['functionID'] == 'cancelAnalysisMoves' and request['targetProcess'] == 'ANALYZER2')
        self.assertEqual(refresh['functionParams']['refreshCodes'], ['a'])

    def test_success_requests_destination_status_refresh_after_ownership_switch(self):
        manager = self.makeManager({'a': 2})
        manager.resizeAnalyzers(['ANALYZER0'], Mock())
        self.finishMove(manager)
        refresh = next(request for request in self.requests if request['functionID'] == 'cancelAnalysisMoves' and request['targetProcess'] == 'ANALYZER0')
        self.assertEqual(refresh['functionParams']['refreshCodes'], ['a'])
        manager._CurrencyAnalyses__far_onCurrencyAnalysisStatusUpdate('ANALYZER0', 'a', self.module.caWorker.STATUS_ANALYZING, generationID = manager._CurrencyAnalyses__currencyAnalyses['a'].generationID)
        self.assertEqual(manager._CurrencyAnalyses__currencyAnalyses['a'].status, 'ANALYZING')

    def test_delayed_generation_from_same_process_is_rejected(self):
        manager = self.makeManager({'a': 0})
        analysis = manager._CurrencyAnalyses__currencyAnalyses['a']
        analysis.generationID = 2
        manager._CurrencyAnalyses__far_onCurrencyAnalysisStatusUpdate('ANALYZER0', 'a', self.module.caWorker.STATUS_ERROR, generationID = 1)
        manager._CurrencyAnalyses__far_onAnalysisGeneration('ANALYZER0', 'a', {'OPENTIME': 2}, generationID = 1)
        self.assertEqual(analysis.status, 'ANALYZING')
        self.assertEqual(manager._CurrencyAnalyses__linearizedAnalyses['a']['lastReceived'], 1)
        self.assertFalse(manager._CurrencyAnalyses__allocator.isOwner('ANALYZER0', 'a', True))

    def test_recreated_source_adopts_new_recovery_generation(self):
        manager = self.makeManager({'a': 2})
        done = Mock()
        manager.resizeAnalyzers(['ANALYZER0'], done)
        self.acknowledge(manager, 'prepareAnalysisMoves')
        transaction = manager._CurrencyAnalyses__allocator._AnalyzerAllocator__analysisMoves
        manager._CurrencyAnalyses__far_onAnalysisMovesResponse('ANALYZER0', transaction['id'], 'activate', False, 'failed')
        self.acknowledge(manager, 'rollbackAnalysisMoves')
        recovery = next(request for request in self.requests if request['functionID'] == 'recoverAnalysisMoves')
        generation = recovery['functionParams']['analyses'][0]['generationID']
        self.acknowledge(manager, 'recoverAnalysisMoves', preserveExisting = False)
        analysis = manager._CurrencyAnalyses__currencyAnalyses['a']
        self.assertEqual(analysis.generationID, generation)
        self.assertNotEqual(analysis.generationID, 1)
        self.assertIsNone(manager._CurrencyAnalyses__linearizedAnalyses['a']['lastReceived'])
        self.assertFalse(manager._CurrencyAnalyses__allocator.isOwner('ANALYZER2', 'a', 1))
        self.assertTrue(manager._CurrencyAnalyses__allocator.isOwner('ANALYZER2', 'a', generation))
