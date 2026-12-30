"""Permanent offline Research simulation input and queue-boundary regressions."""
import ast
import asyncio
import copy
import importlib
import json
import time
import types
import unittest
from collections import defaultdict, deque
from pathlib import Path
from unittest import mock

from research.core.cli.simulation_input import prompt, validate


_PROJECT = Path(__file__).resolve().parents[2]


def loadNode(relativePath, name, **dependencies):
    path = _PROJECT / relativePath
    tree = ast.parse(path.read_text(encoding = 'utf-8'))
    node = next(node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name == name)
    namespace = dict(dependencies, __name__ = 'simulation_input_test_runtime')
    if relativePath.startswith('src/research/core/simulation/'):
        namespace['__package__'] = 'research.core.simulation'
    if relativePath == 'src/research/core/simulation/simulation.py' and name == 'Simulation':
        # Startup still uses the supplied local boundaries; inherited methods
        # come from their unchanged production component classes.
        for suffix, part in (('GPUReplay', 'gpu_replay'), ('Account', 'account'), ('Orders', 'orders'),
                             ('Execution', 'execution'), ('Reporting', 'reporting'),
                             ('StateDiagnostics', 'state_diagnostics')):
            namespace['Simulation' + suffix] = importlib.import_module(
                'research.core.simulation.' + part).Simulation
        contracts = importlib.import_module('common.trade_strat.contracts')
        namespace.update(usesTargetExposure=contracts.usesTargetExposure,
                         getConfiguredStrategyName=contracts.getConfiguredStrategyName)
    exec(compile(ast.Module(body = [node], type_ignores = []), str(path), 'exec'), namespace)
    return namespace[name]


class SimulationInputTests(unittest.TestCase):
    def testRenamedGpuInputsFollowRegisteredContracts(self):
        from dataclasses import replace
        from research.core.simulation.gpu.strategy_registry import load_registry
        registry = load_registry(_PROJECT)
        for original in ('target', 'sma'):
            spec = replace(registry.resolve(original), name='renamed_' + original)
            registry.register(spec)
            source = self.example()
            source['device'] = 'GPU'
            tc = source['tradeConfigurations']['PASSIVE']
            tc.update(strategyType=spec.name, strategyParams={'scale': .5})
            if spec.input_kind == 'kline_window':
                tc['strategyParams']['nSamples'] = 7
            else:
                tc['gpuInputs'] = dict(symbol='BTCUSDT', analysis='values.npy', timestamps='times.npy')
            with self.subTest(strategy=spec.name), \
                 mock.patch('research.core.simulation.gpu.strategy_registry.load_registry', return_value=registry), \
                 mock.patch('research.core.cli.gpu_jobs.safe_path', return_value=_PROJECT / 'values.npy'):
                normalized = validate(source)['tradeConfigurations']['PASSIVE']
                self.assertEqual(normalized['strategyType'], spec.name)
                self.assertEqual(normalized['strategyParams'], tc['strategyParams'])
                if spec.input_kind == 'kline_window':
                    tc['strategyParams']['nSamples'] = True
                    with self.assertRaisesRegex(ValueError, 'nSamples'):
                        validate(source)
                else:
                    del tc['gpuInputs']
                    with self.assertRaisesRegex(ValueError, 'gpuInputs'):
                        validate(source)

    def testPromptReadsStrategyDefaultsFromProjectConfiguration(self):
        from common.trade_strat.teffunctions import TEFFUNCTIONS_DESCRIPTORS
        configured = self.example()
        tc = configured['tradeConfigurations']['PASSIVE']
        tc['teff_functionType'] = 'MMACDDEFAULT'
        tc['teff_functionParams'] = [entry['defaultValue'] for entry in TEFFUNCTIONS_DESCRIPTORS['MMACDDEFAULT']]
        configured['tradeConfigurations']['RENAMED_CONFIG'] = configured['tradeConfigurations'].pop('PASSIVE')
        configured['currencyAnalysisConfigurations']['RENAMED_ANALYSIS'] = configured['currencyAnalysisConfigurations'].pop('SMA20')
        position = configured['positions'].pop('BTCUSDT')
        position.update(tradeConfigurationCode='RENAMED_CONFIG', currencyAnalysisConfigurationCode='RENAMED_ANALYSIS')
        configured['positions']['ETHUSDT'] = position
        async def ask(label):
            if label.startswith('Simulation start'):
                return '2026-01-01T00:00:00Z'
            if label.startswith('Simulation end'):
                return '2026-01-02T00:00:00Z'
            return ''
        with mock.patch('research.core.cli.simulation_input.json.load', return_value=configured):
            result = validate(asyncio.run(prompt(ask)))
        self.assertEqual(set(result['positions']), {'ETHUSDT'})
        self.assertEqual(set(result['currencyAnalysisConfigurations']), {'RENAMED_ANALYSIS'})
        normalized = result['tradeConfigurations']['RENAMED_CONFIG']
        self.assertEqual(normalized['teff_functionType'], tc['teff_functionType'])
        self.assertEqual(normalized['teff_functionParams'], tuple(tc['teff_functionParams']))

    def testPromptDefaultFileFailuresReturnInputErrorsBeforeQuestions(self):
        ask = mock.AsyncMock()
        with mock.patch.object(Path, 'open', side_effect=FileNotFoundError('private-path')), \
             self.assertRaisesRegex(ValueError, 'simulation prompt defaults.*example.json') as error:
            asyncio.run(prompt(ask))
        self.assertNotIn('private-path', str(error.exception))
        invalidTemplates = [None, {}, {'positions': []}]
        missingLink = self.example()
        missingLink['positions']['BTCUSDT']['tradeConfigurationCode'] = 'MISSING'
        invalidTemplates.append(missingLink)
        emptyPositions = self.example()
        emptyPositions['positions'] = {}
        invalidTemplates.append(emptyPositions)
        invalidAsset = self.example()
        invalidAsset['assets']['USDT'] = None
        invalidTemplates.append(invalidAsset)
        for template in invalidTemplates:
            with self.subTest(template=template), \
                 mock.patch('research.core.cli.simulation_input.json.load', return_value=template), \
                 self.assertRaisesRegex(ValueError, 'simulation prompt defaults.*invalid template format'):
                asyncio.run(prompt(ask))
        with mock.patch('research.core.cli.simulation_input.json.load',
                        side_effect=json.JSONDecodeError('private-value', 'bad', 0)), \
             self.assertRaisesRegex(ValueError, 'simulation prompt defaults') as error:
            asyncio.run(prompt(ask))
        self.assertNotIn('private-value', str(error.exception))
        ask.assert_not_awaited()

    def testPublicGpuStrategiesKeepCpuBoundaryAndRequireExplicitTargetFiles(self):
        for strategy in ('target', 'sma'):
            source = self.example()
            tc = source['tradeConfigurations']['PASSIVE']
            tc.update(strategyType=strategy, strategyParams={'scale': .5})
            if strategy == 'sma':
                tc['strategyParams']['nSamples'] = 7
            else:
                tc['gpuInputs'] = dict(symbol='BTCUSDT', analysis='recorded.npy', timestamps='minutes.npy')
            with self.subTest(strategy=strategy), self.assertRaises(ValueError):
                validate(source)  # GPU-only registrations do not alter CPU/Live loading.
            source['device'] = 'GPU'
            with mock.patch('research.core.cli.gpu_jobs.safe_path', return_value=_PROJECT / 'recorded.npy'):
                self.assertEqual(validate(source)['tradeConfigurations']['PASSIVE']['strategyParams'], tc['strategyParams'])
                if strategy == 'target':
                    tc['gpuInputs']['symbol'] = 'ETHUSDT'
                    with self.assertRaisesRegex(ValueError, 'symbol'):
                        validate(source)
                    del tc['gpuInputs']
                    with self.assertRaisesRegex(ValueError, 'gpuInputs'):
                        validate(source)
                else:
                    tc['strategyParams']['nSamples'] = 1
                    with self.assertRaisesRegex(ValueError, 'nSamples'):
                        validate(source)

    def testPartialLimitFillsIsOptionalBoolean(self):
        source = self.example()
        baseline = validate(source)
        self.assertNotIn('partialLimitFills', baseline)
        source['partialLimitFills'] = False
        self.assertEqual(validate(source), baseline)
        source['partialLimitFills'] = True
        self.assertIs(validate(source)['partialLimitFills'], True)
        for value in (0, 1, None, 'true', .01):
            source['partialLimitFills'] = value
            with self.subTest(value = value), self.assertRaisesRegex(ValueError, 'partialLimitFills'):
                validate(source)
            manager = self.manager()
            response = manager._SimulationManager__far_addSimulation('MAIN',1,**dict(baseline,partialLimitFills=value))
            self.assertFalse(response['result'])
            self.assertEqual(manager._SimulationManager__simulations,{})
            manager.ipcA.sendFAR.assert_not_called()

    def testGpuPrecisionSelectionUsesOneFieldAndPreservesCpuDefault(self):
        source = self.example()
        self.assertNotIn('precision',validate(source))
        source['device']='GPU'
        self.assertEqual(validate(source)['precision'],64)
        for value,bits in ((32,32),('FP32',32),(64,64),('FP64',64)):
            source['precision']=value
            with self.subTest(precision=value):
                self.assertEqual(validate(source)['precision'],bits)
        for value in (4,8,16,'FP16','FP4','FP8',True,16.0,'mixed'):
            source['precision']=value
            with self.subTest(precision=value),self.assertRaises(ValueError):
                validate(source)
        source['device']='CPU'
        source['precision']=32
        with self.assertRaisesRegex(ValueError,'GPU'):
            validate(source)

    def testInferencePrecisionDefaultsToFP32IndependentlyAndRejectsFP64(self):
        for device in ('CPU','GPU'):
            source = self.example()
            source['device'] = device
            if device=='GPU':source['precision']=64
            self.assertEqual(validate(source)['inferencePrecision'],32)
            for value,bits in ((8,8),('FP8',8),(16,16),('FP16',16),(32,32),('FP32',32)):
                source['inferencePrecision']=value
                if device=='CPU' and bits==8:
                    with self.assertRaisesRegex(ValueError,'CPU FP8'):
                        validate(source)
                else:
                    self.assertEqual(validate(source)['inferencePrecision'],bits)
            for value in (64,'FP64',4,True,16.0,'mixed'):
                source['inferencePrecision']=value
                with self.subTest(device=device,value=value),self.assertRaisesRegex(ValueError,'inferencePrecision'):
                    validate(source)

    def testGPUPrecisionGroupsCapAnalysisAndKeepCPUEngineUnchanged(self):
        source=self.example()
        source.update(device='GPU',enginePrecision=32,analysisPrecision=16,strategyParameterPrecision=16)
        selected=validate(source)
        self.assertEqual((selected['enginePrecision'],selected['analysisPrecision'],selected['inferencePrecision']),(32,32,32))
        source.update(enginePrecision=32,analysisPrecision=64,inferencePrecision=16)
        with self.assertWarnsRegex(UserWarning,'analysisPrecision'):
            selected=validate(source)
        self.assertEqual((selected['enginePrecision'],selected['analysisPrecision'],selected['inferencePrecision']),(32,32,16))
        source=self.example()
        source['analysisPrecision']=32
        with self.assertRaisesRegex(ValueError,'CPU'):
            validate(source)

    def testStrategyParameterSelectionIsIndependentAndRejectedForCPU(self):
        source=self.example()
        source.update(device='GPU',enginePrecision=64,analysisPrecision=32,strategyParameterPrecision=16)
        selected=validate(source)
        self.assertEqual(selected['strategyParameterPrecision'],16)
        self.assertEqual(selected['analysisPrecision'],32)
        source.update(enginePrecision=32,strategyParameterPrecision=64)
        with self.assertWarnsRegex(UserWarning,'strategyParameterPrecision'):
            self.assertEqual(validate(source)['strategyParameterPrecision'],32)
        source=self.example()
        source['strategyParameterPrecision']=16
        with self.assertRaisesRegex(ValueError,'CPU'):
            validate(source)

    def testCombinedConfigurationRoundtripWithInactiveInterval(self):
        from research.core.cli.simulation_input import _MASTERS
        source = self.example()
        cac = source['currencyAnalysisConfigurations']['SMA20']
        cac['0'].update({master + '_Master': False for master in _MASTERS})
        cac['combined'] = {'TREND_0': {'analysisType': 'TREND', 'minInterval': 5,
                           'dependencies': [{'source': 'raw', 'target': 'kline', 'referenceLength': 2}]},
                           'NNA_0': {'analysisType': 'NNA', 'nnCode': 'MODEL'}}
        result = validate(source)
        self.assertEqual(result['currencyAnalysisConfigurations']['SMA20'], {0: cac['0'], 'combined': cac['combined']})
        reloaded = self.example()
        reloaded['currencyAnalysisConfigurations'] = json.loads(json.dumps(result['currencyAnalysisConfigurations']))
        self.assertEqual(validate(reloaded)['currencyAnalysisConfigurations'], result['currencyAnalysisConfigurations'])
        del cac['0']
        with self.assertRaises(ValueError):
            validate(source)

    def example(self):
        return json.loads((_PROJECT / 'scripts/research/simulation/example.json').read_text(encoding = 'utf-8'))

    def testExampleNormalizesFreshWorkerTypes(self):
        source = self.example()
        before = copy.deepcopy(source)
        result = validate(source)
        self.assertEqual(source, before)
        self.assertEqual(result['simulationRange'], (1767225600, 1767312000))
        self.assertIn(0, result['currencyAnalysisConfigurations']['SMA20'])
        self.assertEqual(result['assets']['USDT']['_positionSymbols'], {'BTCUSDT'})
        self.assertEqual(result['positions']['BTCUSDT']['dataRanges']['kline'], [(1767139200, 1767312000)])
        self.assertEqual(result['tradeConfigurations']['PASSIVE']['teff_functionParams'], (0, 1, 1, 0, 1, 1))
        self.assertEqual(result['positions']['BTCUSDT']['maxAllocatedBalance'], float('inf'))

    def invalid(self, mutate, field):
        data = self.example()
        mutate(data)
        with self.assertRaisesRegex(ValueError, field):
            validate(data)

    def testRangeAndBooleanTypes(self):
        for value in ([10, 10], [True, 20], [0, float('nan')], [0, 10 ** 1000], ['2026-01-01T00:00:00', 20]):
            with self.subTest(valueType = type(value[0]).__name__):
                self.invalid(lambda data: data.update(simulationRange = value), 'simulationRange')
        self.invalid(lambda data: data.update(analysisExport = True), 'analysisExport')

    def testUnsafePathsAndUnexpectedFieldsAreValueFree(self):
        for code in ('../private-secret', 'C:\\private-secret', 'CON', 'private/secret', 'secret\nvalue'):
            data = self.example()
            data['simulationCode'] = code
            with self.assertRaises(ValueError) as error:
                validate(data)
            self.assertNotIn(code, str(error.exception))
        self.invalid(lambda data: data.update(private_secret = 'secret-value'), 'unsupported fields')

    def testNestedReferencesAndTypes(self):
        self.invalid(lambda data: data['positions']['BTCUSDT'].update(quoteAsset = 'MISSING'), 'quoteAsset')
        self.invalid(lambda data: data['positions']['BTCUSDT'].update(tradeConfigurationCode = []), 'tradeConfigurationCode')
        self.invalid(lambda data: data['positions']['BTCUSDT']['precisions'].update(price = True), 'precisions')
        self.invalid(lambda data: data['positions']['BTCUSDT'].update(leverage = 2), 'leverage/isolated')
        self.invalid(lambda data: data['assets']['USDT'].update(_positionSymbols_crossed = ['BTCUSDT']), '_positionSymbols_crossed')
        self.invalid(lambda data: data['currencyAnalysisConfigurations']['SMA20'].update({'99': {}}), 'interval')
        self.invalid(lambda data: data['currencyAnalysisConfigurations']['SMA20']['0'].update(SMA_Master = 'secret'), 'SMA_Master')
        self.invalid(lambda data: data['positions']['BTCUSDT']['dataRanges'].update(kline = [[30, 40], [10, 20]]), 'dataRanges')
        self.invalid(lambda data: data['positions']['BTCUSDT'].update(dataRanges = dict.fromkeys(('kline', 'depth', 'aggTrade', 'metric'))), 'dataRanges')

    def testTEFRegistryDescriptorSupportsRegisteredCustomParameterTypes(self):
        registry = types.SimpleNamespace(TEFFUNCTIONS_DESCRIPTORS = {
            'CUSTOM': [{'isAcceptable': lambda value: value == 'typed-option'}]})
        data = self.example()
        data['tradeConfigurations']['PASSIVE'].update(teff_functionType = 'CUSTOM', teff_functionParams = ['typed-option'])
        with mock.patch('research.core.cli.simulation_input.importlib.import_module', return_value = registry):
            self.assertEqual(validate(data)['tradeConfigurations']['PASSIVE']['teff_functionParams'], ('typed-option',))
        self.invalid(lambda data: data['tradeConfigurations']['PASSIVE'].update(teff_functionParams = [0]), 'teff_functionParams')

    def strategyExample(self):
        data = self.example()
        tc = data['tradeConfigurations']['PASSIVE']
        del tc['teff_functionType'], tc['teff_functionParams']
        tc.update(strategyType = 'CUSTOM', strategyParams = {'weights': [1, 2], 'nested': {'enabled': True}})
        return data

    def testNamedStrategyRequiresNoTEFFieldsAndCopiesNestedSettings(self):
        data = self.strategyExample()
        with mock.patch('common.trade_strat.strategy_loader.getStrategy') as getStrategy:
            result = validate(data)
        getStrategy.assert_called_once_with('CUSTOM')
        tc = result['tradeConfigurations']['PASSIVE']
        self.assertEqual(tc['strategyType'], 'CUSTOM')
        self.assertNotIn('teff_functionType', tc)
        data['tradeConfigurations']['PASSIVE']['strategyParams']['weights'][0] = 999
        self.assertEqual(tc['strategyParams']['weights'], [1, 2])

    def testNamedStrategyInvalidNamesParametersAndCommonFieldsAreRejected(self):
        for name in ('../private-secret', '', 1, 'CUSTOM-WRONG', 'CON'):
            data = self.strategyExample()
            data['tradeConfigurations']['PASSIVE']['strategyType'] = name
            with self.assertRaisesRegex(ValueError, 'strategyType') as error:
                validate(data)
            self.assertNotIn('private-secret', str(error.exception))
        data = self.strategyExample()
        with mock.patch('common.trade_strat.strategy_loader.getStrategy', side_effect = ValueError('private-secret')):
            with self.assertRaisesRegex(ValueError, 'strategyType') as error:
                validate(data)
        self.assertNotIn('private-secret', str(error.exception))
        with mock.patch('common.trade_strat.strategy_loader.getStrategy'):
            for params in (None, [], {'value': float('nan')}, {'value': object()}):
                data = self.strategyExample()
                data['tradeConfigurations']['PASSIVE']['strategyParams'] = params
                with self.assertRaises(ValueError):
                    validate(data)
            data = self.strategyExample()
            del data['tradeConfigurations']['PASSIVE']['leverage']
            with self.assertRaisesRegex(ValueError, 'required'):
                validate(data)

    def testLiveAndResearchTradeConfigurationGettersRetainBothStrategyFormats(self):
        from common.trade_strat.configuration import copyStrategySettings
        from common.trade_strat.strategy import TradingStrategy
        class HandlerStrategy(TradingStrategy):
            def evaluate(self, context, configuration, state):
                return ()
        strategy = HandlerStrategy()
        legacy = validate(self.example())['tradeConfigurations']['PASSIVE']
        custom = self.strategyExample()['tradeConfigurations']['PASSIVE']
        for program in ('live', 'research'):
            configurationType = loadNode('src/' + program + '/core/trading/trade_configurations.py',
                                          'TradeConfigurations', copyStrategySettings = copyStrategySettings)
            worker = configurationType.__new__(configurationType)
            worker._TradeConfigurations__configurations = {'LEGACY': legacy, 'CUSTOM': custom}
            with self.subTest(program = program):
                self.assertEqual(worker.getConfiguration('LEGACY')['teff_functionParams'], (0, 1, 1, 0, 1, 1))
                with mock.patch('common.trade_strat.strategy_loader.getStrategy', return_value=strategy):
                    result = worker.getConfiguration('CUSTOM')
                self.assertEqual(result['strategyType'], 'CUSTOM')
                result['strategyParams']['weights'][0] = 999
                self.assertEqual(custom['strategyParams']['weights'], [1, 2])
                self.assertIsNone(worker.getConfiguration('MISSING'))
        with mock.patch('common.trade_strat.strategy_loader.getStrategy', return_value=strategy):
            for params in ({'value': float('inf')}, {'value': object()}, {object(): 1}):
                with self.assertRaises(ValueError):
                    copyStrategySettings(dict(custom, strategyParams = params))

    def testPromptSelectsNamedStrategyWithoutAskingTEFParameters(self):
        labels = []
        async def ask(label):
            labels.append(label)
            if label.startswith('Simulation start'):
                return '2026-01-01T00:00:00Z'
            if label.startswith('Simulation end'):
                return '2026-01-02T00:00:00Z'
            if label.startswith('tradeConfigurations strategyType'):
                return 'CUSTOM'
            if label.startswith('tradeConfigurations strategyParams'):
                return '{"threshold": 0.25}'
            return ''
        with mock.patch('common.trade_strat.strategy_loader.getStrategy'):
            result = validate(asyncio.run(prompt(ask)))
        tc = result['tradeConfigurations']['PASSIVE']
        self.assertEqual(tc['strategyParams'], {'threshold': .25})
        self.assertFalse(any('teff_function' in label for label in labels))

    def testPromptCollectsIndividualFieldsAndDerivesInternalFields(self):
        labels = []
        async def ask(label):
            labels.append(label)
            if label.startswith('Simulation start'):
                return '2026-01-01T00:00:00Z'
            if label.startswith('Simulation end'):
                return '2026-01-02T00:00:00Z'
            return ''
        result = validate(asyncio.run(prompt(ask)))
        self.assertIsNone(result['simulationCode'])
        self.assertEqual(result['assets']['USDT']['_positionSymbols_isolated'], {'BTCUSDT'})
        self.assertTrue(any(label.startswith('positions precisions price') for label in labels))
        self.assertTrue(any(label.startswith('tradeConfigurations leverage') for label in labels))
        self.assertFalse(any('_positionSymbols' in label for label in labels))
        inference=next(label for label in labels if label.startswith('Neural-network inference'))
        self.assertNotIn('FP8',inference)

    def testGPUInteractivePrecisionAsksFourIndependentGroups(self):
        labels=[]
        async def ask(label):
            labels.append(label)
            if label.startswith('Simulation start'):return '2026-01-01T00:00:00Z'
            if label.startswith('Simulation end'):return '2026-01-02T00:00:00Z'
            if label.startswith('Simulation device'):return 'GPU'
            if label.startswith('GPU engine precision'):return 'FP32'
            if label.startswith('GPU indicator precision'):return 'FP32'
            if label.startswith('GPU strategy parameter precision'):return 'FP32'
            if label.startswith('Neural-network inference precision'):return 'FP16'
            return ''
        result=validate(asyncio.run(prompt(ask)))
        self.assertEqual((result['enginePrecision'],result['analysisPrecision'],result['strategyParameterPrecision'],result['inferencePrecision']),(32,32,32,16))
        questions=[label for label in labels if label.startswith(('GPU engine precision','GPU indicator precision','GPU strategy parameter precision','Neural-network inference precision'))]
        self.assertEqual(len(questions),4)
        self.assertNotIn('FP16',next(label for label in questions if label.startswith('GPU indicator precision')))
        self.assertFalse(any(label.startswith('GPU precision ') for label in labels))

    def testPromptDoesNotExposeBadJSONOrSwallowCancellation(self):
        async def bad(label):
            if label.startswith('considerSlippage'):
                return '{private-secret'
            return ''
        with self.assertRaisesRegex(ValueError, 'considerSlippage') as error:
            asyncio.run(prompt(bad))
        self.assertNotIn('private-secret', str(error.exception))
        class Cancelled(Exception):
            pass
        async def cancel(label):
            raise Cancelled()
        with self.assertRaises(Cancelled):
            asyncio.run(prompt(cancel))

    def manager(self, activation = (False, False), counts = (0, 0)):
        managerClass = loadNode('src/research/core/simulation/simulation_manager.py', 'SimulationManager', time = time,
                                analyzers = types.SimpleNamespace(constructCurrencyAnalysisParamsFromCurrencyAnalysisConfiguration =
                                                                  lambda config: ({'SMA_0': {}}, {})))
        manager = managerClass.__new__(managerClass)
        manager.ipcA = mock.Mock()
        manager.ipcA.requesterMatches.side_effect = lambda requester, *args, **kwargs: requester == 'research-gui/GUI'
        manager._SimulationManager__simulations = {}
        manager._SimulationManager__simulators = [
            {'processName': f'SIMULATOR{index}', 'allocated_simulationCodes': {f'old{item}' for item in range(count)}}
            for index, count in enumerate(counts)]
        manager._SimulationManager__simulators_central = {'simulatorActivation': dict(enumerate(activation))}
        return manager

    def testDeviceFlowsThroughManagerAndSimulator(self):
        from collections import deque
        for requested,selectedPrecision,partial in ((None,None,None), ('CPU',None,False), ('GPU',None,None),
                ('GPU','FP32',None), ('CPU',None,True), ('GPU',None,True)):
            with self.subTest(device=requested,precision=selectedPrecision,partial=partial):
                source = self.example()
                if requested is not None:
                    source['device'] = requested
                if selectedPrecision is not None:
                    source['precision'] = selectedPrecision
                if partial is not None:
                    source['partialLimitFills'] = partial
                params = validate(source)
                manager = self.manager()
                response = manager._SimulationManager__far_addSimulation('MAIN', 1, **params)
                self.assertTrue(response['result'])
                call = next(call for call in manager.ipcA.sendFAR.call_args_list
                            if call.kwargs['functionID'] == 'addSimulation')
                forwarded = call.kwargs['functionParams']
                if partial:
                    self.assertIs(forwarded['partialLimitFills'],True)
                    self.assertIs(manager._SimulationManager__simulations[source['simulationCode']]['partialLimitFills'],True)
                else:
                    self.assertNotIn('partialLimitFills',forwarded)
                self.assertEqual(forwarded['device'], requested or 'CPU')
                self.assertEqual(forwarded['inferencePrecision'],32)
                if requested == 'GPU':
                    self.assertEqual(forwarded['precision'],32 if selectedPrecision is not None else 64)
                    self.assertEqual(forwarded['strategyParameterPrecision'],params['strategyParameterPrecision'])
                factory = mock.Mock()
                simulatorClass = loadNode('src/research/core/simulation/simulator.py', 'Simulator',
                    simulation=types.SimpleNamespace(Simulation=factory))
                simulator = simulatorClass.__new__(simulatorClass)
                simulator.path_project = str(_PROJECT)
                simulator.simulatorIndex = 0
                simulator.ipcA = mock.Mock()
                simulator._Simulator__simulations = {}
                simulator._Simulator__simulations_handlingQueue = deque()
                simulator._Simulator__far_addSimulation('SIMULATIONMANAGER', **forwarded)
                self.assertEqual(factory.call_args.kwargs['device'], requested or 'CPU')
                self.assertEqual(factory.call_args.kwargs['inferencePrecision'],32)
                if partial:
                    self.assertIs(factory.call_args.kwargs['partialLimitFills'],True)
                else:
                    self.assertNotIn('partialLimitFills',factory.call_args.kwargs)
                if requested == 'GPU':
                    self.assertEqual(factory.call_args.kwargs['precision'],32 if selectedPrecision is not None else 64)
                    self.assertEqual(factory.call_args.kwargs['strategyParameterPrecision'],params['strategyParameterPrecision'])
                factory.reset_mock()
                for value in ('false',0,1,None):
                    with self.assertRaisesRegex(ValueError,'partialLimitFills'):
                        simulator._Simulator__far_addSimulation('SIMULATIONMANAGER',**dict(forwarded,partialLimitFills=value))
                factory.assert_not_called()
        source = self.example()
        source['device'] = 'INVALID'
        with self.assertRaises(ValueError):
            validate(source)

    def testRequesterBoundaryAndNoSimulator(self):
        manager = self.manager()
        handler = manager._SimulationManager__far_addSimulation
        params = validate(self.example())
        for requester in ('research-core/MAIN', 'live-core/MAIN', 'live-gui/GUI', 'MAIN/other'):
            self.assertIsNone(handler(requester, 1, **params))
        manager.ipcA.sendFAR.assert_not_called()
        manager = self.manager((), ())
        response = manager._SimulationManager__far_addSimulation('MAIN', 1, **params)
        self.assertFalse(response['result'])
        self.assertIn('No simulator', response['message'])
        self.assertEqual(manager._SimulationManager__simulations, {})

    def testMainAllOffQueuesAllOnStartsAndMixedPrefersActive(self):
        for activation, counts, expected in (((False, False), (0, 1), 0),
                                             ((True, True), (1, 0), 1),
                                             ((False, True), (0, 3), 1),
                                             ((True, True, True), (2, 1, 0), 2)):
            with self.subTest(activation = activation):
                manager = self.manager(activation, counts)
                response = manager._SimulationManager__far_addSimulation('MAIN', 1, **validate(self.example()))
                self.assertTrue(response['result'])
                self.assertEqual(response['simulator'], f'SIMULATOR{expected}')
                self.assertEqual(response['active'], activation[expected])
                self.assertEqual(response['simulationCode'], 'example_sma_utc')
                self.assertEqual(manager._SimulationManager__simulators_central['simulatorActivation'], dict(enumerate(activation)))
                simulatorCalls = [call for call in manager.ipcA.sendFAR.call_args_list if call.kwargs['functionID'] == 'addSimulation']
                self.assertEqual(simulatorCalls[0].kwargs['targetProcess'], f'SIMULATOR{expected}')
                duplicate = manager._SimulationManager__far_addSimulation('MAIN', 2, **validate(self.example()))
                self.assertFalse(duplicate['result'])

    def testGuiKeepsExistingAllocationAndRangeChecks(self):
        manager = self.manager((False, True), (0, 3))
        params = validate(self.example())
        response = manager._SimulationManager__far_addSimulation('research-gui/GUI', 1, **params)
        self.assertTrue(response['result'])
        self.assertNotIn('active', response)
        self.assertEqual(manager._SimulationManager__simulations['example_sma_utc']['_allocatedSimulator'], 0)
        params.update(simulationCode = 'invalid_range', simulationRange = (10, 0))
        self.assertFalse(manager._SimulationManager__far_addSimulation('MAIN', 1, **params)['result'])

    def testMainAnalysisValidationRejectsBeforeQueueWithoutRawValues(self):
        for output, exception in ((({}, {}), None), (({'SMA_0': {}}, {'private-secret': ['secret-value']}), None),
                                  (None, KeyError('secret-value'))):
            with self.subTest(constructorError = exception is not None):
                manager = self.manager()
                constructor = mock.Mock(return_value = output, side_effect = exception)
                methodGlobals = manager._SimulationManager__addSimulation.__func__.__globals__
                methodGlobals['analyzers'] = types.SimpleNamespace(constructCurrencyAnalysisParamsFromCurrencyAnalysisConfiguration = constructor)
                response = manager._SimulationManager__far_addSimulation('MAIN', 1, **validate(self.example()))
                self.assertFalse(response['result'])
                self.assertEqual(response['responseOn'], 'ADDREQUEST')
                self.assertEqual(response['reason'], 'INVALID_ANALYSIS')
                self.assertNotIn('secret', response['message'])
                self.assertEqual(manager._SimulationManager__simulations, {})
                manager.ipcA.sendFAR.assert_not_called()
                self.assertTrue(all(not item['allocated_simulationCodes'] for item in manager._SimulationManager__simulators))
                # Existing GUI behavior does not invoke this new MAIN-only check.
                constructor.reset_mock()
                self.assertTrue(manager._SimulationManager__far_addSimulation('research-gui/GUI', 1, **validate(self.example()))['result'])
                constructor.assert_not_called()

        manager = self.manager((), ())
        methodGlobals = manager._SimulationManager__addSimulation.__func__.__globals__
        constructor = mock.Mock(side_effect = AssertionError('must not validate without a worker'))
        methodGlobals['analyzers'] = types.SimpleNamespace(constructCurrencyAnalysisParamsFromCurrencyAnalysisConfiguration = constructor)
        response = manager._SimulationManager__far_addSimulation('MAIN', 1, **validate(self.example()))
        self.assertIn('No simulator', response['message'])
        constructor.assert_not_called()

    def testExampleActualIndicatorConstructorsAndWorkerStartReachFakeFetch(self):
        # Execute unchanged production constructors/class, omitting their GUI/torch
        # module imports. IPC, aggregation and clock dependencies stay in memory.
        analyses = {}
        analysisDir = _PROJECT / 'sys/data/common/market-analysis'
        for path in analysisDir.glob('*/analysis.py'):
            if path.parent.name == 'template':
                continue
            tree = ast.parse(path.read_text(encoding = 'utf-8'))
            constants = {}
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id in ('ANALYSIS_CODE', 'NMAXLINES'):
                            constants[target.id] = ast.literal_eval(node.value)
            constructor = loadNode(str(path.relative_to(_PROJECT)), 'construct_analysis_parameters',
                                   defaultdict = defaultdict, AC = constants['ANALYSIS_CODE'], **constants)
            analyses[constants['ANALYSIS_CODE']] = {'FN_CONSTRUCT_AP': constructor}
        construct = loadNode('src/common/market_analysis/analyzers.py', 'constructCurrencyAnalysisParamsFromCurrencyAnalysisConfiguration',
                             defaultdict = defaultdict, ANALYSES = analyses)
        params = validate(self.example())
        analysisParams, invalid = construct(params['currencyAnalysisConfigurations']['SMA20'][0])
        self.assertFalse(invalid)
        self.assertEqual(analysisParams['SMA_0']['nSamples'], 20)
        aux = types.SimpleNamespace(getNextIntervalTickTimestamp = lambda intervalID, timestamp, nTicks: timestamp // 60 * 60 + nTicks * 60,
                                    formatInvalidLinesReportToString = lambda **kwargs: '')
        workerClass = loadNode('src/research/core/simulation/simulation.py', 'Simulation',
                               auxiliaries = aux, KLINTERVAL = 0, _FETCHCHUNKSIZE = 60, deque = deque,
                               analyzers = types.SimpleNamespace(constructCurrencyAnalysisParamsFromCurrencyAnalysisConfiguration = construct,
                                                                 ANALYSIS_GENERATIONORDER = tuple(analyses)),
                               aggregators = mock.Mock(), trade_control_tracker = mock.Mock(),
                               termcolor = types.SimpleNamespace(colored = lambda text, *args: text))
        ipc = mock.Mock()
        ipc.sendFAR.side_effect = range(100)
        worker = workerClass(path_project = '.', simulatorIndex = 0, ipcA = ipc, creationTime = 0, **params)
        worker.start()
        fetches = [call.kwargs for call in ipc.sendFAR.call_args_list if call.kwargs['functionID'] == 'fetchMarketData']
        self.assertTrue(fetches)
        self.assertEqual(fetches[0]['targetProcess'], 'DATAMANAGER')
        self.assertEqual(fetches[0]['functionParams']['symbol'], 'BTCUSDT')
        self.assertEqual(worker.getStatus(), 'PROCESSING')
