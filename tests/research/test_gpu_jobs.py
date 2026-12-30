"""CLI validation, lifecycle and small real CUDA jobs with memory-backed file IO."""
import asyncio
import io
from pathlib import Path
import queue
import threading
import unittest
from unittest import mock

from research.core.cli import gpu_jobs
from research.core.cli.commands import ResearchCommands


class AnalysisPrecisionNoticeTests(unittest.TestCase):
    def test_fp16_request_is_raised_before_job_capability_check(self):
        job = {'input': {'strategy': 'target', 'precision': 32, 'analysisPrecision': 16},
               'project': Path('.')}
        component, spec = mock.Mock(), mock.Mock()
        with mock.patch('research.core.simulation.gpu.precision.require_precision') as required, \
             mock.patch('research.core.simulation.gpu.strategy_precision.require_strategy_precision') as strategy_required, \
             mock.patch.object(gpu_jobs, '_resolve_strategies', return_value=(
                 {'BTC': 'target'}, {'BTC': spec}, {'BTC': component})), \
             mock.patch.object(gpu_jobs, '_bind_account_symbols'), \
             self.assertWarnsRegex(UserWarning, 'analysisPrecision.*FP16.*FP32'):
            gpu_jobs._require_job_precision(job, 'optimization')
        self.assertTrue(required.called)
        self.assertTrue(all(call.args[1] == 32 for call in required.call_args_list))
        strategy_required.assert_called_once_with(component, 32)
        self.assertEqual(job['_precisionGroups'].analysis, 32)

    def test_common_analysis_floor_keeps_strategy_and_inference_independent(self):
        from research.core.cli.commands import precision_selection
        from research.core.simulation.gpu.precision import resolve_precision_groups
        requested = dict(device='GPU', enginePrecision=64, analysisPrecision=16,
                         strategyParameterPrecision=16, inferencePrecision=16)
        groups = resolve_precision_groups('simulation', engine_precision=64, analysis_precision=16,
            strategy_parameter_precision=16, inference_precision=16)
        selected = precision_selection(requested, requested=requested, groups=groups)
        self.assertEqual(selected['requested']['analysisPrecision'], 16)
        self.assertEqual(selected['selected']['analysisPrecision'], 32)
        self.assertEqual(selected['selected']['strategyParameterPrecision'], 16)
        self.assertEqual(selected['selected']['inferencePrecision'], 16)
        self.assertTrue(any('FP16' in notice and 'FP32' in notice for notice in selected['adjustments']))


class GPUInputTests(unittest.TestCase):
    def test_window_input_callback_preserves_zero_nan_dtype_and_inplace_visibility(self):
        import torch
        from dataclasses import replace
        from research.core.simulation.gpu.strategy_registry import registry, StrategyRegistry
        from research.core.cli.gpu_market_mixed import SymbolBinding
        from research.core.optimization.parameter_optimizer import ParameterSpec
        spec = registry.resolve('sma')
        for dtype in (torch.float32, torch.float64):
            prices = torch.full((4, 4), 100., dtype=dtype)
            window = torch.tensor([float('nan'), 0., 100., 101.], dtype=dtype)
            expected = torch.tensor([[-1., 0.], [1., 1.], [1., 1.], [-1., 1.]], dtype=dtype)
            result = spec.input_transform(prices, window)
            self.assertEqual(result.dtype, dtype)
            self.assertTrue(torch.equal(result, expected))
            inplace = torch.stack((window, torch.zeros_like(window)), dim=-1)
            self.assertIs(spec.input_transform(prices, inplace[:, 0], output=inplace), inplace)
            self.assertTrue(torch.equal(inplace, expected))
        renamed = replace(spec, name='renamed_window', input_indicator='EMA', input_field='EMA')
        StrategyRegistry().register(renamed)
        binding = SymbolBinding(renamed.name, renamed, {}, {},
            (ParameterSpec('nSamples', 3, 7, decimals=0, kind='analysis'),))
        feature = binding.features({'nSamples': 5}, 2)[0]
        self.assertEqual((feature.analysis, feature.field, dict(feature.parameters)),
                         ('EMA', 'EMA', {'nSamples': 5}))
        with self.assertRaisesRegex(ValueError, 'trusted transform'):
            StrategyRegistry().register(replace(renamed, input_transform=None))

    def test_array_loading_rebases_only_relative_time_columns_before_fp32_conversion(self):
        import numpy as np
        import torch
        from types import SimpleNamespace
        from research.core.simulation.gpu.strategy_registry import FeatureSpec, StrategySpec
        from research.core.simulation.gpu.engine import SymbolConfig
        strategy = SimpleNamespace(relative_time_feature_indices=(0,), protected_feature_indices=(), feature_count=2)
        spec = StrategySpec('relative_fixture', lambda project: strategy, (),
                            (FeatureSpec('clock', 0, 'timestamp', 0), FeatureSpec('ordinary', 0, 'external', 'ordinary')),
                            export_columns=('clock', 'ordinary'))
        start = 1767225600
        controls = np.array([[start, 1.25], [start + 60, -2.5], [start + 120, 3.75]], dtype=np.float64)
        prices = np.ones((3, 4), dtype=np.float64)
        original_device = torch.device
        for exported in (False, True):
            paths = {'exports': [(Path('rows.npy'), Path('descriptor.json'))]} if exported else {
                'prices': Path('prices.npy'), 'analysis': Path('controls.npy')}
            job = {'input': {'strategy': spec.name, 'symbols': {'BTCUSDT': {}}, 'precision': 32},
                   'kind': 'simulation', 'project': '.', 'paths': paths, 'configs': [SymbolConfig(symbol='BTCUSDT')],
                   '_strategySpec': spec, '_strategy': strategy}
            raw = np.column_stack((np.arange(start, start + 180, 60), prices, controls))
            descriptor = {'symbol': 'BTCUSDT', 'indexIdentifier': dict(zip(
                ('OPENTIME', 'KLINE_OPENPRICE', 'KLINE_HIGHPRICE', 'KLINE_LOWPRICE', 'KLINE_CLOSEPRICE',
                 'clock', 'ordinary'), range(7)))}
            originals = controls.copy(), raw.copy()
            def load(path, **kwargs):
                return raw if exported else prices if str(path) == 'prices.npy' else controls
            with self.subTest(exported=exported), \
                 mock.patch('torch.device', side_effect=lambda value: original_device('cpu' if value == 'cuda' else value)), \
                 mock.patch.object(gpu_jobs, '_available_gpu_bytes', return_value=2**30), \
                 mock.patch.object(gpu_jobs, 'read_json', return_value=descriptor), \
                 mock.patch('numpy.load', side_effect=load):
                _, analysis, _, _ = gpu_jobs._load_arrays(job)
                self.assertEqual(analysis.dtype, torch.float32)
                self.assertEqual(analysis[0, :, 0].tolist(), [0., 60., 120.])
                self.assertEqual(analysis[0, :, 1].tolist(), [1.25, -2.5, 3.75])
                np.testing.assert_array_equal(controls, originals[0])
                np.testing.assert_array_equal(raw, originals[1])

    def test_input_contracts_apply_to_renamed_strategies_and_replay_parameters(self):
        from copy import deepcopy
        from dataclasses import replace
        from research.core.simulation.gpu.strategy_registry import load_registry
        from research.core.simulation.gpu_replay import _pack_strategy_parameters
        project = Path(__file__).resolve().parents[2]
        registry = load_registry(project)
        for original in ('target', 'sma'):
            spec = replace(registry.resolve(original), name='renamed_' + original)
            registry.register(spec)
            window = spec.input_kind == 'kline_window'
            data = {'strategy': spec.name, 'symbols': {'BTCUSDT': {}}, 'parameters': [[.5]],
                    'data': {'prices': 'prices.npy', 'kline' if window else 'analysis': 'inputs.npy'}}
            if window:
                data['analysisParameters'] = {'nSamples': 7}
            with self.subTest(strategy=spec.name), \
                 mock.patch('research.core.simulation.gpu.strategy_registry.load_registry', return_value=registry), \
                 mock.patch.object(gpu_jobs, 'safe_path', side_effect=lambda root, name, suffix: Path(root) / name), \
                 mock.patch.object(gpu_jobs, 'read_json', side_effect=lambda path: deepcopy(data)):
                job = gpu_jobs.prepare(project, 'renamed.json', 'simulation')
                self.assertEqual(set(job['paths']), {'prices', 'kline' if window else 'analysis'})
                parameters = {'scale': .5, **({'nSamples': 7} if window else {})}
                self.assertEqual(_pack_strategy_parameters(spec,
                    {'strategyType': spec.name, 'strategyParams': parameters}), (.5,))
                if window:
                    data['analysisParameters']['nSamples'] = 1
                    with self.assertRaisesRegex(ValueError, 'nSamples'):
                        gpu_jobs.prepare(project, 'renamed.json', 'simulation')
                    parameters['nSamples'] = 1
                    with self.assertRaisesRegex(ValueError, 'nSamples'):
                        _pack_strategy_parameters(spec, {'strategyType': spec.name, 'strategyParams': parameters})

    def test_mixed_input_bindings_follow_declarations_instead_of_names(self):
        from dataclasses import replace
        from research.core.cli.gpu_market_mixed import make_bindings, validate_bindings
        from research.core.optimization.parameter_optimizer import ParameterSpec
        from research.core.simulation.gpu.strategy_registry import load_registry
        registry = load_registry(Path(__file__).resolve().parents[2])
        specs = {'BTC': replace(registry.resolve('sma'), name='window_consumer'),
                 'ETH': replace(registry.resolve('target'), name='external_consumer')}
        data = {'strategy': {'BTC': 'window_consumer', 'ETH': 'external_consumer'}}
        parameters = [ParameterSpec('nSamples', 3, 7, decimals=0, kind='analysis', scope='BTC')]
        market = {'externalInputs': {'ETH': {'symbol': 'ETH', 'analysis': 'values.npy', 'timestamps': 'times.npy'}}}
        validate_bindings(data, specs, parameters, market)
        bindings = make_bindings(data, specs, parameters, market)
        feature = bindings['BTC'].features({'nSamples': 5}, 2)[0]
        self.assertEqual((feature.analysis, dict(feature.parameters)), ('SMA', {'nSamples': 5}))
        self.assertTrue(all(feature.source == 'timestamp' for feature in bindings['ETH'].features({}, 2)))
        with self.assertRaisesRegex(ValueError, 'externalInputs'):
            validate_bindings(data, specs, parameters, {})

    def test_result_exports_reuse_declared_window_parameters_after_rename(self):
        from copy import deepcopy
        from dataclasses import replace
        import json
        from research.core.optimization.results import OptimizationResultStore
        from research.core.simulation.gpu.strategy_registry import load_registry
        project = Path(__file__).resolve().parents[2]
        registry = load_registry(project)
        spec = replace(registry.resolve('sma'), name='renamed_window')
        registry.register(spec)
        best = dict(repetitionIndex=0, tradeParams=[None, None],
                    modelParams={'strategy': {'scale': .5}, 'analysis': {'nSamples': 7}},
                    finalBalance=1000., growthRate=0., volatility=0., tradeVolume=0., score=0., nTrades=0)
        files = {}
        class Output(io.StringIO):
            def fileno(self):
                return 1
            def close(self):
                if not self.closed:
                    files[self.name] = self.getvalue()
                super().close()
        def write(path, mode='r', **kwargs):
            self.assertEqual(mode, 'x')
            stream = Output()
            stream.name = path.name
            return stream
        for declared, installed, hasAnalysis in ((True, True, True), (False, True, True),
                                                (False, False, True), (False, False, False)):
            name = spec.name if installed else 'uninstalled_general_strategy'
            selectedBest = deepcopy(best)
            if not hasAnalysis:
                selectedBest['modelParams'].pop('analysis')
            settings = dict(strategyType=name, leverage=1, isolated=True, direction='BOTH',
                            orderType='MARKET', orderOffset=0., pslReentry=False)
            if declared:
                settings['strategyInputKind'] = spec.input_kind
            results = {'0': dict(config=settings, genTime_ns=0, simulationCode='renamed',
                                positionSymbol='BTC', bestResult=deepcopy(selectedBest), records=[deepcopy(selectedBest)])}
            with self.subTest(declared=declared, installed=installed, analysis=hasAnalysis), \
                 mock.patch('research.core.simulation.gpu.strategy_registry.load_registry', return_value=registry) as loaded, \
                 mock.patch.object(Path, 'exists', return_value=False), mock.patch.object(Path, 'mkdir'), \
                 mock.patch.object(Path, 'rename'), mock.patch.object(Path, 'open', new=write), \
                 mock.patch('research.core.optimization.results.os.fsync'):
                OptimizationResultStore(project).save('renamed', 0, results)
                if declared or not hasAnalysis:
                    loaded.assert_not_called()
                else:
                    loaded.assert_called_once_with(project)
                exported = json.loads(files['renamed_0_tc.tc'])
                self.assertEqual(exported['strategyType'], name)
                self.assertEqual(exported['strategyParams'],
                                 {'scale': .5, **({'nSamples': 7} if installed else {})})

    def test_gpu_workload_is_preserved_for_simulation_and_optimization(self):
        from copy import deepcopy
        project=Path(__file__).resolve().parents[2]
        for kind in ('simulation','optimization'):
            data=dict(strategy='target',symbols={'BTCUSDT':{}},
                data=dict(prices='prices.npy',analysis='analysis.npy'),
                gpuWorkload=dict(chunkBars=720,bufferCount=2,nnaBatchSize=19))
            if kind=='simulation':
                data['parameters']=[[.5]]
                data['gpuWorkload']={'nnaBatchSize':19}
            else:
                data['parameterSpecs']=[dict(name='scale',minimum=.25,maximum=.75)]
                data['optimizer']={'batch_size':37}
            with self.subTest(kind=kind), \
                 mock.patch.object(gpu_jobs,'safe_path',side_effect=lambda root,name,suffix:Path(root)/name), \
                 mock.patch.object(gpu_jobs,'read_json',side_effect=lambda path:deepcopy(data)):
                job=gpu_jobs.prepare(project,'workload.json',kind)
            self.assertEqual(job['input']['gpuWorkload'],data['gpuWorkload'])
            if kind=='optimization':self.assertEqual(job['input']['optimizer']['batch_size'],37)

    def test_full_history_simulation_rejects_inapplicable_chunk_and_buffer_settings(self):
        from copy import deepcopy
        project=Path(__file__).resolve().parents[2]
        for workload in ({'chunkBars':720},{'bufferCount':2}):
            data=dict(strategy='target',symbols={'BTCUSDT':{}},parameters=[[.5]],
                data=dict(prices='prices.npy',analysis='analysis.npy'),gpuWorkload=workload)
            with self.subTest(workload=workload), \
                 mock.patch.object(gpu_jobs,'safe_path',side_effect=lambda root,name,suffix:Path(root)/name), \
                 mock.patch.object(gpu_jobs,'read_json',side_effect=lambda path:deepcopy(data)), \
                 self.assertRaisesRegex(ValueError,'full-history simulation'):
                gpu_jobs.prepare(project,'workload.json','simulation')

    def test_general_gpu_simulation_validation_preserves_workload_for_delivery(self):
        import json
        from research.core.cli.simulation_input import validate
        project=Path(__file__).resolve().parents[2]
        data=json.loads((project/'scripts/research/simulation/example.json').read_text(encoding='utf-8'))
        data.update(device='GPU',gpuWorkload=dict(chunkBars=720,bufferCount=2,nnaBatchSize=19))
        validated=validate(data)
        self.assertEqual(validated['gpuWorkload'],data['gpuWorkload'])

    def test_invalid_gpu_workload_is_rejected_for_both_job_paths(self):
        from copy import deepcopy
        project=Path(__file__).resolve().parents[2]
        for kind in ('simulation','optimization'):
            for workload in ({'chunkBars':1},{'bufferCount':3},{'nnaBatchSize':0},{'nnaBatchSize':True},{'unknown':1}):
                data=dict(strategy='target',symbols={'BTCUSDT':{}},
                    data=dict(prices='prices.npy',analysis='analysis.npy'),gpuWorkload=workload)
                if kind=='simulation':data['parameters']=[[.5]]
                else:data['parameterSpecs']=[dict(name='scale',minimum=.25,maximum=.75)]
                with self.subTest(kind=kind,workload=workload), \
                     mock.patch.object(gpu_jobs,'safe_path',side_effect=lambda root,name,suffix:Path(root)/name), \
                     mock.patch.object(gpu_jobs,'read_json',side_effect=lambda path:deepcopy(data)), \
                     self.assertRaisesRegex(ValueError,'gpuWorkload'):
                    gpu_jobs.prepare(project,'workload.json',kind)

    def test_deprecated_memory_limit_is_ignored_and_not_reintroduced_by_prepare(self):
        from copy import deepcopy
        project=Path(__file__).resolve().parents[2]
        for kind in ('simulation','optimization'):
            for legacy in ('absent',16,1024,65536,0,None,'ignored'):
                with self.subTest(kind=kind,legacy=legacy):
                    data=dict(strategy='target',symbols={'BTCUSDT':{}},
                        data=dict(prices='prices.npy',analysis='analysis.npy'))
                    if kind=='simulation':data['parameters']=[[.5]]
                    else:data['parameterSpecs']=[dict(name='scale',minimum=.25,maximum=.75)]
                    if legacy!='absent':data['memoryLimitMiB']=legacy
                    original=deepcopy(data)
                    with mock.patch.object(gpu_jobs,'safe_path',side_effect=lambda root,name,suffix:Path(root)/name),\
                         mock.patch.object(gpu_jobs,'read_json',side_effect=lambda path:deepcopy(data)):
                        job=gpu_jobs.prepare(project,'memory_compatibility.json',kind)
                    self.assertNotIn('memoryLimitMiB',job['input'])
                    self.assertEqual(data,original)

    def test_current_free_vram_is_read_again_for_every_job_stage_without_a_fixed_cap(self):
        import torch
        total=12*2**30
        available=(6*2**30,3*2**30,2*2**30,768*2**20)
        job={'input':{'memoryLimitMiB':16}}
        with mock.patch.object(torch.cuda,'mem_get_info',side_effect=[(free,total) for free in available]) as query:
            for stage,free in zip(('input','market','analysis','evaluation'),available):
                self.assertEqual(gpu_jobs._available_gpu_bytes(job,stage),free)
                self.assertEqual(job['_memoryAvailability'][stage]['freeBytes'],free)
                self.assertEqual(job['_memoryAvailability'][stage]['totalBytes'],total)
        self.assertEqual(query.call_count,4)

    def test_symbol_maintenance_defaults_preserve_explicit_and_unknown_contracts(self):
        from research.core.simulation.gpu.engine import SymbolConfig,resolve_symbol_config
        from common.trade_core import margin
        legacy=((0.,1e30,.005,0.),)
        expected=lambda symbol:tuple((row[1],row[2],row[4],row[5])
                                    for row in margin._LEVERAGEMARGINTABLE[symbol])
        anonymous=SymbolConfig()
        self.assertEqual(anonymous.maintenance_tiers,legacy)
        self.assertEqual(SymbolConfig(symbol='BTCUSDT').maintenance_tiers,expected('BTCUSDT'))
        bound=resolve_symbol_config(anonymous,'ETHUSDT')
        self.assertEqual(bound.maintenance_tiers,expected('ETHUSDT'))
        self.assertIs(resolve_symbol_config(bound,'ETHUSDT'),bound)
        self.assertIsNone(anonymous.symbol)
        for explicit in (legacy,((0.,1000.,.01,0.),(1000.,1e30,.02,10.))):
            config=resolve_symbol_config(SymbolConfig(maintenance_tiers=explicit),'BTCUSDT')
            self.assertIs(config.maintenance_tiers,explicit)
        with self.assertWarnsRegex(UserWarning,'legacy default'):
            unknown=resolve_symbol_config(anonymous,'RESEARCH_TEST_SYMBOL')
        self.assertEqual(unknown.maintenance_tiers,legacy)
        with self.assertRaisesRegex(ValueError,'does not match'):
            resolve_symbol_config(bound,'BTCUSDT')

    def test_single_and_mixed_jobs_bind_common_maintenance_defaults_before_loading(self):
        from copy import deepcopy
        from research.core.simulation.gpu.engine import SymbolConfig
        from common.trade_core import margin
        project=Path(__file__).resolve().parents[2]
        legacy=((0.,1e30,.005,0.),)
        data={'strategy':'target','symbols':{'BTCUSDT':{}},
              'data':{'prices':'a.npy','analysis':'b.npy'},
              'parameterSpecs':[{'name':'scale','minimum':.1,'maximum':1}]}
        path=project/'scripts/research/optimization/defaults.json'
        with mock.patch.object(gpu_jobs,'safe_path',return_value=path), \
             mock.patch.object(gpu_jobs,'read_json',side_effect=lambda path:deepcopy(data)):
            single=gpu_jobs.prepare(project,'defaults.json','optimization')
            data['strategy']={'BTCUSDT':'target','ETHUSDT':'target'}
            data['symbols']={'BTCUSDT':{'allocation_ratio':.5},
                'ETHUSDT':{'allocation_ratio':.5,'maintenance_tiers':legacy}}
            mixed=gpu_jobs.prepare(project,'defaults.json','optimization')
        expected=tuple((row[1],row[2],row[4],row[5]) for row in margin._LEVERAGEMARGINTABLE['BTCUSDT'])
        self.assertEqual(single['configs'][0].maintenance_tiers,expected)
        self.assertEqual(mixed['configs'][0].maintenance_tiers,expected)
        self.assertEqual(mixed['configs'][1].maintenance_tiers,legacy)
        self.assertNotIn('maintenance_tiers',single['input']['symbols']['BTCUSDT'])
        # Direct job callers bypass prepare(), so the loading/worker boundary
        # binds the same symbol defaults without rewriting the user's JSON.
        direct={'input':single['input'],'configs':[SymbolConfig()]}
        gpu_jobs._bind_account_symbols(direct)
        self.assertEqual(direct['configs'][0].maintenance_tiers,expected)

    def test_cli_precision_summary_and_repeated_adjustment_notices_are_visible(self):
        import warnings
        from research.core.cli.commands import precision_selection
        from research.core.simulation.gpu.precision import resolve_precision_groups,announce_precision_adjustments
        requested=dict(device='GPU',enginePrecision=32,analysisPrecision=64,
            strategyParameterPrecision=64,inferencePrecision=16)
        groups=resolve_precision_groups('simulation',engine_precision=32,analysis_precision=64,
            strategy_parameter_precision=64,inference_precision=16)
        messages=('analysisPrecision FP64 lowered to FP32 to respect enginePrecision',
                  'strategyParameterPrecision FP64 lowered to FP32 to respect enginePrecision')
        selected=precision_selection(requested,requested=requested,groups=groups)
        for field in ('analysisPrecision','strategyParameterPrecision'):
            self.assertEqual(selected['requested'][field],64)
            self.assertEqual(selected['selected'][field],32)
        self.assertEqual(selected['adjustments'],list(messages))
        with warnings.catch_warnings(record=True) as notices,mock.patch('builtins.print') as shown:
            warnings.simplefilter('always')
            announce_precision_adjustments(groups)
            announce_precision_adjustments(groups)
        self.assertEqual(shown.call_args_list,[mock.call('[Research precision] '+message,flush=True)
            for message in messages*2])
        self.assertEqual([str(notice.message) for notice in notices],list(messages*2))
        # Omitted simulation groups default to FP64 and are capped by an explicit FP32 engine.
        defaults=resolve_precision_groups('simulation',engine_precision=32)
        self.assertEqual(defaults.adjustments,messages)
        analysis_only=resolve_precision_groups('simulation',engine_precision=32,
            analysis_precision=64,strategy_parameter_precision=32)
        self.assertEqual(analysis_only.adjustments,messages[:1])
        for options in ({},{'engine_precision':32,'analysis_precision':32,'strategy_parameter_precision':32}):
            with self.subTest(options=options):
                unchanged=resolve_precision_groups('simulation',**options)
                self.assertEqual(unchanged.adjustments,())
                with warnings.catch_warnings(record=True) as notices,mock.patch('builtins.print') as shown:
                    warnings.simplefilter('always')
                    announce_precision_adjustments(unchanged)
                shown.assert_not_called()
                self.assertEqual(notices,[])
        for field in ('enginePrecision','analysisPrecision','strategyParameterPrecision','inferencePrecision'):
            self.assertIn(field,ResearchCommands.help)

    def test_independent_parameter_precision_and_engine_cap_preserve_requested_input(self):
        from copy import deepcopy
        explicit={'enginePrecision':32,'analysisPrecision':16,'strategyParameterPrecision':64,'inferencePrecision':32}
        original=deepcopy(explicit)
        with self.assertWarnsRegex(UserWarning,'strategyParameterPrecision'):
            groups=gpu_jobs._job_precision_groups(explicit,'optimization',announce=True)
        self.assertEqual((groups.engine,groups.analysis,groups.strategy_parameter,groups.inference),(32,32,32,32))
        self.assertEqual(groups.engine_carrier,32)
        self.assertEqual(groups.analysis_carrier,32)
        self.assertEqual(groups.metadata()['engineArithmetic'],'FP32')
        self.assertEqual(groups.metadata()['statisticsPrecision'],64)
        self.assertEqual(groups.metadata()['strategyParameterPrecision'],32)
        self.assertEqual(explicit,original)
        for field in ('analysisPrecision','strategyParameterPrecision'):
            for invalid in (8,True,16.0,'mixed'):
                with self.subTest(field=field,value=invalid),self.assertRaisesRegex(ValueError,field):
                    gpu_jobs._job_precision_groups({field:invalid},'simulation')
        with self.assertRaisesRegex(ValueError,'enginePrecision'):
            gpu_jobs._job_precision_groups({'enginePrecision':64},'optimization')

    def test_removed_engine16_and_shorthand16_require_independent_settings(self):
        for kind in ('simulation','optimization'):
            with self.subTest(kind=kind),self.assertRaisesRegex(ValueError,'enginePrecision'):
                gpu_jobs._job_precision_groups({'enginePrecision':16},kind)
            for value in (16,'FP16'):
                with self.subTest(kind=kind,value=value),self.assertRaisesRegex(ValueError,'analysisPrecision.*strategyParameterPrecision'):
                    gpu_jobs._job_precision_groups({'precision':value},kind)
        groups=gpu_jobs._job_precision_groups({'enginePrecision':64,'analysisPrecision':32,
            'strategyParameterPrecision':64},'simulation')
        self.assertEqual((groups.engine,groups.analysis,groups.strategy_parameter),(64,32,64))
        self.assertEqual(groups.metadata()['strategyArithmeticPrecision'],64)

    def test_saved_trade_configs_round_trip_market_offset_and_integral_leverage(self):
        from copy import deepcopy
        import json
        from research.core.optimization.results import OptimizationResultStore
        from research.core.cli.simulation_input import validate
        project=Path(__file__).resolve().parents[2]
        template=json.loads((project/'scripts/research/simulation/example.json').read_text(encoding='utf-8'))
        best=dict(repetitionIndex=0,tradeParams=[None,None],modelParams=[0,1,1,0,1,1],
            finalBalance=1000.,growthRate=0.,volatility=0.,tradeVolume=1.,score=.5,nTrades=1)
        results={str(index):dict(config=dict(leverage=float(index+1),isolated=True,direction='BOTH',
            orderType=kind,orderOffset=offset,pslReentry=False,exitFunctionType='SPDDEFAULT'),
            genTime_ns=0,simulationCode='saved_tc',positionSymbol='BTCUSDT',
            bestResult=deepcopy(best),records=[deepcopy(best)])
            for index,(kind,offset) in enumerate((('MARKET',0.),('LIMIT',.0005),('ADAPTIVE',0.)))}
        original=deepcopy(results)
        files={}
        class Output(io.StringIO):
            def fileno(self): return 1
            def close(self):
                if not self.closed: files[self.name]=self.getvalue()
                super().close()
        def write(path,mode='r',**kwargs):
            self.assertEqual(mode,'x')
            stream=Output();stream.name=path.name
            return stream
        store=OptimizationResultStore(project)
        # Only the persistence boundary is memory-backed; save() builds the
        # actual JSON and each exported TC is fed to the public validator.
        with mock.patch.object(Path,'exists',return_value=False), \
             mock.patch.object(Path,'mkdir'),mock.patch.object(Path,'rename'), \
             mock.patch.object(Path,'open',new=write), \
             mock.patch('research.core.optimization.results.os.fsync'):
            document=store.save('tc_roundtrip',0,results)
        self.assertEqual(results,original)
        self.assertEqual(document['results'],original)
        self.assertEqual(json.loads(files['tc_roundtrip_result.json'])['results'],original)
        for target,item in original.items():
            tc=json.loads(files['tc_roundtrip_'+target+'_tc.tc'])
            self.assertIs(type(tc['leverage']),int)
            self.assertEqual(tc['leverage'],item['config']['leverage'])
            if tc['orderType']=='MARKET': self.assertIsNone(tc['orderOffset'])
            else: self.assertEqual(tc['orderOffset'],item['config']['orderOffset'])
            source=deepcopy(template)
            source['tradeConfigurations']['PASSIVE']=tc
            position=source['positions']['BTCUSDT']
            position['leverage']=tc['leverage']
            position['weightedAssumedRatio']=round(position['assumedRatio']*tc['leverage'],3)
            source['assets']['USDT']['weightedAssumedRatio']=position['weightedAssumedRatio']
            expected=deepcopy(tc)
            expected['teff_functionParams']=tuple(expected['teff_functionParams'])
            self.assertEqual(validate(source)['tradeConfigurations']['PASSIVE'],expected)

    def test_mixed_registered_strategy_parameters_use_own_order_and_zero_padding(self):
        import torch
        from research.core.optimization.parameter_optimizer import ParameterSpace, ParameterSpec
        names = {'BTC':('scale',), 'ETH':('quantity','threshold'), 'XRP':('scale',)}
        specs = [ParameterSpec('scale',.2,.8), ParameterSpec('threshold',.01,.02),
                 ParameterSpec('quantity',1,2),
                 ParameterSpec('nSamples',3,5,decimals=0,kind='analysis',scope='BTC')]
        space = ParameterSpace(specs, names, strategy_parameters=names)
        row = torch.tensor([[.5,.01,2,3],[.8,.02,1,5]],dtype=torch.float64)
        self.assertTrue(torch.equal(space.strategy_tensor(row,names),
            torch.tensor([[[.5,0],[2,.01],[.5,0]],[[.8,0],[1,.02],[.8,0]]],dtype=torch.float64)))
        self.assertEqual(space.for_symbols(row[0],'strategy'),
                         {'BTC':{'scale':.5},'ETH':{'quantity':2.,'threshold':.01},'XRP':{'scale':.5}})
        self.assertEqual(space.for_symbols(row[0],'analysis'),
                         {'BTC':{'nSamples':3.},'ETH':{},'XRP':{}})
        with self.assertRaisesRegex(ValueError,'owning symbols'):
            ParameterSpace([ParameterSpec('scale',.1,1,scope='ETH'),*specs[1:]],names,strategy_parameters=names)

    def test_mixed_market_settings_bind_only_the_selected_symbol_and_reuse_saved_values(self):
        from copy import deepcopy
        from research.core.cli.gpu_market_mixed import make_bindings, validate_bindings
        from research.core.optimization.parameter_optimizer import ParameterSpec
        from research.core.simulation.gpu.strategy_registry import StrategySpec, FeatureSpec
        feature = (FeatureSpec('mean',0,'indicator','SMA','SMA'),)
        specs = {symbol:StrategySpec(symbol,lambda project:None,('scale',),feature) for symbol in ('BTC','ETH')}
        data = {'strategy':{'BTC':'mean_a','ETH':'mean_b'}}
        market = {'analysisSettings':{'0':{'SMA_0':{'nSamples':3}}},
                  'analysisSettingsBySymbol':{'ETH':{'0':{'SMA_0':{'nSamples':7}}}}}
        original = deepcopy(market)
        parameters = [ParameterSpec('0.SMA_0.nSamples',4,5,decimals=0,kind='analysis',scope='BTC')]
        validate_bindings(data,specs,parameters,market)
        bindings = make_bindings(data,specs,parameters,market)
        self.assertEqual(dict(bindings['BTC'].features({'0.SMA_0.nSamples':5},1)[0].parameters),{'nSamples':5})
        self.assertEqual(dict(bindings['ETH'].features({},1)[0].parameters),{'nSamples':7})
        resolved = {symbol:binding.resolve({'0.SMA_0.nSamples':5} if symbol=='BTC' else {})
                    for symbol,binding in bindings.items()}
        rebound = make_bindings(data,specs,[],{'analysisSettingsBySymbol':resolved})
        self.assertEqual({symbol:binding.resolve({}) for symbol,binding in rebound.items()},resolved)
        self.assertEqual(market,original)
        parameters[0] = ParameterSpec('0.SMA_0.unknown',4,5,decimals=0,kind='analysis',scope='BTC')
        with self.assertRaises(ValueError):validate_bindings(data,specs,parameters,market)

    def test_mixed_cli_requires_exact_strategy_symbols_and_external_target_inputs(self):
        from copy import deepcopy
        project = Path(__file__).resolve().parents[2]
        data = {'strategy':{'BTC':'sma','ETH':'example_momentum','XRP':'target'},
            'symbols':{symbol:{'allocation_ratio':.3} for symbol in ('BTC','ETH','XRP')},
            'data':{'market':{'simulationRange':[0,1440]}},'parameterSpecs':[
                {'name':'scale','minimum':.5,'maximum':1},
                {'name':'threshold','minimum':.001,'maximum':.002},
                {'name':'quantity','minimum':.01,'maximum':.02},
                {'name':'nSamples','minimum':3,'maximum':5,'decimals':0,'kind':'analysis','scope':'BTC'}]}
        with mock.patch.object(gpu_jobs,'safe_path',side_effect=lambda root,name,suffix:Path(root)/name),\
             mock.patch.object(gpu_jobs,'read_json',side_effect=lambda path:deepcopy(data)):
            with self.assertRaisesRegex(ValueError,'externalInputs'):
                gpu_jobs.prepare(project,'mixed.json','optimization')
            data['data']['market']['externalInputs'] = {'XRP':{'symbol':'XRP','analysis':'controls.npy','timestamps':'times.npy'}}
            job = gpu_jobs.prepare(project,'mixed.json','optimization')
            self.assertEqual(tuple(job['input']['strategy']),('BTC','ETH','XRP'))
            data['strategy'].pop('ETH')
            with self.assertRaisesRegex(ValueError,'every configured symbol'):
                gpu_jobs.prepare(project,'mixed.json','optimization')

    def test_momentum_job_accepts_inherited_limit_and_adaptive_orders(self):
        from copy import deepcopy
        project = Path(__file__).resolve().parents[2]
        data = {'strategy':'example_momentum','symbols':{'BTCUSDT':{}},
                'data':{'prices':'prices.npy','analysis':'analysis.npy'},
                'parameterSpecs':[{'name':'threshold','minimum':.001,'maximum':.01},
                                  {'name':'quantity','minimum':.1,'maximum':1}]}
        with mock.patch.object(gpu_jobs,'safe_path',side_effect=lambda root,name,suffix:Path(root)/name), \
             mock.patch.object(gpu_jobs,'read_json',side_effect=lambda path:deepcopy(data)):
            for order_type in ('MARKET','LIMIT','ADAPTIVE'):
                data['symbols']['BTCUSDT']['order_type'] = order_type
                with self.subTest(order_type=order_type):
                    job = gpu_jobs.prepare(project,'momentum.json','optimization')
                    self.assertEqual(job['configs'][0].order_type,order_type)

    def test_partial_limit_requires_boolean_and_explicit_local_liquidity(self):
        from copy import deepcopy
        project = Path(__file__).resolve().parents[2]
        data = {'strategy':'target','symbols':{'BTCUSDT':{}},
                'data':{'prices':'prices.npy','analysis':'analysis.npy'},'parameters':[[1]]}
        with mock.patch.object(gpu_jobs,'safe_path',side_effect=lambda root,name,suffix:Path(root)/name), \
             mock.patch.object(gpu_jobs,'read_json',side_effect=lambda path:deepcopy(data)):
            baseline = gpu_jobs.prepare(project,'partial.json','simulation')
            self.assertNotIn('partialLimitFills',baseline['input'])
            for value in (None, 0, 1, 'true'):
                data['partialLimitFills'] = value
                with self.subTest(value=value), self.assertRaisesRegex(ValueError,'partialLimitFills'):
                    gpu_jobs.prepare(project,'partial.json','simulation')
            data['partialLimitFills'] = True
            with self.assertRaisesRegex(ValueError,'data.liquidity'):
                gpu_jobs.prepare(project,'partial.json','simulation')
            data['data']['liquidity'] = 'liquidity.npy'
            prepared = gpu_jobs.prepare(project,'partial.json','simulation')
            self.assertEqual(prepared['paths']['liquidity'],project/'liquidity.npy')
            data['data'] = {'exports':[{'data':'a.npy','descriptor':'a.json'}]}
            with self.assertRaisesRegex(ValueError,'source metadata'):
                gpu_jobs.prepare(project,'partial.json','simulation')

    def test_market_partial_limit_preserves_execution_volume_and_source_in_fp64(self):
        import torch
        from types import SimpleNamespace
        from research.core.cli.gpu_market import _partial_limit_liquidity
        def row(volume, taker, source):
            result = [0] * 13
            result[7], result[9], result[12] = volume, taker, source
            return result
        raw = {'BTC':{'kline':{60:row(.123456789123,.012345678912,0),
                               0:row(None,None,1)}}}
        job = {'input':{'partialLimitFills':True}}
        with mock.patch('torch.cuda.mem_get_info',return_value=(2**30,2**30)):
            _partial_limit_liquidity(job,raw,('BTC',),(0,60),torch.empty(0,dtype=torch.float64))
            self.assertEqual(job['_liquidity'].dtype,torch.float64)
            self.assertTrue(bool(torch.isnan(job['_liquidity'][0,0,:2]).all()))
            self.assertEqual(job['_liquidity'][0,1].tolist(),[.123456789123,.012345678912,0])
            with self.assertRaisesRegex(ValueError,'source metadata'):
                _partial_limit_liquidity(job,raw,('BTC',),(120,),torch.empty(0,dtype=torch.float64))
        disabled = {'input':{}}
        _partial_limit_liquidity(disabled,None,None,None,None)
        self.assertNotIn('_liquidity',disabled)

    def test_nna_dependency_binding_accepts_saved_settings_for_shared_and_symbol_scopes(self):
        import json
        from research.core.cli.gpu_market import AnalysisParameterBinding
        from research.core.optimization.parameter_optimizer import ParameterSpace, ParameterSpec
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        settings = {'0':{'NNA_0':{'nnCode':'saved','alpha':.5,'beta':2},'SMA_0':{'nSamples':3}}}
        combined = {'MODEL':{'analysisType':'NNA','nnCode':'saved','alpha':.5,'beta':2}}
        for is_combined in (False,True):
            features = ((FeatureSpec('score',0,'combined','NNA','MODEL'),) if is_combined else
                        (FeatureSpec('score',0,'indicator','NNA','NNA'),))
            binding = AnalysisParameterBinding(features,settings,combined if is_combined else {})
            specs = [ParameterSpec('0.SMA_0.nSamples',2,5,decimals=0,kind='analysis',scope=symbol)
                     for symbol in ('BTC','ETH')]
            score_name = 'combined.MODEL.alpha' if is_combined else '0.NNA_0.alpha'
            specs.append(ParameterSpec(score_name,.1,.9,kind='analysis'))
            space = ParameterSpace(specs,('BTC','ETH'))
            binding.validate_specs(space.specs)
            values = space.for_symbols([3,5,.7],'analysis')
            for symbol,period in (('BTC',3),('ETH',5)):
                resolved = binding.resolve(values[symbol])
                resolved_combined = binding.resolve_combined(values[symbol])
                self.assertEqual(resolved[0]['SMA_0']['nSamples'],period)
                rebound = AnalysisParameterBinding(features,json.loads(json.dumps(resolved)),
                    json.loads(json.dumps(resolved_combined)))
                self.assertEqual(rebound.resolve({}),resolved)
                self.assertEqual(rebound.resolve_combined({}),resolved_combined)
            self.assertEqual(settings['0']['SMA_0']['nSamples'],3)
            self.assertEqual(combined['MODEL']['alpha'],.5)

    def test_combined_market_search_validates_callback_parameter_binding(self):
        from types import SimpleNamespace
        from research.core.simulation.gpu import strategy_registry
        from research.core.simulation.gpu.strategies import target_strategy
        project = Path(__file__).resolve().parents[2]
        path = project/'scripts/research/optimization/example.json'
        feature = strategy_registry.FeatureSpec('view',0,'combined','value','VIEW')
        spec = SimpleNamespace(features=(feature,),parameter_names=('scale',),input_kind='features',build=lambda project:target_strategy())
        data = {'strategy':'combined_test','symbols':{'BTCUSDT':{}},'parameterSpecs':[
            {'name':'scale','minimum':.1,'maximum':1},
            {'name':'combined.VIEW.params.scale','minimum':.5,'maximum':2,'kind':'analysis'}],
            'data':{'market':{'simulationRange':[0,600], 'combinedSettings':{
                'VIEW':{'analysisType':'Echo','minInterval':90,'dependencies':[
                    {'source':'raw','target':'kline','referenceLength':1}],'params':{'scale':1.0}}}}}}
        with mock.patch.object(gpu_jobs,'safe_path',return_value=path),\
             mock.patch.object(gpu_jobs,'read_json',return_value=data),\
             mock.patch.object(strategy_registry,'load_registry',return_value=SimpleNamespace(resolve=lambda name:spec)):
            job = gpu_jobs.prepare(project,'example.json','optimization')
            self.assertEqual(job['kind'],'optimization')
            data['parameterSpecs'][1]['name']='combined.VIEW.params.missing'
            with self.assertRaises(ValueError):
                gpu_jobs.prepare(project,'example.json','optimization')

    def test_explicit_precision_and_defaults_are_independent_of_global_precision(self):
        from research.core.simulation.gpu import precision
        project=Path(__file__).resolve().parents[2]
        data={'strategy':'target','symbols':{'BTCUSDT':{}},'data':{'prices':'a.npy','analysis':'b.npy'},
              'parameterSpecs':[{'name':'scale','minimum':.1,'maximum':1}]}
        path=project/'scripts/research/optimization/example.json'
        with mock.patch.object(gpu_jobs,'safe_path',return_value=path),\
             mock.patch.object(gpu_jobs,'read_json',side_effect=lambda path:dict(data)),\
             mock.patch.object(precision,'DATATYPE_PRECISION',64):
            self.assertEqual(gpu_jobs.prepare(project,'example.json','optimization')['input']['precision'],32)
            data.update(enginePrecision=32,analysisPrecision=16,strategyParameterPrecision=16)
            with self.assertWarnsRegex(UserWarning,'analysisPrecision.*FP16.*FP32'):
                selected=gpu_jobs.prepare(project,'example.json','optimization')
            self.assertEqual(selected['_precisionGroups'].analysis,32)
            self.assertEqual(selected['_precisionGroups'].strategy_parameter,16)
            self.assertEqual(selected['input']['analysisPrecision'],32)
            self.assertEqual(selected['_requestedPrecisions']['analysisPrecision'],16)
            self.assertTrue(selected['_precisionGroups'].adjustments)
            self.assertEqual(data['analysisPrecision'],16)
            import warnings
            with warnings.catch_warnings(record=True) as notices,mock.patch('builtins.print') as shown:
                warnings.simplefilter('always')
                for _ in range(2):
                    repeated=gpu_jobs._job_precision_groups(selected['input'],'optimization',announce=True)
                    self.assertEqual(repeated.analysis,32)
                    self.assertEqual(repeated.strategy_parameter,16)
            shown.assert_not_called()
            self.assertEqual(notices,[])
            for value in (4,8,16,64,'FP16','FP4','FP8','FP64',True):
                data['precision']=value
                with self.subTest(precision=value),self.assertRaises(ValueError):
                    gpu_jobs.prepare(project,'example.json','optimization')
            data.pop('parameterSpecs');data['parameters']=[[1]];data.pop('precision')
            for field in ('enginePrecision','analysisPrecision','strategyParameterPrecision'):data.pop(field)
            self.assertEqual(gpu_jobs.prepare(project,'example.json','simulation')['input']['precision'],32)
            data['precision']='FP64'
            self.assertEqual(gpu_jobs.prepare(project,'example.json','simulation')['input']['precision'],64)

    def test_reject_external_and_hidden_paths(self):
        project=Path(__file__).resolve().parents[2]
        for name in (str(project/'README.md'),'../outside.npy','.git/config'):
            with self.subTest(path=name),self.assertRaises((ValueError,OSError)):
                gpu_jobs.safe_path(project,name,'.npy')

    def test_duplicate_json_fields_rejected(self):
        path=mock.Mock()
        path.open.return_value=io.BytesIO(b'{"strategy":"target","strategy":"sma"}')
        with self.assertRaises(ValueError):gpu_jobs.read_json(path)

    def test_input_size_bounded(self):
        path=mock.Mock();path.open.return_value=io.BytesIO(b' '*30)
        with self.assertRaisesRegex(ValueError,'size limit'):gpu_jobs.read_json(path,10)

    def test_explicit_source_contract(self):
        project=Path(__file__).resolve().parents[2]
        data={'strategy':'target','symbols':{'BTCUSDT':{}},'data':{'prices':'a.npy'},'parameters':[[1]]}
        path=project/'scripts/research/optimization/example.json'
        with mock.patch.object(gpu_jobs,'safe_path',return_value=path),mock.patch.object(gpu_jobs,'read_json',return_value=data):
            with self.assertRaisesRegex(ValueError,'data fields'):
                gpu_jobs.prepare(project,'example.json','simulation')


class GPUJobLifecycleTests(unittest.TestCase):
    def test_strategy_validation_uses_engine_precision_before_market_loading(self):
        project=Path(__file__).resolve().parents[2]
        jobs=gpu_jobs.OptimizationJobs(project)
        self.addCleanup(jobs.close)
        with mock.patch('research.core.simulation.gpu.precision.require_precision',return_value=16),\
             mock.patch('research.core.simulation.gpu.strategy_precision.require_strategy_precision',side_effect=NotImplementedError('strategy unavailable')) as strategy_check,\
             mock.patch('research.core.optimization.results.OptimizationResultStore.exists',return_value=False),\
             mock.patch.object(gpu_jobs,'_load_arrays') as load:
            code=jobs.start({'kind':'optimization','project':str(project),
                'input':{'jobCode':'unsupported_strategy','strategy':'target','enginePrecision':32,'analysisPrecision':16,'strategyParameterPrecision':16}})
            with jobs.manager._condition:
                jobs.manager._condition.wait_for(lambda:jobs.status(code)['state']=='failed',timeout=2)
            self.assertEqual(jobs.status(code)['state'],'failed')
            self.assertIn('strategy unavailable',jobs.status(code)['error'])
            self.assertEqual(strategy_check.call_args.args[1],32)
        load.assert_not_called()

    def test_unsupported_precision_fails_before_market_loading_without_fallback(self):
        project=Path(__file__).resolve().parents[2]
        jobs=gpu_jobs.OptimizationJobs(project)
        self.addCleanup(jobs.close)
        with mock.patch('research.core.simulation.gpu.precision.require_precision',side_effect=RuntimeError('engine FP32 unavailable')) as required,\
             mock.patch('research.core.optimization.results.OptimizationResultStore.exists',return_value=False),\
             mock.patch.object(gpu_jobs,'_load_arrays') as load:
            code=jobs.start({'kind':'optimization','input':{'jobCode':'unsupported_precision','enginePrecision':32,'analysisPrecision':16,'strategyParameterPrecision':16}})
            with jobs.manager._condition:
                jobs.manager._condition.wait_for(lambda:jobs.status(code)['state']=='failed',timeout=2)
            status=jobs.status(code)
        self.assertEqual(status['state'],'failed')
        self.assertEqual(status['precision'],32)
        self.assertEqual(status['analysisPrecision'],32)
        self.assertEqual(status['precisionMode'],'FP32')
        self.assertIn('engine FP32 unavailable',status['error'])
        required.assert_called_once_with('optimization',32)
        load.assert_not_called()

    def test_nonblocking_start_stop_and_join(self):
        jobs=gpu_jobs.GPUJobs();entered=threading.Event()
        def work(job):
            entered.set();jobs._stop.wait(2)
            with jobs._lock:jobs._state['status']='STOPPED'
        with mock.patch.object(jobs,'_run',side_effect=work):
            jobs.start({'kind':'simulation','input':{'jobCode':'test'}})
            self.assertTrue(entered.wait(1))
            self.assertTrue(jobs._thread.is_alive())
            with self.assertRaises(ValueError):jobs.start({'kind':'simulation','input':{}})
            jobs.close()
        self.assertFalse(jobs._thread.is_alive())
        self.assertEqual(jobs.status()['status'],'STOPPED')

    def test_status_commands_do_not_send_ipc(self):
        console=mock.Mock();commands=ResearchCommands(console)
        self.assertTrue(commands.execute('optimization',['status']))
        self.assertTrue(commands.execute('simulation',['gpu','stop']))
        self.assertTrue(commands.execute('optimization',['result']))
        console.request.assert_not_called()
        commands.cancelInputs()


class GPUActualWorkerTests(unittest.TestCase):
    def test_direct_engine_and_objective_use_the_same_symbol_maintenance_defaults(self):
        import torch
        from dataclasses import replace
        from research.core.simulation.gpu.engine import GPUSimulator,SymbolConfig
        from research.core.optimization.parameter_optimizer import ParameterSpace,ParameterSpec,SimulationObjective,score_results
        if not torch.cuda.is_available():self.skipTest('CUDA is required')
        names=('BTCUSDT','ETHUSDT')
        levels=(100.,100.,105.,3.,99.,101.)
        prices=torch.tensor([[[value,value+1,max(.5,value-1),value] for value in levels]]*2,
            device='cuda',dtype=torch.float32)
        analysis=torch.tensor([[[1.,.8]]*len(levels)]*2,device='cuda')
        configs=[SymbolConfig(leverage=10,allocation_ratio=.5,isolated=bool(index)) for index in range(2)]
        explicit=[replace(config,maintenance_tiers=SymbolConfig(symbol=symbol).maintenance_tiers)
                  for symbol,config in zip(names,configs)]
        simulator=GPUSimulator()
        actual=simulator.evaluate(prices,analysis,[[.5],[1.]],configs,symbol_names=names,precision=32)
        expected=simulator.evaluate(prices,analysis,[[.5],[1.]],explicit,precision=32)
        self.assertTrue(torch.equal(actual.stats,expected.stats))
        self.assertTrue(torch.equal(actual.positions,expected.positions))
        space=ParameterSpace((ParameterSpec('scale',.5,1.),),names)
        objective=SimulationObjective(space,prices,configs,strategy_parameters=('scale',),analysis=analysis,precision=32)
        self.assertEqual([config.maintenance_tiers for config in objective.configs],
                         [config.maintenance_tiers for config in explicit])
        self.assertTrue(torch.equal(objective(torch.tensor([[.5],[1.]],device='cuda',dtype=torch.float64)),
                                    score_results(expected)))

    def test_mixed_market_search_saves_own_parameters_and_replays_winner_exactly(self):
        from copy import deepcopy
        import numpy as np
        import torch
        from research.core.simulation.gpu.engine import GPUSimulator
        from test_gpu_analysis import marketRows
        if not torch.cuda.is_available():self.skipTest('CUDA is required')
        project = Path(__file__).resolve().parents[2]
        rows = marketRows(48)
        times = np.arange(48,dtype=np.int64)*60
        controls = np.column_stack((np.where(np.arange(48)%12<6,1.,-1.),np.full(48,.5)))
        class IPC:
            def sendFAR(self, **request):
                parameters = request['functionParams']
                first,last = parameters['fetchRange']
                request['farrHandler']('DATAMANAGER',1,{'result':'SDF','data':[
                    row for timestamp,row in rows[parameters['target']].items() if first<=timestamp<=last]})
                return 1
        data = {'strategy':{'BTC':'sma','ETH':'example_momentum','XRP':'target'},
            'symbols':{symbol:{'allocation_ratio':.3,'market_fee':0,'limit_fee':0} for symbol in ('BTC','ETH','XRP')},
            'data':{'market':{'simulationRange':[0,48*60], 'externalInputs':{
                'XRP':{'symbol':'XRP','analysis':'controls.npy','timestamps':'times.npy'}}}},
            'parameterSpecs':[{'name':'scale','minimum':.4,'maximum':.6,'decimals':1},
                {'name':'threshold','minimum':.001,'maximum':.002,'decimals':3},
                {'name':'quantity','minimum':.01,'maximum':.02,'decimals':2},
                {'name':'nSamples','minimum':3,'maximum':5,'decimals':0,'kind':'analysis','scope':'BTC'}],
            'optimizer':{'seeker_points':2,'batch_size':8,'max_steps':1,'repetitions':1},
            'partialLimitFills':True}
        original = deepcopy(data)
        jobs = gpu_jobs.OptimizationJobs(project)
        self.addCleanup(jobs.close)
        with mock.patch.object(gpu_jobs,'safe_path',side_effect=lambda root,name,suffix:Path(root)/name),\
             mock.patch.object(gpu_jobs,'read_json',side_effect=lambda path:deepcopy(data)),\
             mock.patch('numpy.load',side_effect=lambda path,**options:controls if Path(path).name=='controls.npy' else times),\
             mock.patch('research.core.optimization.results.OptimizationResultStore.save',side_effect=lambda code,time,results:results):
            for bits,slippage in ((16,False),(32,False),(16,True),(32,True)):
                with self.subTest(precision=bits,considerSlippage=slippage):
                    data.update(enginePrecision=32,analysisPrecision=bits,strategyParameterPrecision=bits,
                        considerSlippage=slippage)
                    job = gpu_jobs.prepare(project,'mixed.json','optimization')
                    job['ipcA'] = IPC()
                    saved = jobs._run(job,'mixed'+str(bits),should_stop=lambda:False,progress=lambda summary:None)
                    winning = {symbol:saved[str(index)]['bestResult'] for index,symbol in enumerate(data['symbols'])}
                    for index,(symbol,name) in enumerate(data['strategy'].items()):
                        target = saved[str(index)]
                        self.assertEqual(target['config']['strategyType'],name)
                        self.assertEqual(target['config']['strategySelection'],data['strategy'])
                        own = ('threshold','quantity') if name=='example_momentum' else ('scale',)
                        self.assertEqual(set(winning[symbol]['modelParams']['strategy']),set(own))
                    rebound = gpu_jobs.prepare(project,'mixed.json','optimization')
                    rebound['ipcA'] = IPC()
                    gpu_jobs._require_job_precision(rebound,'optimization')
                    prices,analysis,builder,strategy = gpu_jobs._load_arrays(rebound)
                    try:
                        parameters = {symbol:record['modelParams']['analysis'] for symbol,record in winning.items()}
                        self.assertIsNone(prices)
                        self.assertIsNone(analysis)
                        self.assertIs(rebound['_marketStream'],builder)
                        prepared_chunks = tuple(builder.iter_chunks(parameters,chunk_bars=48))
                        self.assertEqual(len(prepared_chunks),1)
                        prepared = prepared_chunks[0]
                        prices,analysis = prepared.prices,prepared.features
                        self.assertEqual(prepared.timestamps,tuple(map(int,times)))
                        self.assertEqual(prepared.liquidity.dtype,prices.dtype)
                        names = {symbol:spec.parameter_names for symbol,spec in rebound['_strategySpecs'].items()}
                        packed = [[winning[symbol]['modelParams']['strategy'][name] for name in names[symbol]]+
                            [0.]*(strategy.parameter_count-len(names[symbol])) for symbol in data['symbols']]
                        result = GPUSimulator().evaluate(prices,analysis,[packed],rebound['configs'],strategy=strategy,
                            timestamps=prepared.cuda_timestamps,partial_limit_fills=True,liquidity=prepared.liquidity,
                            consider_slippage=slippage,depth=prepared.depth,
                            engine_precision=32,analysis_precision=bits,strategy_parameter_precision=bits,operation='optimization')
                        expected = next(iter(winning.values()))
                        self.assertEqual(result.field('wallet_balance')[0].item(),expected['finalBalance'])
                        self.assertEqual(int(result.field('trade_count')[0].item()),expected['nTrades'])
                        from research.core.optimization.parameter_optimizer import score_results
                        self.assertEqual(float(score_results(result)[0]),expected['score'])
                        chunks, stamps = [], []
                        for chunk in builder.iter_chunks(parameters,chunk_bars=7):
                            chunks.append(chunk.features)
                            stamps.extend(chunk.timestamps)
                        streamed = torch.cat(chunks,dim=1)
                        self.assertEqual(tuple(stamps),builder.timestamps)
                        self.assertTrue(bool(((streamed==analysis)|(torch.isnan(streamed)&torch.isnan(analysis))).all()))
                    finally:
                        builder.close()
        for field in ('enginePrecision','analysisPrecision','strategyParameterPrecision','considerSlippage'):data.pop(field)
        self.assertEqual(data,original)

    def test_tef_metadata_saves_legacy_function_type_and_ordered_parameters(self):
        from dataclasses import replace
        import numpy
        import torch
        from research.core.simulation.gpu.engine import SymbolConfig
        from research.core.simulation.gpu.strategy_registry import load_registry
        if not torch.cuda.is_available():self.skipTest('CUDA is required')
        project = Path(__file__).resolve().parents[2]
        registry = load_registry(project)
        # Reuse the tiny target kernel to isolate descriptor-driven serialization.
        registry.register(replace(registry.resolve('target'),name='tef_metadata_fixture',
                                  tef_function_type='SPDDEFAULT',export_columns=('direction','target')))
        names = ('OPENTIME','KLINE_OPENPRICE','KLINE_HIGHPRICE','KLINE_LOWPRICE','KLINE_CLOSEPRICE','direction','target')
        descriptor = {'positionSymbol':'BTCUSDT','indexIdentifier':dict(zip(names,range(len(names))))}
        array = numpy.array([[t*60,100+t,101+t,99+t,100+t,1,1] for t in range(8)],dtype=numpy.float64)
        job = {'kind':'optimization','project':str(project),'configs':[SymbolConfig()],
               'paths':{'exports':[('array.npy','descriptor.json')]},
               'input':{'strategy':'tef_metadata_fixture','symbols':{'BTCUSDT':{}},
                        'data':{'exports':[{'data':'array.npy','descriptor':'descriptor.json'}]},
                        'parameterSpecs':[{'name':'scale','minimum':.4,'maximum':.4,'fixed':.4}],
                        'optimizer':{'max_steps':1}}}
        jobs = gpu_jobs.OptimizationJobs(project)
        self.addCleanup(jobs.close)
        with mock.patch('research.core.simulation.gpu.strategy_registry.load_registry',return_value=registry), \
             mock.patch('numpy.load',return_value=array), \
             mock.patch.object(gpu_jobs,'read_json',return_value=descriptor), \
             mock.patch('research.core.optimization.results.OptimizationResultStore.save',
                        side_effect=lambda code,time,results:results):
            saved = jobs._run(job,'metadata',should_stop=lambda:False,progress=lambda summary:None)
        target = saved['0']
        self.assertEqual(target['config']['exitFunctionType'],'SPDDEFAULT')
        self.assertNotIn('strategyType',target['config'])
        self.assertEqual(target['bestResult']['modelParams'],[.4])

    def test_partial_limit_local_arrays_keep_fp64_liquidity_and_reach_simulation(self):
        import numpy
        import torch
        from research.core.simulation.gpu.engine import SymbolConfig, STAT_FIELDS
        if not torch.cuda.is_available():self.skipTest('CUDA is required')
        project = Path(__file__).resolve().parents[2]
        volume = .003123456789
        arrays = {'prices':numpy.array([[100+t,101+t,99+t,100+t] for t in range(8)],dtype=numpy.float64),
                  'analysis':numpy.ones((8,2)),
                  'liquidity':numpy.array([[volume,.001,0]]*8,dtype=numpy.float64)}
        job = {'kind':'simulation','project':str(project),'configs':[SymbolConfig(order_type='LIMIT',quantity_precision=3)],
               'input':{'strategy':'target','symbols':{'BTCUSDT':{}},'parameters':[[.4]],'partialLimitFills':True},
               'paths':{name:name for name in arrays}}
        jobs = gpu_jobs.GPUJobs()
        from research.core.simulation.gpu.engine import GPUSimulator
        original = GPUSimulator.evaluate
        with mock.patch('numpy.load',side_effect=lambda path,**kwargs:arrays[path]), \
             mock.patch.object(GPUSimulator,'evaluate',autospec=True,side_effect=original) as evaluate:
            jobs._run(job)
        self.assertEqual(jobs.status()['status'],'COMPLETED',jobs.status())
        options = evaluate.call_args.kwargs
        self.assertTrue(options['partial_limit_fills'])
        self.assertEqual(options['liquidity'].dtype,torch.float32)
        self.assertEqual(float(options['liquidity'][0,0,0]),float(torch.tensor(volume,dtype=torch.float32)))
        self.assertNotIn('_liquidity',job)
        self.assertEqual(jobs.result()['metrics'],list(STAT_FIELDS))

    def test_market_cli_strategy_only_and_joint_search_save_reusable_symbol_settings(self):
        from copy import deepcopy
        import time
        import torch
        from research.core.cli.gpu_market import AnalysisParameterBinding
        from research.core.simulation.gpu.strategy_registry import load_registry, StrategySpec, FeatureSpec
        from research.core.simulation.gpu.strategies import target_strategy
        from test_gpu_analysis import marketRows
        if not torch.cuda.is_available():self.skipTest('CUDA is required')
        project = Path(__file__).resolve().parents[2]
        registry = load_registry(project)
        features = (FeatureSpec('direction',0,'kline',5), FeatureSpec('exposure',0,'indicator','SMA','SMA'))
        registry.register(StrategySpec('indicator_target',lambda project:target_strategy(),('scale',),features))
        rows = marketRows(160)
        class IPC:
            def sendFAR(self, **request):
                params = request['functionParams']
                first,last = params['fetchRange']
                request['farrHandler']('DATAMANAGER',1,{'result':'SDF',
                    'data':[row for stamp,row in rows[params['target']].items() if first<=stamp<=last]})
                return 1
        console = mock.Mock();console.pathProject=str(project);console.ipcA=IPC()
        console._closed=threading.Event();console._shutdownRequested=threading.Event();console._commands=queue.Queue()
        commands = ResearchCommands(console)
        self.addCleanup(commands.cancelInputs)
        async def ask(prompt):return 'yes'
        for mode in ('strategy_only','joint_shared','joint_symbols'):
            with self.subTest(mode=mode):
                specs = [{'name':'scale','minimum':.001,'maximum':.005,'decimals':3}]
                if mode == 'joint_shared':
                    specs.append({'name':'0.SMA_0.nSamples','minimum':3,'maximum':5,'decimals':0,'kind':'analysis'})
                elif mode == 'joint_symbols':
                    specs += [{'name':'0.SMA_0.nSamples','minimum':period,'maximum':period,'decimals':0,
                               'kind':'analysis','scope':symbol} for symbol,period in (('BTCUSDT',3),('ETHUSDT',5))]
                data = {'jobCode':'market_'+mode,'strategy':'indicator_target','precision':32,
                    'symbols':{symbol:{'allocation_ratio':.5,'market_fee':0,'limit_fee':0}
                               for symbol in ('BTCUSDT','ETHUSDT')},'parameterSpecs':specs,
                    'data':{'market':{'simulationRange':[0,160*60],
                                     'analysisSettings':{'0':{'SMA_0':{'nSamples':3}}}}},
                    'optimizer':{'seeker_points':2,'batch_size':8,'max_steps':1,'repetitions':1}}
                if mode == 'joint_symbols':
                    data['partialLimitFills'] = True
                original = deepcopy(data)
                # Only the file/storage boundary and trusted metadata are supplied
                # in memory; CLI validation, IPC adapter, indicators, optimizer and
                # account kernels run through their existing public interfaces.
                with mock.patch.object(gpu_jobs,'safe_path',side_effect=lambda root,name,suffix:Path(root)/name),\
                     mock.patch.object(gpu_jobs,'read_json',side_effect=lambda path:deepcopy(data)),\
                     mock.patch('research.core.simulation.gpu.strategy_registry.load_registry',return_value=registry),\
                     mock.patch('research.core.optimization.results.OptimizationResultStore.exists',return_value=False),\
                     mock.patch('research.core.optimization.results.OptimizationResultStore.save',
                                side_effect=lambda code,time,results:{'rCode':code,'time':time,'results':results}):
                    self.assertTrue(asyncio.run(commands.readCommand('optimization start --file memory_market.json',ask)))
                    event,token=console._commands.get_nowait()
                    self.assertEqual(event,'research-launch')
                    commands.dispatchLaunch(token)
                    manager=commands._optimization.manager
                    deadline=time.monotonic()+60
                    while manager.status()['state'] not in ('completed','failed','cancelled') and time.monotonic()<deadline:
                        threading.Event().wait(.01)
                    self.assertEqual(manager.status()['state'],'completed',manager.status())
                    saved=commands._optimization.result()
                for index,symbol in enumerate(data['symbols']):
                    target=saved['results'][str(index)]
                    self.assertEqual(target['config'].get('partialLimitFills',False),mode=='joint_symbols')
                    self.assertEqual(target['config']['strategyParameterPrecision'],32)
                    self.assertEqual(target['config']['statisticsPrecision'],64)
                    resolved=target['config']['analysisParameters']
                    self.assertEqual(target['bestResult']['modelParams']['analysis'],resolved)
                    # The saved existing settings format can be rebound directly.
                    import json
                    rebound=AnalysisParameterBinding(features,json.loads(json.dumps(resolved)))
                    self.assertEqual(rebound.resolve({}),resolved)
                    if mode != 'joint_shared':
                        self.assertEqual(resolved[0]['SMA_0']['nSamples'],5 if mode=='joint_symbols' and index==1 else 3)
                    self.assertGreater(target['bestResult']['score'],0)
                self.assertEqual(data,original)

    def test_existing_export_sma_worker_from_memory_npy(self):
        import numpy
        import torch
        if not torch.cuda.is_available():self.skipTest('CUDA is required')
        project=Path(__file__).resolve().parents[2]
        names=['OPENTIME','CLOSETIME','KLINE_OPENPRICE','KLINE_HIGHPRICE','KLINE_LOWPRICE',
               'KLINE_CLOSEPRICE','KLINE_NTRADES','KLINE_VOLBASE','KLINE_VOLQUOTE',
               'KLINE_VOLBASETAKERBUY','KLINE_VOLQUOTETAKERBUY']
        rows=[]
        for i in range(20):
            price=100+i*.25
            rows.append([1767225600+i*60,1767225659+i*60,price,price+1,price-1,price+.1,10,10,1000,5,500])
        buffer=io.BytesIO();numpy.save(buffer,numpy.array(rows,dtype=numpy.float64));payload=buffer.getvalue()
        descriptor={'positionSymbol':'BTCUSDT','indexIdentifier':dict(zip(names,range(len(names))))}
        data={'strategy':'sma','symbols':{'BTCUSDT':{'market_fee':0,'limit_fee':0}},
              'data':{'exports':[{'data':'outputs/analysis_exports/memory_data.npy',
                                 'descriptor':'outputs/analysis_exports/memory_descriptor.json'}]},
              'parameters':[[.5]],'analysisParameters':{'nSamples':3}}
        console=mock.Mock();console.pathProject=str(project)
        console._closed=threading.Event();console._shutdownRequested=threading.Event();console._commands=queue.Queue()
        commands=ResearchCommands(console)
        actual_load=numpy.load
        async def ask(prompt):return 'yes'
        def path(root,name,suffix):return Path(root)/name
        def read(path):return descriptor if path.name.endswith('descriptor.json') else data
        # Only file IO is backed by in-memory NPY bytes; all analysis, strategy,
        # kernel launches, account updates and thread shutdown run unchanged.
        with mock.patch.object(gpu_jobs,'safe_path',side_effect=path),mock.patch.object(gpu_jobs,'read_json',side_effect=read),\
             mock.patch.object(numpy,'load',side_effect=lambda *args,**kwargs:actual_load(io.BytesIO(payload),allow_pickle=False)):
            self.assertTrue(asyncio.run(commands.readCommand('simulation gpu start --file memory.json',ask)))
            event,token=console._commands.get_nowait()
            self.assertEqual(event,'research-launch')
            commands.dispatchLaunch(token)
            commands._gpu._thread.join(30)
            self.assertFalse(commands._gpu._thread.is_alive())
            self.assertEqual(commands._gpu.status()['status'],'COMPLETED',commands._gpu.status())
            output=commands._gpu.result()
            self.assertEqual(len(output['candidates']),1)
            # The rising market leaves an open long. With zero fees the wallet
            # remains 1000; profit is unrealized and appears in margin balance.
            self.assertEqual(output['candidates'][0][0],1000)
            self.assertGreater(output['candidates'][0][1],1000)
            self.assertGreater(output['candidates'][0][2],0)
            data.pop('parameters');data.pop('analysisParameters')
            data['parameterSpecs']=[{'name':'scale','minimum':.25,'maximum':.75,'decimals':2},
                {'name':'nSamples','minimum':3,'maximum':3,'decimals':0,'kind':'analysis'}]
            data['optimizer']={'seeker_points':2,'batch_size':8,'max_steps':1,'repetitions':1}
            self.assertTrue(asyncio.run(commands.readCommand('optimization start --file memory.json',ask)))
            event,token=console._commands.get_nowait()
            with mock.patch('research.core.optimization.results.OptimizationResultStore.exists', return_value=False),\
                 mock.patch('research.core.optimization.results.OptimizationResultStore.save', side_effect=lambda code,time,results: {'rCode':code,'time':time,'results':results}):
                commands.dispatchLaunch(token)
                manager=commands._optimization.manager
                # Close only after the running worker has naturally completed.
                import time
                deadline=time.monotonic()+30
                while manager.status()['state'] not in ('completed','failed','cancelled') and time.monotonic()<deadline:
                    threading.Event().wait(.01)
                self.assertEqual(manager.status()['state'],'completed',manager.status())
                saved=commands._optimization.result()
                self.assertIn('modelParams',saved['results']['0']['bestResult'])
            commands.cancelInputs()
        console.request.assert_not_called()

    def test_gpu_start_requires_explicit_file(self):
        console=mock.Mock();commands=ResearchCommands(console)
        async def ask(prompt):raise AssertionError('Invalid syntax must not prompt')
        handled=asyncio.run(commands.readCommand('optimization start',ask))
        self.assertTrue(handled)
        console.notify.assert_called()
        console.request.assert_not_called()
        commands.cancelInputs()
