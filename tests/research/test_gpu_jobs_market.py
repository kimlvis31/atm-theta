import unittest
from research.core.cli.gpu_market import validate_market,fetch_rows


class AnalysisBindingTests(unittest.TestCase):
    def test_combined_callback_and_nna_binding_preserve_configuration(self):
        from research.core.cli.gpu_market import AnalysisParameterBinding
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from research.core.optimization.parameter_optimizer import ParameterSpec
        configuration = {
            'VIEW': {'analysisType':'Echo','minInterval':90,'dependencies':[
                {'source':'analysis','target':'SMA_0','intervalID':0,'referenceLength':2}], 'params':{'scale':1.0}},
            'MODEL': {'analysisType':'NNA','nnCode':'saved','alpha':.5,'beta':2}}
        binding = AnalysisParameterBinding((FeatureSpec('view',0,'combined','value','VIEW'),),
            {0:{'SMA_0':{'nSamples':3}}}, configuration)
        binding.validate_specs([ParameterSpec('combined.VIEW.params.scale',.5,2,kind='analysis'),
            ParameterSpec('combined.MODEL.beta',2,4,decimals=0,kind='analysis'),
            ParameterSpec('0.SMA_0.nSamples',2,4,decimals=0,kind='analysis')])
        resolved = binding.resolve_combined({'combined.VIEW.params.scale':1.5,'combined.MODEL.beta':4})
        self.assertEqual(resolved['VIEW']['params']['scale'],1.5)
        self.assertEqual(resolved['VIEW']['minInterval'],90)
        self.assertEqual(resolved['MODEL']['nnCode'],'saved')
        self.assertEqual(configuration['VIEW']['params']['scale'],1.0)
        with self.assertRaises(ValueError):
            binding.resolve_combined({'combined.MODEL.nnCode':2})

    def binding(self):
        from research.core.cli.gpu_market import AnalysisParameterBinding
        from pathlib import Path
        from research.core.simulation.gpu.strategy_registry import load_registry
        from test_gpu_analysis import STS_PARAMS
        project = Path(__file__).resolve().parents[2]
        return AnalysisParameterBinding(load_registry(project).resolve('PATHFINDER').features,
            {'5': {'MST_0': {'nSamples': 5}}, '0': {'STS': dict(STS_PARAMS)}})

    def test_exact_interval_code_and_scalar_binding_preserves_other_settings(self):
        binding = self.binding()
        resolved = binding.resolve({'5.MST_0.nSamples': 8., '0.STS.MMACDFast': 4.})
        self.assertEqual(resolved[5]['MST_0']['nSamples'], 8)
        self.assertIs(type(resolved[0]['STS']['MMACDFast']), int)
        self.assertEqual(resolved[0]['STS']['MMACDSlow'], 7)
        self.assertEqual(binding.settings[5]['MST_0']['nSamples'], 5)
        features = binding.bind({'5.MST_0.nSamples': 8., '0.STS.MMACDFast': 4.})
        self.assertEqual(dict(features[3].parameters)['nSamples'], 8)
        self.assertEqual(dict(features[4].parameters)['MMACDFast'], 4)
        for invalid in ('MST.nSamples', '0.MST_0.nSamples', '0.STS.typo', '5.MST_1.nSamples'):
            with self.subTest(name=invalid), self.assertRaises(ValueError):
                binding.resolve({invalid: 3})

    def test_search_range_validation_rejects_invalid_integer_and_sts_overlap(self):
        from research.core.optimization.parameter_optimizer import ParameterSpec
        binding = self.binding()
        binding.validate_specs([ParameterSpec('5.MST_0.nSamples', 3, 8, decimals=0, kind='analysis'),
            ParameterSpec('0.STS.MMACDFast', 2, 5, decimals=0, kind='analysis')])
        for spec in (ParameterSpec('5.MST_0.nSamples', 2, 8, decimals=1, kind='analysis'),
                     ParameterSpec('0.STS.MMACDFast', 3, 7, decimals=0, kind='analysis'),
                     ParameterSpec('5.MST_0.nSamples', 2, 16777216, decimals=0, kind='analysis'),
                     ParameterSpec('0.STS.OSCScale', 1, 1e40, decimals=2, kind='analysis')):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                binding.validate_specs([spec])

    def test_float_calculation_parameter_keeps_float_type_with_integer_json_default(self):
        from research.core.optimization.parameter_optimizer import ParameterSpec
        binding = self.binding()
        binding.settings[0]['STS']['OSCScale'] = 1
        binding.validate_specs([ParameterSpec('0.STS.OSCScale', .5, 2, decimals=2, kind='analysis')])
        self.assertEqual(binding.resolve({'0.STS.OSCScale': .75})[0]['STS']['OSCScale'], .75)

    def test_nna_scalar_search_keeps_model_reference_fixed(self):
        from research.core.cli.gpu_market import AnalysisParameterBinding
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from research.core.optimization.parameter_optimizer import ParameterSpec
        binding = AnalysisParameterBinding((FeatureSpec('signal',0,'indicator','NNA','NNA'),),
            {'0':{'NNA_0':{'nnCode':'saved_model','alpha':.5,'beta':2}}})
        binding.validate_specs([ParameterSpec('0.NNA_0.alpha',.1,.9,kind='analysis'),
            ParameterSpec('0.NNA_0.beta',2,10,decimals=0,kind='analysis')])
        result = binding.resolve({'0.NNA_0.alpha':.25,'0.NNA_0.beta':4.})
        self.assertEqual(result[0]['NNA_0'],{'nnCode':'saved_model','alpha':.25,'beta':4})
        with self.assertRaises(ValueError):
            binding.resolve({'0.NNA_0.nnCode':2})

    def test_real_pathfinder_mst_and_sts_joint_search(self):
        import torch
        from pathlib import Path
        from unittest.mock import patch
        from research.core.cli import gpu_market
        from research.core.simulation.gpu.strategy_registry import load_registry
        from research.core.simulation.gpu.engine import SymbolConfig
        from research.core.simulation.gpu import precision
        from research.core.optimization.parameter_optimizer import (ParameterSpec, ParameterSpace,
            ParameterOptimizer, OptimizerConfig, SimulationObjective)
        from test_gpu_analysis import marketRows, STS_PARAMS
        if not torch.cuda.is_available():
            self.skipTest('CUDA is required')
        project = Path(__file__).resolve().parents[2]
        if not (project/'sys/data/common/trading_strategies/tef/functions/pathfinder_gpu.cuh').is_file():
            self.skipTest('Local PATHFINDER implementation is required')
        strategy = load_registry(project).resolve('PATHFINDER')
        defaults = [.1,0,0,0,.3,.3,.3,.3,.3,.3,.2,.2,.2,.2,0,0,0,0,0,0,0,0,.02,.02]
        specs = [ParameterSpec(name,value,value) for name,value in zip(strategy.parameter_names,defaults)]
        specs += [ParameterSpec('5.MST_0.nSamples',3,5,decimals=0,kind='analysis'),
                  ParameterSpec('0.STS.MMACDFast',2,4,decimals=0,kind='analysis')]
        job = {'project':str(project),'configs':[SymbolConfig()], 'input':{
            'strategy':'PATHFINDER','symbols':{'BTCUSDT':{}},
            'parameterSpecs':[dict(name=s.name,minimum=s.minimum,maximum=s.maximum,decimals=s.decimals,kind=s.kind) for s in specs],
            'data':{'market':{'simulationRange':[0,720*60],
                'analysisSettings':{'5':{'MST_0':{'nSamples':5}},'0':{'STS':dict(STS_PARAMS)}}}}}}
        tables = marketRows(720)
        def fetch(ipc,symbol,target,span,timeout,should_stop):
            return {ts:row for ts,row in tables[target].items() if span[0]<=ts<=span[1]}
        with patch.object(precision,'DATATYPE_PRECISION',32),patch.object(gpu_market,'fetch_rows',side_effect=fetch):
            prices,analysis,builder,model = gpu_market.load_market(job,object())
            self.assertIsNone(analysis)
            space = ParameterSpace(specs,('BTCUSDT',))
            objective = SimulationObjective(space,prices,job['configs'],strategy_parameters=strategy.parameter_names,
                analysis_builder=builder,strategy=model,record_metrics=True)
            result = ParameterOptimizer(space,objective,OptimizerConfig(seeker_points=2,batch_size=4,max_steps=1),device='cuda').run()
            self.assertGreater(result.evaluations,0)
            selected = {**result.best_parameters['analysis'].get('shared',{})}
            full = builder.resolve_settings({'BTCUSDT':selected})['BTCUSDT']
            self.assertEqual(full[5]['MST_0']['nSamples'],int(selected['5.MST_0.nSamples']))
            self.assertEqual(full[0]['STS']['MMACDFast'],int(selected['0.STS.MMACDFast']))
            self.assertIsNotNone(result.best_metrics)

class MarketTests(unittest.TestCase):
    def test_market_memory_plan_uses_actual_timeframes_shared_buffers_and_bounded_models(self):
        from research.core.simulation.gpu.market_memory import plan_market_memory
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from research.core.simulation.gpu.analysis import _PACKAGES
        from test_gpu_indicator_profile import settings
        features = tuple(FeatureSpec(code+'_'+field,0,'indicator',field,code,tuple(parameters.items()))
            for code,parameters in settings().items() for field in (('NNA',) if code=='NNA' else _PACKAGES[code][1]))
        intervals = {1:3360,2:2016,3:672,5:168,7:42,11:7}
        widths = dict(kline=11,depth=14,aggTrade=8,metric=5)
        class Model:
            parameter_bytes = 4096
            inference_workspace_fixed_bytes = 512
            inference_workspace_bytes_per_row = 128
            def getNKlines(self):return 16
            def getInputs(self):return [dict(source='raw',target='metric',field='OPENINTEREST',normalization='minmax')]
        options = dict(precision=32,price_bytes=4,ivp=True,include_depth=True,max_bytes=2*2**30,models={'known':Model()})
        plan = plan_market_memory(50,10080,intervals,widths,features,**options)
        old = 50*10080*(sum(widths.values())*(len(intervals)+1)+4+len(features))*8*2
        self.assertGreater(old+options['max_bytes']//2,options['max_bytes'])
        self.assertTrue(plan['fits'])
        self.assertEqual(plan['aggregate_bytes'],50*sum(intervals.values())*(sum(widths.values())*4+32))
        self.assertEqual(plan['separately_reserved_model_bytes'],4096)
        self.assertLessEqual(plan['peak_bytes'],options['max_bytes'])
        self.assertLessEqual(plan['resident_bytes']+plan['feature_peak_bytes']+plan['indicator_cache_bytes']+
            plan['result_cache_bytes']+plan['workspace_bytes'],options['max_bytes'])
        # This helper selects internal analysis precision; price_bytes keeps the engine FP32.
        low = plan_market_memory(50,10080,intervals,widths,features,**dict(options,precision=16))
        self.assertEqual(low['resident_bytes'],plan['resident_bytes'])
        self.assertFalse(plan_market_memory(50,10080,intervals,widths,features,**dict(options,max_bytes=2**20))['fits'])
        class Higher(Model):
            def getInputs(self):return [dict(source='analysis',target=code,field=field,intervalID=5,normalization='none')
                for code,field in (('MFI_0','MFI'),('IVP','NB4'))]
        higher = plan_market_memory(50,10080,intervals,widths,features,**dict(options,models={'known':Higher()}))
        self.assertGreater(higher['nna_prefix_bytes'],0)
        self.assertEqual(higher['nna_cache_intervals'],(5,))
        self.assertEqual(higher['ordinary_cache_bytes']+higher['nna_cache_bytes'],higher['indicator_cache_bytes'])
        class Oversized(Model):
            inference_workspace_fixed_bytes = 2*2**30
        self.assertFalse(plan_market_memory(50,10080,intervals,widths,features,**dict(options,models={'known':Oversized()}))['fits'])

    def test_market_memory_rejects_before_cuda_and_reports_retained_tensor_bound(self):
        from unittest import mock
        import torch
        from research.core.simulation.gpu.pipeline import prepare_market
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from test_gpu_analysis import marketRows,PRECISIONS
        raw = {'BTC':marketRows(31)}
        features = (FeatureSpec('raw',0,'kline',5),FeatureSpec('higher',2,'kline',5))
        with mock.patch('research.core.simulation.gpu.pipeline.torch.tensor') as allocate:
            with self.assertRaisesRegex(ValueError,'Analysis input exceeds'):
                prepare_market(raw,{'BTC':PRECISIONS},features,precision=32,max_bytes=1024)
            allocate.assert_not_called()
        if not torch.cuda.is_available():return
        context = prepare_market(raw,{'BTC':PRECISIONS},features,precision=32,engine_precision=64,
                                 include_depth=True,max_bytes=16*2**20)
        try:
            storages = {}
            def collect(value):
                if isinstance(value,torch.Tensor):
                    storage=value.untyped_storage();storages[storage.data_ptr()]=storage.nbytes()
                elif isinstance(value,dict):
                    for item in value.values():collect(item)
                elif isinstance(value,(tuple,list)):
                    for item in value:collect(item)
            collect((context.prices,context.depth,context.states['BTC']['tensors'],context.states['BTC']['sources'],
                     context.states['BTC']['decision'],context.states['BTC']['market'],context.states['BTC']['closes']))
            self.assertLessEqual(sum(storages.values()),context.memory_plan['resident_bytes'])
            self.assertEqual(context.states['BTC']['cache'].max_bytes,context.memory_plan['ordinary_cache_bytes'])
        finally:context.clear()

    def test_ivp_does_not_change_ordinary_higher_aggregation_in_any_market_path(self):
        import torch
        from research.core.optimization.market_analysis import MarketAnalysisBuilder
        from research.core.optimization.streaming_market_analysis import StreamingMarketAnalysis
        from research.core.simulation.gpu.analysis import _PACKAGES
        from research.core.simulation.gpu.nna import market_windows
        from research.core.simulation.gpu.pipeline import prepare_market
        from research.core.simulation.gpu.streaming import StreamingAnalysis
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from test_gpu_analysis import marketRows,PRECISIONS
        if not torch.cuda.is_available():self.skipTest('CUDA required')
        raw = {'BTC':marketRows(61)}
        for index,row in enumerate(raw['BTC']['kline'].values()):row[7] = 100000.1+index*.017
        field = _PACKAGES['MFI'][1][-1]
        normal = (FeatureSpec('forming',2,'indicator',field,'MFI',(('nSamples',2),),closed=False),
            FeatureSpec('completed',2,'indicator',field,'MFI',(('nSamples',2),)),
            FeatureSpec('volume',2,'kline',7,closed=False))
        params = dict(nSamples=3,gammaFactor=.1,deltaFactor=1.,prominence=.01,distance=2,height=0.)
        protected = (FeatureSpec('grid',2,'indicator','NB4','IVP',tuple(params.items()),closed=False),
                     FeatureSpec('closed_grid',2,'indicator','NB5','IVP',tuple(params.items())))
        class Model:
            def __init__(self,ivp):self.ivp = ivp
            def getNKlines(self):return 2
            def getInputs(self):
                return [dict(source='analysis',target='MFI_0',field=field,intervalID=2,normalization='none'),
                    dict(source='aggregated',target='kline',field='VOLBASE',intervalID=2,normalization='none')] + ([
                    dict(source='analysis',target='IVP',field='NB4',intervalID=2,normalization='none')] if self.ivp else [])
        settings = {'BTC':{2:{'MFI_0':dict(nSamples=2),'IVP':params}}}
        precision = {'BTC':PRECISIONS}
        for bits in (16,32,64):
            with self.subTest(precision=bits):
                def streaming(features):
                    return StreamingAnalysis(precision,{'BTC':features},precision=bits,engine_precision=64,max_bytes=64*2**20)
                baseline,grid = streaming(normal),streaming(protected)
                context = history = plain = None
                try:
                    expected,ivp_expected = baseline.prepare(raw),grid.prepare(raw)
                    context = prepare_market(raw,precision,normal+protected,precision=bits,engine_precision=64,
                        max_bytes=64*2**20,models={'window':Model(True)},analysis_parameters=settings)
                    plain = prepare_market(raw,precision,normal,precision=bits,engine_precision=64,
                        max_bytes=64*2**20,models={'window':Model(False)},analysis_parameters=settings)
                    history = MarketAnalysisBuilder(context,raw)
                    generic = context.build_features({'BTC':normal+protected})
                    cached = history.build_features({'BTC':normal+protected})
                    for actual in (generic,cached):
                        torch.testing.assert_close(actual[:,:,:len(normal)],expected.features,rtol=0,atol=0,equal_nan=True)
                        torch.testing.assert_close(actual[:,:,len(normal):],ivp_expected.features,rtol=0,atol=0,equal_nan=True)
                    if bits!=64:
                        ordinary = context.prefix('BTC',2,28)['kline'][:,7]
                        original = context.prefix('BTC',2,28,ivp=True)['kline'][:,7]
                        self.assertEqual(original.dtype,torch.float64)
                        self.assertFalse(torch.equal(ordinary,original.float()))
                    indices = (9,14,27,44,60)
                    windows = market_windows(context,'BTC',context.models['window'],indices)
                    normal_windows = market_windows(plain,'BTC',plain.models['window'],indices)
                    torch.testing.assert_close(windows[:,:,:2],normal_windows,rtol=0,atol=0,equal_nan=True)
                    self.assertTrue(bool(torch.isfinite(windows[:,:,2]).any()))
                    for size in (17,61):
                        provider = StreamingMarketAnalysis(raw,precision,features_by_symbol={'BTC':normal+protected},
                            precision=bits,engine_precision=64,max_bytes=64*2**20)
                        begin = 0
                        for chunk in provider.iter_chunks(chunk_bars=size):
                            end = begin+len(chunk.timestamps)
                            torch.testing.assert_close(chunk.features[:,:,:len(normal)],expected.features[:,begin:end],rtol=0,atol=0,equal_nan=True)
                            torch.testing.assert_close(chunk.features[:,:,len(normal):],ivp_expected.features[:,begin:end],rtol=0,atol=0,equal_nan=True)
                            torch.testing.assert_close(chunk.prices,expected.prices[:,begin:end],rtol=0,atol=0)
                            begin = end
                            del chunk
                        self.assertEqual(begin,61)
                finally:
                    baseline.clear();grid.clear()
                    if history is not None:history.clear()
                    if context is not None:context.clear()
                    if plain is not None:plain.clear()

    def test_fp16_requests_ordinary_indicators_match_fp32_scalar_and_preserve_engine64_timestamps(self):
        import torch
        from research.core.simulation.gpu.analysis import _PACKAGES
        from research.core.simulation.gpu.streaming import StreamingAnalysis
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from test_gpu_analysis import PRECISIONS
        from test_gpu_indicator_profile import settings,ordinary_scalar_reference,ordinary_protected_rows
        if not torch.cuda.is_available():self.skipTest('CUDA required')
        raw = ordinary_protected_rows(160,scale=1.)
        cases = {code:parameters for code,parameters in settings().items() if code not in ('IVP','NNA')}
        features = tuple(FeatureSpec(code+'_'+field,0,'indicator',field,code,tuple(parameters.items()))
            for code,parameters in cases.items() for field in _PACKAGES[code][1])
        self.assertEqual(len(cases),15)
        engine = StreamingAnalysis({'BTC':PRECISIONS},{'BTC':features},precision=16,engine_precision=64,max_bytes=64*2**20)
        try:
            prepared=engine.prepare({'BTC':raw})
            values=prepared.features
            self.assertEqual(values.dtype,torch.float32)
            self.assertEqual(prepared.prices.dtype,torch.float64)
            expected_prices=torch.tensor([[[float('nan') if value is None else value for value in row[2:6]]
                for row in raw['kline'].values()]],device='cuda',dtype=torch.float64)
            torch.testing.assert_close(prepared.prices,expected_prices,rtol=0,atol=0,equal_nan=True)
            offset=0
            for code,parameters in cases.items():
                expected,_=ordinary_scalar_reference(code,parameters,raw,32,tag=self.id())
                for field,reference in expected.items():
                    torch.testing.assert_close(values[0,:,offset],reference,rtol=0,atol=0,equal_nan=True,
                        msg=code+'.'+field)
                    offset+=1
            self.assertEqual(offset,values.shape[-1])
        finally:engine.clear()
        column = next(index for index,feature in enumerate(features) if feature.name=='SWING_LSTIMESTAMP')
        timestamps = values[0,:,column]
        timestamps = timestamps[torch.isfinite(timestamps)]
        self.assertGreater(len(timestamps),0)
        self.assertTrue(bool((timestamps>torch.finfo(torch.float16).max).all()))

    def test_research_inference_cache_tracks_precision_weights_and_rejects_forward_hooks(self):
        from types import SimpleNamespace
        import torch
        from common.neural_networks.inference import createModel
        from research.core.simulation.nna_inference import ResearchInferenceModel
        from research.core.optimization.market_analysis import MarketAnalysisBuilder
        metadata = dict(formatVersion=2,neuralNetworkType='MLP',nKlines=2,hiddenSize=3,analysisScope='interval',
            inputs=[dict(source='raw',target='kline',field='CLOSEPRICE',normalization='minmax')])
        weights = createModel(metadata).eval()
        model = ResearchInferenceModel(weights,2,'cpu',32)
        context = SimpleNamespace(symbols=('BTC',),max_bytes=4096,precisions={'BTC':{}},analysis_parameters={},
            models={'saved':model},precision=32,prices=torch.zeros((1,4,4)),timestamps=(0,60,120,180))
        history = MarketAnalysisBuilder(context,{'BTC':{}})
        self.assertTrue(history.model_cache_safe(model))
        first = history._prediction_key('BTC',{'nnCode':'saved'})
        self.assertEqual(first,history._prediction_key('BTC',{'nnCode':'saved'}))
        model._input_compute_dtype = torch.float16
        self.assertNotEqual(first,history._prediction_key('BTC',{'nnCode':'saved'}))
        model._input_compute_dtype = torch.float32
        with torch.no_grad():weights.output.bias.add_(.1)
        self.assertNotEqual(first,history._prediction_key('BTC',{'nnCode':'saved'}))
        handle = weights.hidden.register_forward_hook(lambda module,args,result:result)
        try:self.assertFalse(history.model_cache_safe(model))
        finally:handle.remove()
        model.forward = lambda value:value
        self.assertFalse(history.model_cache_safe(model))
        del model.forward
        self.assertTrue(history.model_cache_safe(model))
        weights.train()
        self.assertFalse(history.model_cache_safe(model))
        history.clear()

    def test_engine_price_depth_dtype_and_fp16_request_sma_floor_preserve_large_market_values(self):
        import torch
        from research.core.optimization.market_analysis import MarketAnalysisBuilder
        from research.core.optimization.streaming_market_analysis import StreamingMarketAnalysis
        from research.core.simulation.gpu.pipeline import prepare_market
        from research.core.simulation.gpu.streaming import StreamingAnalysis
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from test_gpu_analysis import marketRows,PRECISIONS
        from test_gpu_indicator_profile import ordinary_scalar_reference
        if not torch.cuda.is_available():self.skipTest('CUDA required')
        raw = {'BTC':marketRows(73)}
        for row in raw['BTC']['kline'].values():
            for column in range(2,6):row[column]+=100000.123456789
        for row in raw['BTC']['depth'].values():
            for column in range(2,14):row[column]+=100000.123456789
        features = (FeatureSpec('raw',0,'kline',5),
            FeatureSpec('average',0,'indicator','SMA','SMA',(('nSamples',5),)),
            FeatureSpec('higher',2,'kline',5),FeatureSpec('time',0,'timestamp',0,closed=False))
        expected_prices = torch.tensor([[row[2:6] for row in raw['BTC']['kline'].values()]],dtype=torch.float64,device='cuda')
        expected_depth = torch.tensor([[row[2:14]+[row[15]] for row in raw['BTC']['depth'].values()]],dtype=torch.float64,device='cuda')
        self.assertFalse(torch.equal(expected_prices,expected_prices.float().double()))
        for magnitude,bits,engine_bits in (('large',16,32),('normal',16,32),('large',32,32),('large',32,64),('large',64,64)):
            with self.subTest(magnitude=magnitude,analysis=bits,engine=engine_bits):
                source=raw if magnitude=='large' else {'BTC':marketRows(73)}
                engine_dtype=torch.float64 if engine_bits==64 else torch.float32
                prices_reference=(expected_prices.to(engine_dtype) if magnitude=='large' else torch.tensor(
                    [[row[2:6] for row in source['BTC']['kline'].values()]],dtype=engine_dtype,device='cuda'))
                depth_reference=(expected_depth.to(engine_dtype) if magnitude=='large' else torch.tensor(
                    [[row[2:14]+[row[15]] for row in source['BTC']['depth'].values()]],dtype=engine_dtype,device='cuda'))
                base = prepare_market(source,{'BTC':PRECISIONS},features,precision=bits,engine_precision=engine_bits,max_bytes=64*2**20)
                context = prepare_market(source,{'BTC':PRECISIONS},features,precision=bits,engine_precision=engine_bits,
                                         include_depth=True,max_bytes=64*2**20)
                history = MarketAnalysisBuilder(context,source)
                stream = StreamingAnalysis({'BTC':PRECISIONS},{'BTC':features},precision=bits,
                    engine_precision=engine_bits,include_depth=True,max_bytes=64*2**20)
                try:
                    self.assertEqual(base.prices.dtype,engine_dtype)
                    self.assertEqual(context.prices.dtype,engine_dtype)
                    self.assertEqual(context.depth.dtype,engine_dtype)
                    torch.testing.assert_close(context.prices,prices_reference,rtol=0,atol=0)
                    torch.testing.assert_close(context.depth,depth_reference,rtol=0,atol=0)
                    if bits==16 and magnitude=='large':
                        # The raw fixture exceeds binary16; the module floor must
                        # prevent its conversion to half before averaging.
                        self.assertTrue(bool(torch.isfinite(context.prices).all()))
                        self.assertTrue(bool(torch.isinf(context.prices.half()).any()))
                    expected = base.build_features({'BTC':features})
                    if bits==16:
                        average=expected[0,:,1]
                        self.assertTrue(bool(torch.isfinite(average).any()))
                        self.assertFalse(bool(torch.isinf(average).any()))
                        scalar,_=ordinary_scalar_reference('SMA',{'nSamples':5},source['BTC'],32,tag=self.id())
                        torch.testing.assert_close(average,scalar['SMA'],rtol=0,atol=0,equal_nan=True)
                        fp32=prepare_market(source,{'BTC':PRECISIONS},features,precision=32,
                            engine_precision=engine_bits,include_depth=True,max_bytes=64*2**20)
                        try:
                            torch.testing.assert_close(expected,fp32.build_features({'BTC':features}),rtol=0,atol=0,equal_nan=True)
                        finally:fp32.clear()
                    torch.testing.assert_close(context.build_features({'BTC':features}),expected,rtol=0,atol=0,equal_nan=True)
                    cached = history.build_features({'BTC':features})
                    self.assertEqual(cached.dtype,torch.float64 if bits==64 else torch.float32)
                    torch.testing.assert_close(cached,expected,rtol=0,atol=0,equal_nan=True)
                    actual = stream.prepare(source)
                    self.assertEqual(actual.features.dtype,cached.dtype)
                    torch.testing.assert_close(actual.prices,prices_reference,rtol=0,atol=0)
                    torch.testing.assert_close(actual.depth,depth_reference,rtol=0,atol=0)
                    torch.testing.assert_close(actual.features,expected,rtol=0,atol=0,equal_nan=True)
                    provider = StreamingMarketAnalysis(source,{'BTC':PRECISIONS},features_by_symbol={'BTC':features},
                        precision=bits,engine_precision=engine_bits,include_depth=True,max_bytes=64*2**20)
                    begin = 0
                    for chunk in provider.iter_chunks(chunk_bars=19):
                        end = begin+len(chunk.timestamps)
                        torch.testing.assert_close(chunk.prices,prices_reference[:,begin:end],rtol=0,atol=0)
                        torch.testing.assert_close(chunk.depth,depth_reference[:,begin:end],rtol=0,atol=0)
                        torch.testing.assert_close(chunk.features,expected[:,begin:end],rtol=0,atol=0,equal_nan=True)
                        begin = end
                        del chunk
                    self.assertEqual(begin,len(base.timestamps))
                finally:
                    stream.clear();history.clear();context.clear();base.clear()

    def test_legacy_nna_prediction_keys_and_direct_inputs_keep_the_feature_interval(self):
        from types import SimpleNamespace
        from unittest import mock
        import torch
        from common.neural_networks.inference import createModel
        from research.core.optimization.market_analysis import MarketAnalysisBuilder
        from research.core.simulation.nna_inference import ResearchInferenceModel
        from research.core.simulation.gpu.pipeline import PreparedMarket
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        model = ResearchInferenceModel(createModel(dict(formatVersion=1,neuralNetworkType='MLP',nKlines=2,hiddenSize=3)).eval(),
                                       2,'cpu',32)
        context = SimpleNamespace(symbols=('BTC',),max_bytes=4096,precisions={'BTC':{}},analysis_parameters={},
            models={'saved':model},precision=32,prices=torch.zeros((1,4,4)),timestamps=(0,60,120,180))
        history = MarketAnalysisBuilder(context,{'BTC':{}})
        features = tuple(FeatureSpec('legacy_'+str(interval),interval,'indicator','NNA','NNA',
                         (('nnCode','saved'),('alpha',.5),('beta',2)),closed=False) for interval in (0,2))
        try:
            parameters = tuple(history._nna_parameters(feature) for feature in features)
            self.assertEqual(tuple(value['_legacy_interval'] for value in parameters),(0,2))
            self.assertNotEqual(history._prediction_key('BTC',parameters[0]),history._prediction_key('BTC',parameters[1]))
            direct = PreparedMarket(context.symbols,context.timestamps,context.prices,{'BTC':{}},context.precisions,
                32,4096,{},context.models,None)
            with mock.patch('research.core.simulation.gpu.nna.precompute_market_nna',
                            return_value={'NNA':torch.zeros(4)}) as scoring, \
                 mock.patch('research.core.simulation.gpu.nna.precompute_market_nna_predictions_many',
                            return_value=[(torch.zeros((4,1)),torch.ones(4,dtype=torch.uint8),
                                           torch.zeros(4,dtype=torch.uint8)) for _ in features]) as prediction:
                direct.build_features({'BTC':features})
            self.assertEqual(tuple(call.args[2]['_legacy_interval'] for call in scoring.call_args_list),(0,2))
            self.assertEqual(tuple(params['_legacy_interval'] for _,params in prediction.call_args.args[1]),(0,2))
            self.assertTrue(all(call.kwargs['predictions'] is not None for call in scoring.call_args_list))
            self.assertTrue(all('_legacy_interval' not in dict(feature.parameters) for feature in features))
        finally:history.clear()

    def test_short_market_keeps_uncompleted_higher_bars_missing_and_rejects_empty_raw(self):
        import torch
        from common import constants
        from research.core.simulation.gpu.analysis import AnalysisCache
        from research.core.simulation.gpu.pipeline import prepare_market
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from research.core.optimization.market_analysis import MarketAnalysisBuilder
        from test_gpu_analysis import marketRows,PRECISIONS
        if not torch.cuda.is_available(): self.skipTest('CUDA required')
        day,hour=constants.KLINE_INTERVAL_ID_1d,constants.KLINE_INTERVAL_ID_1h
        raw={'BTC':marketRows(240)}
        features=(FeatureSpec('daily_sma',day,'indicator','SMA','SMA',(('nSamples',2),)),
            FeatureSpec('daily_close',day,'kline',5),FeatureSpec('daily_closed',day,'closed',0),
            FeatureSpec('hourly_sma',hour,'indicator','SMA','SMA',(('nSamples',2),)))
        for bits in (16,32,64):
            with self.subTest(precision=bits):
                context=prepare_market(raw,{'BTC':PRECISIONS},features,precision=bits,max_bytes=64*1024*1024)
                history=None
                try:
                    state=context.states['BTC']
                    self.assertEqual(state['market'][day]['kline'].shape[0],0)
                    self.assertEqual(len(state['closes'][day]),0)
                    self.assertNotIn(day,state['cache'].market)
                    expected=context.build_features({'BTC':features})
                    self.assertTrue(torch.isnan(expected[0,:,:2]).all().item())
                    self.assertTrue((expected[0,:,2]==0).all().item())
                    self.assertTrue(torch.isnan(expected[0,:119,3]).all().item())
                    self.assertTrue(torch.isfinite(expected[0,119:,3]).all().item())
                    # An unfinished higher candle remains available only to an
                    # explicit forming request; no future completed row is invented.
                    forming=context.prefix('BTC',day,239)['kline']
                    self.assertEqual(forming.shape[0],1)
                    self.assertEqual(forming[-1,5].item(),state['tensors']['kline'][-1,5].item())
                    history=MarketAnalysisBuilder(context,raw)
                    torch.testing.assert_close(history.build_features({'BTC':features}),expected,
                        rtol=0,atol=0,equal_nan=True)
                    with self.assertRaisesRegex(ValueError,'bars >= 1'):
                        AnalysisCache({day:state['market'][day]},PRECISIONS,precision=bits)
                finally:
                    if history is not None: history.clear()
                    context.clear()
        with self.assertRaisesRegex(ValueError,'Raw history is empty'):
            prepare_market({'BTC':{'kline':{}}},{'BTC':PRECISIONS},features)

    def test_prepared_parallel_histories_defer_unused_serial_compile_and_preserve_continuation(self):
        from unittest import mock
        import torch
        from research.core.optimization.market_analysis import PreparedStreamingAnalysis
        from research.core.simulation.gpu import parallel_analysis
        from research.core.simulation.gpu.plugins import get_plugin
        from research.core.simulation.gpu.streaming import IndicatorContinuation, StreamingAnalysis
        from test_gpu_analysis import marketRows, cudaTables, PRECISIONS
        from test_gpu_indicator_profile import settings
        if not torch.cuda.is_available(): self.skipTest('CUDA required')
        self.assertTrue(PreparedStreamingAnalysis.defer_serial_compile)
        self.assertFalse(StreamingAnalysis.defer_serial_compile)
        cases = {code:parameters for code,parameters in settings().items() if code not in ('IVP','NNA')}
        for bits in (32,64):
            tables = cudaTables(marketRows(320,missing=True),precision=bits)
            for code,parameters in cases.items():
                if not get_plugin(code).PARALLEL: continue
                with self.subTest(precision=bits,analysis=code):
                    actual = IndicatorContinuation(code,parameters,PRECISIONS,precision=bits,device='cuda',
                        max_bytes=64*1024*1024,first_batch_bars=160,defer_serial_compile=True)
                    self.assertIsNone(actual.kernel.serial)
                    self.assertIsNone(actual.kernel.stages)
                    reference = IndicatorContinuation(code,parameters,PRECISIONS,precision=bits,device='cuda',
                        max_bytes=64*1024*1024)
                    reference.kernel = reference.kernel.serial
                    begin = 0
                    with mock.patch.object(parallel_analysis,'compile_kernel',wraps=parallel_analysis.compile_kernel) as compile_calls:
                        for end in (160,161,162,320):
                            chunk = {name:value[begin:end] for name,value in tables.items()}
                            expected = reference.advance(chunk)
                            values = actual.advance(chunk)
                            serial_calls = [call for call in compile_calls.call_args_list
                                            if call.args[1] == 'generate_analysis']
                            self.assertEqual(len(serial_calls),int(end>160))
                            for field in expected:
                                torch.testing.assert_close(values[field],expected[field],rtol=0,atol=0,equal_nan=True)
                            for name in ('state','output_tail'):
                                torch.testing.assert_close(getattr(actual,name),getattr(reference,name),rtol=0,atol=0,equal_nan=True)
                            for name in actual.tail:
                                torch.testing.assert_close(actual.tail[name],reference.tail[name],rtol=0,atol=0,equal_nan=True)
                            self.assertEqual(actual.processed,reference.processed)
                            begin = end

    def test_indicator_constants_on_nondefault_stream_own_their_pinned_input(self):
        import torch
        from research.core.simulation.gpu.streaming_work import stage_values
        if not torch.cuda.is_available(): self.skipTest('CUDA required')
        caller = torch.cuda.current_stream()
        worker = torch.cuda.Stream(device=caller.device)
        for dtype in (torch.float32,torch.float64):
            original = torch.tensor([.02,14.,float('nan'),-1.,0.],dtype=dtype)
            expected = original.clone()
            with torch.cuda.stream(worker):
                actual = stage_values(original,dtype=dtype,device=worker.device)
                original.fill_(123.)
                # Released pinned staging may be reused only after its copy.
                for _ in range(8):
                    torch.empty_like(original,pin_memory=True).fill_(-99.)
            caller.wait_stream(worker)
            actual.record_stream(caller)
            torch.testing.assert_close(actual.cpu(),expected,rtol=0,atol=0,equal_nan=True)

    def test_ivp_profile_tiles_bound_work_and_reuse_stable_grid_capacity(self):
        from unittest import mock
        import torch
        from research.core.simulation.gpu.ivp import StreamingIVP
        from research.core.simulation.gpu import streaming_ivp
        if not torch.cuda.is_available():self.skipTest('CUDA required')
        parameters=dict(nSamples=30,gammaFactor=.1,deltaFactor=1.,prominence=.01,distance=2,height=0.)
        rows=torch.zeros((600,11),device='cuda',dtype=torch.float64)
        rows[:,2:6]=torch.tensor([100.,101.,99.,100.],device='cuda',dtype=torch.float64)
        rows[:,7]=1.
        engines=[StreamingIVP(parameters,{'price':2},precision=64,device='cuda',max_bytes=1<<20) for _ in range(2)]
        launches=[];layouts=[]
        original_compile=streaming_ivp.compile_kernel
        original_descriptors=streaming_ivp._descriptors
        def compile_observed(source,name,**kwargs):
            kernel=original_compile(source,name,**kwargs)
            def launch(grid,block,args):
                if name=='ivp_group_prepare':launches.append(grid)
                return kernel(grid,block,args)
            return launch
        def descriptors(items):
            layouts.extend((item['capacity'],item['tile'],item['span']) for item in items if 'capacity' in item)
            return original_descriptors(items)
        with mock.patch.object(streaming_ivp,'compile_kernel',side_effect=compile_observed),mock.patch.object(streaming_ivp,'_descriptors',side_effect=descriptors):
            results=streaming_ivp.advance_ivp_many([(engine,{'kline':rows}) for engine in engines])
        self.assertTrue(launches)
        self.assertTrue(all(grid==2 for grid in launches))
        self.assertLess(len(launches),(600+26)//27)
        self.assertTrue(all(span*capacity*(85+64)<=8000000 for capacity,tile,span in layouts))
        self.assertTrue(all(tile<=64 for capacity,tile,span in layouts))
        torch.testing.assert_close(engines[0].previous_profile,engines[1].previous_profile,rtol=0,atol=0)
        for field in results[0]:
            torch.testing.assert_close(results[0][field],results[1][field],rtol=0,atol=0,equal_nan=True)

    def test_ivp_fp16_floor_and_staged_tiles_preserve_fp32_fp64_profiles_and_state(self):
        import torch
        from research.core.simulation.gpu.ivp import StreamingIVP
        from test_gpu_simulation import GPUSimulationTests
        from test_gpu_analysis import marketRows,cudaTables,PRECISIONS
        if not torch.cuda.is_available():self.skipTest('CUDA required')
        table=cudaTables(marketRows(400,missing=True))['kline']
        parameters=dict(nSamples=5,gammaFactor=.05,deltaFactor=1.,prominence=.01,distance=2,height=0.)
        for bits in (16,32,64):
            with self.subTest(precision=bits):
                actual=StreamingIVP(parameters,PRECISIONS,precision=bits,device='cuda',max_bytes=64*1024*1024)
                self.assertEqual(actual.precision,64 if bits==64 else 32)
                for begin,end in ((0,171),(171,400)):
                    expected,profile,division,state=GPUSimulationTests._ivp_legacy_reference(table[:end],parameters,
                        digits=PRECISIONS['price'],precision=bits)
                    values=actual.advance({'kline':table[begin:end]})
                    for field in expected:
                        torch.testing.assert_close(values[field],expected[field][begin:end],rtol=0,atol=0,equal_nan=True)
                    torch.testing.assert_close(actual.metadata_state,state,rtol=0,atol=0,equal_nan=True)
                    torch.testing.assert_close(actual.tail,table[end-actual.lookback:end],rtol=0,atol=0,equal_nan=True)
                    torch.testing.assert_close(actual.previous_profile,profile,rtol=0,atol=0,equal_nan=True)
                    torch.testing.assert_close(actual.profile_metadata,torch.tensor([division,len(profile)],device='cuda',dtype=torch.float64),rtol=0,atol=0)
                    self.assertEqual(actual.processed,end)
                    self.assertEqual(actual._division,division)

    def test_ivp_parallel_grid_metadata_and_shared_contributions_match_original_kernels(self):
        import ctypes
        from unittest import mock
        import torch
        from research.core.simulation.gpu.ivp import StreamingIVP,_source
        from research.core.simulation.gpu import streaming_ivp
        from research.core.simulation.gpu.runtime import compile_kernel
        from test_gpu_simulation import GPUSimulationTests
        from test_gpu_analysis import marketRows,cudaTables,PRECISIONS
        if not torch.cuda.is_available():self.skipTest('CUDA required')
        rows=marketRows(257,missing=True)
        for index,row in enumerate(rows['kline'].values()):
            factor=(1.,1.7,.6)[(index//17)%3]
            for column in range(2,6):
                if row[column] is not None:row[column]*=factor
        rows['kline'][31*60][7]=-5.
        table=cudaTables(rows)['kline']
        parameters=dict(nSamples=5,gammaFactor=.05,deltaFactor=1.,prominence=.01,distance=2,height=0.)
        for bits in (16,32,64):
            with self.subTest(precision=bits):
                actual=StreamingIVP(parameters,PRECISIONS,precision=bits,device='cuda',max_bytes=64*1024*1024)
                original_metadata=compile_kernel(_source(bits),'ivp_stream_metadata',device=table.device)
                divisions=[]
                for begin,end in ((0,129),(129,257)):
                    expected_metadata=torch.empty((end-begin,3),dtype=torch.float64,device='cuda')
                    expected_state=actual.metadata_state.clone()
                    original_metadata(1,1,(table[begin:end],expected_metadata,expected_state,
                        *(ctypes.c_int(value) for value in (end-begin,table.shape[1],actual.samples,actual.digits)),ctypes.c_double(actual.gamma)))
                    captured=[];original_descriptors=streaming_ivp._descriptors
                    def descriptors(items):
                        captured.extend(items)
                        return original_descriptors(items)
                    with mock.patch.object(streaming_ivp,'_descriptors',side_effect=descriptors):
                        values=actual.advance({'kline':table[begin:end]})
                    torch.testing.assert_close(captured[0]['metadata'],expected_metadata,rtol=0,atol=0,equal_nan=True)
                    torch.testing.assert_close(actual.metadata_state,expected_state,rtol=0,atol=0,equal_nan=True)
                    divisions.append(expected_metadata[:,0].cpu())
                    expected,profile,division,state=GPUSimulationTests._ivp_legacy_reference(table[:end],parameters,
                        digits=PRECISIONS['price'],precision=bits)
                    for field in expected:
                        torch.testing.assert_close(values[field],expected[field][begin:end],rtol=0,atol=0,equal_nan=True)
                    torch.testing.assert_close(actual.previous_profile,profile,rtol=0,atol=0,equal_nan=True)
                    torch.testing.assert_close(actual.tail,table[end-actual.lookback:end],rtol=0,atol=0,equal_nan=True)
                    torch.testing.assert_close(actual.metadata_state,state,rtol=0,atol=0,equal_nan=True)
                    torch.testing.assert_close(actual.profile_metadata,torch.tensor([division,len(profile)],device='cuda',dtype=torch.float64),rtol=0,atol=0)
                    self.assertEqual(actual.processed,end)
                    self.assertEqual(actual._division,division)
                grid=torch.cat(divisions);grid=grid[grid>0]
                self.assertTrue(bool((grid[1:]==grid[:-1]).any()))
                self.assertTrue(bool((grid[1:]!=grid[:-1]).any()))
                values=actual.preview({'kline':table[80:86]})
                for index,row in enumerate(table[80:86]):
                    expected=GPUSimulationTests._ivp_legacy_reference(row[None],parameters,previous=actual.previous_profile,
                        division=actual._division,state=actual.metadata_state,tail=actual.tail,digits=PRECISIONS['price'],precision=bits)[0]
                    for field in expected:
                        torch.testing.assert_close(values[field][index],expected[field][0],rtol=0,atol=0,equal_nan=True)

    def test_ivp_parallel_preview_matches_independent_advance_without_commit(self):
        from unittest import mock
        import torch
        from research.core.simulation.gpu.ivp import StreamingIVP
        from research.core.simulation.gpu import streaming_ivp
        from test_gpu_simulation import GPUSimulationTests
        from test_gpu_analysis import marketRows,cudaTables,PRECISIONS
        if not torch.cuda.is_available():self.skipTest('CUDA required')
        table=cudaTables(marketRows(80,missing=True))['kline']
        parameters=dict(nSamples=5,gammaFactor=.1,deltaFactor=1.,prominence=.01,distance=2,height=0.)
        for bits in (16,32,64):
            with self.subTest(precision=bits):
                engine=StreamingIVP(parameters,PRECISIONS,precision=bits,device='cuda',max_bytes=64*1024*1024)
                warmup=engine.preview({'kline':table[:4]})
                self.assertTrue(all(bool(torch.isnan(value).all()) for value in warmup.values()))
                engine.advance({'kline':table[:40]})
                state={name:getattr(engine,name).clone() for name in ('metadata_state','tail','previous_profile','profile_metadata')}
                processed,division=engine.processed,engine._division
                rows=table[40:56].clone();rows[3,2:11]=float('nan')
                expected={f'NB{i}':[] for i in range(10)}
                for row in rows:
                    result=GPUSimulationTests._ivp_legacy_reference(row[None],parameters,previous=engine.previous_profile,
                        division=division,state=engine.metadata_state,tail=engine.tail,digits=PRECISIONS['price'],precision=bits)[0]
                    for field in expected:expected[field].append(result[field][0])
                expected={field:torch.stack(values) for field,values in expected.items()}
                values=engine.preview({'kline':rows})
                self.assertTrue(any(bool(torch.isfinite(value).any()) for value in expected.values()))
                for field in expected:
                    torch.testing.assert_close(values[field],expected[field],rtol=0,atol=0,equal_nan=True)
                engine.max_bytes=32768
                original=streaming_ivp._run_group
                with mock.patch.object(streaming_ivp,'_run_group',side_effect=lambda requests,preview,tile_limit:original(requests,preview,1)):
                    bounded=engine.preview({'kline':rows})
                for field in expected:
                    torch.testing.assert_close(bounded[field],expected[field],rtol=0,atol=0,equal_nan=True)
                for name,value in state.items():
                    torch.testing.assert_close(getattr(engine,name),value,rtol=0,atol=0,equal_nan=True)
                self.assertEqual((engine.processed,engine._division),(processed,division))
                engine.max_bytes=1
                with self.assertRaisesRegex(ValueError,'max_bytes'):
                    engine.preview({'kline':rows})

    def test_streaming_work_reuses_instance_pool_without_nested_workers(self):
        from contextlib import nullcontext
        from types import SimpleNamespace
        from unittest import mock
        from research.core.simulation.gpu.streaming_work import run_work
        owner = SimpleNamespace(device='cuda:0')
        caller,first,second = mock.Mock(),mock.Mock(),mock.Mock()
        state = {'engines':{},'intervals':{}}
        seen = []
        def nested():
            run_work(owner,[lambda:seen.append('a'),lambda:seen.append('b')],{},state,pool_name='_higher_streams')
        with mock.patch('torch.cuda.Stream',side_effect=[first,second]) as create, \
             mock.patch('torch.cuda.current_stream',return_value=caller), \
             mock.patch('torch.cuda.stream',side_effect=lambda stream:nullcontext()):
            for repeat in range(2):
                run_work(owner,[nested,lambda:seen.append('c')],{},state)
            self.assertEqual(create.call_count,2)
        self.assertEqual(seen,['a','b','c']*2)
        self.assertFalse(hasattr(owner,'_higher_streams'))
        self.assertEqual(owner._work_depth,0)

    def test_module_history_cache_is_bounded_and_cancellable(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import torch
        from research.core.optimization.market_analysis import MarketAnalysisBuilder
        from research.core.optimization.parameter_optimizer import OptimizationCancelled
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        context = SimpleNamespace(symbols=('BTC',),max_bytes=4096,precisions={'BTC':{}},analysis_parameters={},precision=32,
            prices=torch.zeros((1,4,4)),timestamps=(0,60,120,180))
        feature = FeatureSpec('close',0,'kline',5)
        history = MarketAnalysisBuilder(context, {'BTC':{}})
        class Engine:
            def __init__(self,*args,**kwargs): pass
            def prepare(self,raw): return SimpleNamespace(features=torch.arange(4.)[None,:,None])
            def clear(self): pass
        with patch('research.core.optimization.market_analysis.PreparedStreamingAnalysis',side_effect=Engine) as engine:
            first = history.build_features({'BTC':(feature,)})
            second = history.build_features({'BTC':(feature,)})
            self.assertTrue(torch.equal(first,second))
            self.assertEqual(engine.call_count,1)
            self.assertEqual((history.hits,history.misses),(1,1))
            with self.assertRaises(OptimizationCancelled):
                history.build_features({'BTC':(feature,)},should_stop=lambda:True)
        history.cache_limit=0
        history._remember(('evict',),torch.ones(10))
        self.assertEqual(history.nbytes,0)
        history.clear()
        self.assertEqual(len(history.entries),0)
        self.assertEqual(history.entry_fields,{})

    def test_module_history_selected_fields_order_extension_and_budget(self):
        from dataclasses import replace
        from types import SimpleNamespace
        from unittest.mock import patch
        import torch
        from research.core.optimization.market_analysis import MarketAnalysisBuilder
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        context = SimpleNamespace(symbols=('BTC','ETH'),max_bytes=4096,
            precisions={'BTC':{},'ETH':{}},analysis_parameters={},precision=32,
            prices=torch.zeros((2,4,4)),timestamps=(0,60,120,180))
        history = MarketAnalysisBuilder(context, {'BTC':{},'ETH':{}})
        calls, cleared = [], []
        class Engine:
            def __init__(self,context,symbol,features,max_bytes):
                self.symbol,self.features = symbol,features
                calls.append((symbol,tuple(feature.field for feature in features)))
            def prepare(self,raw):
                # Return a view of wider storage to exercise compact ownership.
                base = torch.empty((4,len(self.features)+3))
                for index, feature in enumerate(self.features):
                    base[:,index] = (100 if self.symbol == 'ETH' else 0) + feature.field
                return SimpleNamespace(features=base[:,:len(self.features)][None])
            def clear(self): cleared.append(self.symbol)
        feature = FeatureSpec('close',0,'kline',5)
        def build(fields):
            features = tuple(replace(feature,name=str(index),field=field) for index,field in enumerate(fields))
            # Mapping insertion order must not reorder the prepared symbols.
            return history.build_features({'ETH':features,'BTC':features})
        with patch('research.core.optimization.market_analysis.PreparedStreamingAnalysis',side_effect=Engine):
            first = build((5,5))
            torch.testing.assert_close(first[:,:,0],torch.tensor([[5.]*4,[105.]*4]))
            torch.testing.assert_close(first[:,:,0],first[:,:,1])
            self.assertEqual(len(calls),2)
            self.assertEqual(history.nbytes,2*4*4)
            build((7,5))
            self.assertEqual(calls[-2:],[('BTC',(5,7)),('ETH',(5,7))])
            expected = torch.tensor([[[7.,5.]]*4,[[107.,105.]]*4])
            torch.testing.assert_close(build((7,5)),expected)
            build((5,))
            self.assertEqual(len(calls),4)
            # Returned tensors cannot mutate histories used by later groups.
            first.fill_(-1)
            torch.testing.assert_close(build((7,5)),expected)
            for values in history.entries.values():
                self.assertEqual(values.untyped_storage().nbytes(),values.numel()*values.element_size())
            # Oversized new histories preserve smaller reusable entries.
            history._remember(('oversized',),torch.empty(history.cache_limit//4+1))
            self.assertEqual(len(history.entries),2)
            history.cache_limit=0
            before=len(calls)
            torch.testing.assert_close(build((7,5,7)),expected[:,:,[0,1,0]])
            self.assertEqual(len(calls),before)  # Existing entries remain valid until eviction.
            history._remember(('trim',),torch.ones(1))
            before=len(calls)
            torch.testing.assert_close(build((7,5,7)),expected[:,:,[0,1,0]])
            self.assertEqual(len(calls),before+2)
            self.assertEqual(history.nbytes,0)
            self.assertEqual(history.entry_fields,{})
            self.assertEqual(len(cleared),len(calls))
        history.clear()

    def test_module_history_nna_reuses_predictions_with_exact_scores_and_dependency_isolation(self):
        from dataclasses import replace
        from unittest.mock import patch
        import torch
        from research.core.optimization.market_analysis import MarketAnalysisBuilder
        from research.core.optimization.parameter_optimizer import OptimizationCancelled
        from research.core.simulation.gpu.nna import precompute_market_nna
        from research.core.simulation.gpu.pipeline import prepare_market
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from test_gpu_analysis import marketRows
        if not torch.cuda.is_available(): self.skipTest('CUDA required')
        class Model:
            def getDevice(self): return 'cuda'
            def getNKlines(self): return 4
            def getInputs(self): return [
                {'source':'raw','target':'kline','field':'CLOSEPRICE','normalization':'minmax'},
                {'source':'analysis','target':'SMA_0','intervalID':0,'field':'SMA','normalization':'maxabs'}]
            def forward(self,inputData): return torch.sigmoid(inputData.mean(dim=(1,2)))[:,None]
        model = Model()
        raw = {'BTC':marketRows(257,missing=True)}
        feature = FeatureSpec('score',0,'indicator','NNA','NNA',(('nnCode','saved'),),closed=False)
        context = prepare_market(raw,{'BTC':{'price':8,'quantity':8,'quote':8}},(feature,),
            precision=32,max_bytes=128*1024*1024,models={'saved':model},
            analysis_parameters={'BTC':{0:{'SMA_0':{'nSamples':3}}}})
        history = MarketAnalysisBuilder(context,raw)
        def build(alpha,beta):
            selected = replace(feature,parameters=(('nnCode','saved'),('alpha',alpha),('beta',beta)))
            expected = precompute_market_nna(context,'BTC',dict(selected.parameters))['NNA']
            with patch.object(model,'forward',wraps=model.forward) as forward:
                actual = history.build_features({'BTC':(selected,)})[0,:,0]
            if forward.call_count:
                self.assertEqual([call.kwargs['inputData'].shape[0] for call in forward.call_args_list],[128,128,1])
            torch.testing.assert_close(actual,expected,rtol=0,atol=0,equal_nan=True)
            self.assertLessEqual(history.nbytes,history.cache_limit)
            return forward.call_count
        try:
            self.assertEqual(build(.5,2),3)
            self.assertEqual(build(.7,3),0)
            self.assertEqual(history.inference_hits,1)
            self.assertEqual(history.inference_misses,1)
            context.analysis_parameters['BTC'][0]['SMA_0']['nSamples']=5
            self.assertEqual(build(.7,3),3)
            # Unrelated analysis settings do not invalidate the input prediction.
            context.analysis_parameters['BTC'][0]['EMA_0']={'nSamples':9}
            self.assertEqual(build(.7,3),0)
            self.assertEqual(build(.6,4),0)
            # A replacement model must not reuse the previous model's prediction.
            model = Model()
            context.models['saved']=model
            self.assertEqual(build(.6,4),3)
            history.clear()
            self.assertEqual(history.nbytes,0)
            self.assertEqual(history.entries,{})
            # Cancellation during inference must not publish a partial cache.
            history = MarketAnalysisBuilder(context,raw)
            with patch.object(model,'forward',wraps=model.forward) as forward:
                with self.assertRaises(OptimizationCancelled):
                    history.build_features({'BTC':(feature,)},should_stop=lambda:forward.call_count>0)
            self.assertEqual(history.entries,{})
            self.assertEqual(history.nbytes,0)
        finally:
            history.clear()
            context.clear()

    def test_nna_optimizer_groups_symbols_without_prefilling_other_candidate_dependencies(self):
        from copy import deepcopy
        from dataclasses import replace
        from unittest.mock import patch
        import torch
        from research.core.optimization.market_analysis import MarketAnalysisBuilder
        from research.core.simulation.gpu.nna import precompute_market_nna
        from research.core.simulation.gpu.pipeline import prepare_market
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from test_gpu_analysis import marketRows
        if not torch.cuda.is_available(): self.skipTest('CUDA required')
        class Model:
            optimization_cache_safe = True
            def __init__(self, bias): self.bias = bias
            def getDevice(self): return 'cuda'
            def getNKlines(self): return 4
            def getInputs(self): return [dict(source='analysis',target='SMA_0',intervalID=0,
                                             field='SMA',normalization='maxabs')]
            def forward(self,inputData): return torch.sigmoid(inputData.mean(dim=(1,2))+self.bias)[:,None]
        models = {'shared':Model(0.),'isolated':Model(.25)}
        first = FeatureSpec('first',0,'indicator','NNA','NNA',(('nnCode','shared'),),closed=False)
        second = replace(first,name='second',parameters=(('nnCode','shared'),('alpha',.7),('beta',3)))
        third = replace(first,name='other',parameters=(('nnCode','isolated'),))
        requested = {symbol:(first,second,third) for symbol in ('BTC','ETH')}
        raw = {symbol:marketRows(17,missing=True) for symbol in requested}
        settings = {symbol:{0:{'SMA_0':dict(nSamples=3)}} for symbol in requested}
        changed = deepcopy(settings)
        for symbol in changed: changed[symbol][0]['SMA_0']['nSamples'] = 7
        context = prepare_market(raw,{symbol:{'price':8,'quantity':8,'quote':8} for symbol in raw},
            (first,second,third),precision=32,max_bytes=128*1024*1024,models=models,analysis_parameters=settings)
        history = MarketAnalysisBuilder(context,raw)
        def reference(features):
            return torch.stack([torch.stack([precompute_market_nna(context,symbol,dict(feature.parameters))['NNA']
                for feature in features[symbol]],dim=-1) for symbol in context.symbols])
        try:
            with patch.object(models['shared'],'forward',wraps=models['shared'].forward) as shared, \
                 patch.object(models['isolated'],'forward',wraps=models['isolated'].forward) as isolated:
                history.prefetch(((requested,changed),))
                self.assertEqual((shared.call_count,isolated.call_count),(0,0))
            self.assertEqual(context.analysis_parameters,settings)
            self.assertFalse(any(key[0]=='nna_predictions' for key in history.entries))
            for parameters in (settings,changed):
                context.analysis_parameters = parameters
                expected = reference(requested)
                with patch.object(models['shared'],'forward',wraps=models['shared'].forward) as shared, \
                     patch.object(models['isolated'],'forward',wraps=models['isolated'].forward) as isolated:
                    actual = history.build_features(requested)
                torch.testing.assert_close(actual,expected,rtol=0,atol=0,equal_nan=True)
                self.assertEqual([call.kwargs['inputData'].shape[0] for call in shared.call_args_list],[34])
                self.assertEqual([call.kwargs['inputData'].shape[0] for call in isolated.call_args_list],[34])
                with patch.object(models['shared'],'forward',side_effect=AssertionError('Shared predictions recomputed')), \
                     patch.object(models['isolated'],'forward',side_effect=AssertionError('Isolated predictions recomputed')):
                    torch.testing.assert_close(history.build_features(requested),expected,rtol=0,atol=0,equal_nan=True)
            coefficients = {symbol:(replace(first,parameters=(('nnCode','shared'),('alpha',.6),('beta',4))),)
                            for symbol in requested}
            expected = reference(coefficients)
            with patch.object(models['shared'],'forward',side_effect=AssertionError('Coefficients repeated inference')):
                torch.testing.assert_close(history.build_features(coefficients),expected,rtol=0,atol=0,equal_nan=True)
            self.assertLessEqual(history.nbytes,history.cache_limit)
        finally:
            history.clear()
            context.clear()

    def test_streamed_histories_match_full_prefix_reference_and_reuse_other_parameters(self):
        import torch
        from dataclasses import replace
        from research.core.optimization.market_analysis import MarketAnalysisBuilder
        from research.core.simulation.gpu.pipeline import prepare_market
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from test_gpu_analysis import marketRows
        if not torch.cuda.is_available():
            self.skipTest('CUDA required')
        tables = marketRows(180,missing=True)
        # Start in a partial higher candle; include its first and last prefixes.
        tables = {name:{stamp:row for stamp,row in rows.items() if stamp >= 60} for name,rows in tables.items()}
        features = (FeatureSpec('raw',0,'indicator','SMA','SMA',(('nSamples',3),)),
            FeatureSpec('closed',1,'indicator','SMA','SMA',(('nSamples',3),)),
            FeatureSpec('forming',1,'indicator','SMA','SMA',(('nSamples',3),),closed=False),
            FeatureSpec('volume',1,'kline',7,closed=False))
        context = prepare_market({'BTC':tables},{'BTC':{'price':8,'quantity':8,'quote':8}},features,
            precision=32,max_bytes=128*1024*1024)
        history = MarketAnalysisBuilder(context,{'BTC':tables})
        try:
            reference = context.build_features({'BTC':features})
            actual = history.build_features({'BTC':features})
            torch.testing.assert_close(actual,reference,rtol=0,atol=0,equal_nan=True)
            misses = history.misses
            changed = (replace(features[0],parameters=(('nSamples',5),)), *features[1:])
            actual = history.build_features({'BTC':changed})
            torch.testing.assert_close(actual,context.build_features({'BTC':changed}),rtol=0,atol=0,equal_nan=True)
            self.assertEqual(history.misses,misses+1)
            self.assertGreaterEqual(history.hits,3)
            self.assertLessEqual(history.nbytes,history.cache_limit)
        finally:
            history.clear()
            context.clear()

    def test_combined_scheduler_matches_streaming_and_is_fresh_for_each_group(self):
        import torch
        from research.core.optimization.market_analysis import MarketAnalysisBuilder
        from research.core.simulation.gpu.pipeline import prepare_market
        from research.core.simulation.gpu.strategy_registry import FeatureSpec, CombinedSpec, StrategyRegistry
        from research.core.simulation.gpu.streaming_combined import CombinedStreamingAnalysis
        from test_gpu_analysis import marketRows
        if not torch.cuda.is_available(): self.skipTest('CUDA required')
        from common import constants
        registry = StrategyRegistry()
        def generate(timestamp,dataRaw,dataAggregated,dataCombined,scale):
            row = next(reversed(dataRaw['kline'].values()))
            return {'value':row[constants.KLINDEX_CLOSEPRICE] * scale}
        registry.register_combined(CombinedSpec('Echo',('value',),generate))
        configuration = {'VIEW':{'analysisType':'Echo','minInterval':90,'dependencies':[
            {'source':'raw','target':'kline','referenceLength':1}],'params':{'scale':1.0}},
            'MODEL':{'analysisType':'NNA','nnCode':'saved','alpha':.5,'beta':2}}
        class Model:
            def getAnalysisScope(self): return 'combined'
            def getDevice(self): return 'cuda'
            def getMinInterval(self): return 90
            def getNKlines(self): return 2
            def getInputs(self): return [dict(source='combined',target='VIEW',field='value',normalization='minmax')]
            def forward(self,inputData): return inputData[:,-1,:1] * .25 + .5
        models = {'saved':Model()}
        features = {'BTC':(FeatureSpec('combined',0,'combined','value','VIEW'),
                           FeatureSpec('score',0,'combined','NNA','MODEL'))}
        raw, precisions = {'BTC':marketRows(12)}, {'BTC':{'price':8,'quantity':8,'quote':8}}
        context = prepare_market(raw,precisions,features['BTC'],models=models,precision=32,max_bytes=128*1024*1024)
        history = MarketAnalysisBuilder(context,raw,registry=registry,combined={'BTC':configuration})
        try:
            baseline = CombinedStreamingAnalysis(precisions,features,configuration={'BTC':configuration},registry=registry,
                models=models,precision=32,max_bytes=128*1024*1024)
            try: expected = baseline.prepare(raw).features
            finally: baseline.clear()
            actual = history.build_features(features)
            torch.testing.assert_close(actual,expected,rtol=0,atol=0,equal_nan=True)
            again = history.build_features(features)
            torch.testing.assert_close(again,expected,rtol=0,atol=0,equal_nan=True)
            self.assertGreater(history.hits,0)
            history.combined['BTC']['VIEW']['params']['scale']=2.0
            doubled = history.build_features(features)
            torch.testing.assert_close(doubled[:,:,0],expected[:,:,0]*2,rtol=0,atol=0,equal_nan=True)
        finally:
            history.clear()
            context.clear()

    def test_pure_combined_histories_and_predictions_reuse_only_actual_dependencies(self):
        from dataclasses import replace
        from unittest import mock
        import torch
        from research.core.optimization.market_analysis import MarketAnalysisBuilder
        from research.core.simulation.gpu.pipeline import prepare_market
        from research.core.simulation.gpu.strategy_registry import FeatureSpec, CombinedSpec, StrategyRegistry
        from research.core.simulation.gpu.streaming_combined import CombinedStreamingAnalysis
        from test_gpu_analysis import marketRows
        if not torch.cuda.is_available():self.skipTest('CUDA required')
        calls = []
        def generate(timestamp,dataRaw,dataAggregated,dataCombined,scale):
            calls.append(timestamp)
            return {'value':next(reversed(dataRaw['kline'].values()))[5]*scale}
        generate.optimization_cache_safe = True
        class Model:
            optimization_cache_safe = True
            optimization_cache_version = 0
            def __init__(self):self.calls = 0
            def getAnalysisScope(self):return 'combined'
            def getDevice(self):return 'cuda'
            def getMinInterval(self):return 90
            def getNKlines(self):return 2
            def getInputs(self):return [dict(source='combined',target='VIEW',field='value',normalization='minmax')]
            def forward(self,inputData):
                self.calls += 1
                return inputData[:,-1,:1]*.25+.5
        model = Model()
        registry = StrategyRegistry()
        registry.register_combined(CombinedSpec('Echo',('value',),generate))
        configuration = {'VIEW':{'analysisType':'Echo','minInterval':90,'dependencies':[
            {'source':'raw','target':'kline','referenceLength':1}],'params':{'scale':1.}},
            'OTHER':{'analysisType':'Echo','minInterval':90,'dependencies':[
                {'source':'raw','target':'kline','referenceLength':1}],'params':{'scale':3.}},
            'MODEL':{'analysisType':'NNA','nnCode':'saved','alpha':.5,'beta':2}}
        features = (FeatureSpec('ordinary',0,'indicator','SMA','SMA',(('nSamples',3),)),
                    FeatureSpec('view',0,'combined','value','VIEW'),FeatureSpec('model',0,'combined','NNA','MODEL'),
                    FeatureSpec('other',0,'combined','value','OTHER'))
        raw, precisions = {'BTC':marketRows(16)}, {'BTC':{'price':8,'quantity':8,'quote':8}}
        context = prepare_market(raw,precisions,features,models={'saved':model},precision=32,max_bytes=128*1024*1024)
        history = MarketAnalysisBuilder(context,raw,registry=registry,combined={'BTC':configuration})
        def reference(selected):
            engine = CombinedStreamingAnalysis(precisions,{'BTC':selected},configuration={'BTC':configuration},
                registry=registry,models={'saved':model},precision=32,max_bytes=128*1024*1024)
            try:return engine.prepare(raw).features
            finally:engine.clear()
        try:
            expected = reference(features)
            actual = history.build_features({'BTC':features})
            torch.testing.assert_close(actual,expected,rtol=0,atol=0,equal_nan=True)
            previous = len(calls),model.calls
            torch.testing.assert_close(history.build_features({'BTC':features}),expected,rtol=0,atol=0,equal_nan=True)
            self.assertEqual((len(calls),model.calls),previous)
            context.analysis_parameters = {'BTC':{0:{'EMA_0':{'nSamples':9}}}}
            changed = (replace(features[0],parameters=(('nSamples',5),)),*features[1:])
            actual = history.build_features({'BTC':changed})
            self.assertEqual((len(calls),model.calls),previous)
            torch.testing.assert_close(actual,reference(changed),rtol=0,atol=0,equal_nan=True)
            configuration['MODEL']['alpha'],configuration['MODEL']['beta'] = .7,3
            previous = len(calls),model.calls
            pool = history._streams
            seen = []
            original = CombinedStreamingAnalysis._prepare_symbol
            def observed(engine,*args,**kwargs):
                seen.append(torch.cuda.current_stream(engine.device).cuda_stream)
                return original(engine,*args,**kwargs)
            with mock.patch.object(CombinedStreamingAnalysis,'_prepare_symbol',new=observed):
                actual = history.build_features({'BTC':changed})
            self.assertEqual((len(calls),model.calls),previous)
            self.assertGreater(history.combined_inference_hits,0)
            torch.testing.assert_close(actual,reference(changed),rtol=0,atol=0,equal_nan=True)
            configuration['OTHER']['params']['scale'] = 4.
            previous = model.calls
            with mock.patch.object(CombinedStreamingAnalysis,'_prepare_symbol',new=observed):
                actual = history.build_features({'BTC':changed})
            self.assertEqual(model.calls,previous)
            self.assertIs(history._streams,pool)
            self.assertEqual(seen,[pool[0].cuda_stream,pool[0].cuda_stream])
            torch.testing.assert_close(actual,reference(changed),rtol=0,atol=0,equal_nan=True)
            model.optimization_cache_version = 1
            previous = model.calls
            history.build_features({'BTC':changed})
            self.assertGreater(model.calls,previous)
            peer = MarketAnalysisBuilder(context,raw,registry=registry,combined={'BTC':configuration})
            try:
                torch.testing.assert_close(peer.build_features({'BTC':changed}),reference(changed),rtol=0,atol=0,equal_nan=True)
                self.assertIs(peer._streams,history._streams)
            finally:
                peer.clear()
            # Unmarked custom models retain a fresh scheduler and inference.
            model.optimization_cache_safe = False
            previous = model.calls
            history.build_features({'BTC':changed})
            self.assertGreater(model.calls,previous)
            self.assertLessEqual(history.nbytes,history.cache_limit)
        finally:
            history.clear(); context.clear()

    def test_selected_precision_uses_safe_market_buffers(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import torch
        from research.core.cli import gpu_market
        from research.core.simulation.gpu import pipeline,strategy_registry,precision
        spec=SimpleNamespace(features=(),input_kind='features',build=lambda project:'strategy')
        config=SimpleNamespace(price_precision=1,quantity_precision=3,quote_precision=8)
        output=SimpleNamespace(prices=torch.ones((1,2,4)),features=torch.ones((1,2,0)))
        job={'project':'.','kind':'simulation','configs':[config],'input':{'strategy':'mock_strategy',
            'symbols':{'BTCUSDT':{}},'data':{'market':{'simulationRange':[0,120]}}}}
        with patch.object(strategy_registry,'load_registry',return_value=SimpleNamespace(resolve=lambda name:spec)),\
             patch.object(gpu_market,'fetch_rows',return_value={0:(0,59),60:(60,119)}),\
             patch.object(pipeline,'build_analysis',return_value=output) as build,\
             patch.object(precision,'DATATYPE_PRECISION',64):
            for selected,storage in (('FP16',16),(32,32),(64,64)):
                job['input'].update(enginePrecision=64 if storage==64 else 32,analysisPrecision=storage,strategyParameterPrecision=storage)
                gpu_market.load_market(job,object())
                self.assertEqual(build.call_args.kwargs['precision'],max(32,storage))

    def test_joint_indicator_and_nna_search_updates_nna_dependency_settings(self):
        from types import SimpleNamespace
        from unittest.mock import patch,Mock
        import torch
        from research.core.cli import gpu_market
        from research.core.simulation.gpu import pipeline,nna,strategy_registry
        from test_gpu_analysis import marketRows
        features = (strategy_registry.FeatureSpec('indicator',0,'indicator','MST','MST'),
                    strategy_registry.FeatureSpec('signal',0,'indicator','NNA','NNA'))
        spec = SimpleNamespace(features=features,input_kind='features',build=lambda project:'strategy')
        configs = [SimpleNamespace(price_precision=1,quantity_precision=3,quote_precision=8)]
        context = SimpleNamespace(symbols=('BTCUSDT',),timestamps=(0,60),depth=None,
            prices=torch.ones((1,2,4)),clear=Mock(),max_bytes=256*1024*1024,
            precision=32,models={'saved_model':object()})
        def calculate(selected,should_stop=None):
            parameters = context.analysis_parameters['BTCUSDT'][0]
            self.assertEqual(parameters['MST_0']['nSamples'],7)
            self.assertEqual(parameters['NNA_0']['alpha'],.25)
            self.assertEqual(parameters['NNA_0']['nnCode'],'saved_model')
            return torch.ones((1,2,2))
        context.build_features = Mock(side_effect=calculate)
        job = {'project':'.','configs':configs,'input':{'strategy':'nna_strategy','symbols':{'BTCUSDT':{}},
            'parameterSpecs':[{'name':'0.MST_0.nSamples','kind':'analysis'}],
            'data':{'market':{'simulationRange':[0,120],'analysisSettings':{'0':{
                'MST_0':{'nSamples':5},'NNA_0':{'nnCode':'saved_model','alpha':.5,'beta':2}}}}}}}
        with patch.object(strategy_registry,'load_registry',return_value=SimpleNamespace(resolve=lambda name:spec)),\
             patch.object(nna,'load_nna_models',return_value={'saved_model':object()}),\
             patch.object(nna,'nna_requirements',return_value=({'kline'}, {0})),\
             patch.object(torch.cuda,'memory_allocated',return_value=0),\
             patch.object(gpu_market,'fetch_rows',side_effect=lambda ipc,symbol,target,*args:marketRows(2)[target]),\
             patch.object(pipeline,'prepare_market',return_value=context),\
             patch('research.core.optimization.market_analysis.MarketAnalysisBuilder.build_features',
                   side_effect=lambda selected,should_stop=None: context.build_features(selected,should_stop=should_stop)):
            _,analysis,builder,_ = gpu_market.load_market(job,object())
            self.assertIsNone(analysis)
            builder({'BTCUSDT':{'0.MST_0.nSamples':7.,'0.NNA_0.alpha':.25}})
            self.assertEqual(builder.resolve_settings({'BTCUSDT':{'0.MST_0.nSamples':7.}})['BTCUSDT'][0]['MST_0']['nSamples'],7)
            builder.close()
        context.clear.assert_called_once()
        context.build_features.assert_called_once()

    def test_nna_feature_loads_saved_model_and_fetches_metadata_dependencies(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import torch
        from research.core.cli import gpu_market
        from research.core.simulation.gpu import pipeline,nna,strategy_registry
        feature = strategy_registry.FeatureSpec('signal',0,'indicator','NNA','NNA')
        spec = SimpleNamespace(features=(feature,),input_kind='features',build=lambda project:'strategy')
        configs = [SimpleNamespace(price_precision=1,quantity_precision=3,quote_precision=8)]
        job = {'project':'.','configs':configs,'input':{'strategy':'nna_strategy','symbols':{'BTCUSDT':{}},
            'data':{'market':{'simulationRange':[0,120],
                'analysisSettings':{'0':{'NNA_0':{'nnCode':'saved_model','alpha':.5,'beta':2}}}}}}}
        marker = {'saved_model':object()}
        output = SimpleNamespace(prices=torch.ones((1,2,4)),features=torch.ones((1,2,1)))
        with patch.object(strategy_registry,'load_registry',return_value=SimpleNamespace(resolve=lambda name:spec)),\
             patch.object(nna,'load_nna_models',return_value=marker) as loader,\
             patch.object(nna,'nna_requirements',return_value=({'kline','depth'}, {0})),\
             patch.object(torch.cuda,'memory_allocated',return_value=0),\
             patch.object(gpu_market,'fetch_rows',return_value={0:(0,59),60:(60,119)}) as fetch,\
             patch.object(pipeline,'build_analysis',return_value=output) as build:
            gpu_market.load_market(job,object())
        self.assertEqual(loader.call_args.args[0],'.')
        self.assertEqual({call.args[2] for call in fetch.call_args_list},{'kline','depth'})
        self.assertIs(build.call_args.kwargs['models'],marker)
        self.assertEqual(build.call_args.kwargs['analysis_parameters']['BTCUSDT'][0]['NNA_0']['nnCode'],'saved_model')

    def test_range(self):
        data={'data':{'market':{'simulationRange':[1719792000,1719806400]}},'symbols':{'BTCUSDT':{}},'strategy':'sma'}
        self.assertEqual(validate_market(data)['simulationRange'][1],1719806400)
        data['data']['market']['simulationRange'][1]+=1
        with self.assertRaises(ValueError):validate_market(data)

    def test_ipc_only_and_detach(self):
        class IPC:
            def sendFAR(self,**kwargs):
                self.request=kwargs
                kwargs['farrHandler']('DATAMANAGER',7,{'result':'SDF','data':[(0,59),(60,119)]})
                return 7
            def cancelFAR(self,request):self.detached=request
        ipc=IPC()
        self.assertEqual(list(fetch_rows(ipc,'BTCUSDT','kline',[0,60],1)),[0,60])
        self.assertEqual(ipc.request['targetProcess'],'DATAMANAGER')
        self.assertEqual(ipc.request['farrHandlerThread'],0)
        self.assertFalse(hasattr(ipc,'detached'))

    def test_failure_detaches(self):
        class IPC:
            def sendFAR(self,**kwargs):
                kwargs['farrHandler']('DATAMANAGER',1,{'result':'DNA'})
                return 1
            def cancelFAR(self,request):self.detached=request
        ipc=IPC()
        with self.assertRaises(ValueError):fetch_rows(ipc,'BTCUSDT','kline',[0,60],1)
        self.assertFalse(hasattr(ipc,'detached'))

    def test_iso_exclusive_range(self):
        data={'data':{'market':{'simulationRange':['2024-07-01T00:00:00Z','2024-07-01T04:00:00Z']}},'symbols':{'BTCUSDT':{}},'strategy':'sma'}
        self.assertEqual(validate_market(data)['simulationRange'],[1719792000,1719806400])

    def test_timeout_detaches(self):
        class IPC:
            def sendFAR(self,**kwargs):return 3
            def cancelFAR(self,request):self.detached=request
        ipc=IPC()
        with self.assertRaises(TimeoutError):fetch_rows(ipc,'BTCUSDT','kline',[0,60],.001)
        self.assertEqual(ipc.detached,3)
    def test_sma_returns_builder_without_fixed_analysis(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from research.core.cli.gpu_market import load_market
        import torch
        import research.core.simulation.gpu.pipeline as pipeline
        import research.core.simulation.gpu.strategy_registry as registry
        from research.core.cli import gpu_market
        config=SimpleNamespace(price_precision=1,quantity_precision=3,quote_precision=8)
        job={'project':'.','configs':[config],'input':{'strategy':'sma','symbols':{'BTCUSDT':{}},'data':{'market':{'simulationRange':[0,120]}}}}
        output=SimpleNamespace(prices=torch.ones((1,2,4)),features=torch.ones((1,2,1)))
        original_tensor=torch.tensor
        def cpu_tensor(*args,**kwargs):
            kwargs['device']='cpu'
            return original_tensor(*args,**kwargs)
        marker=lambda values:None
        spec = registry.registry.resolve('sma')
        job['_strategy'] = 'strategy'
        with patch.object(registry,'load_registry',return_value=SimpleNamespace(resolve=lambda name:spec)), patch.object(pipeline,'build_analysis',return_value=output), patch.object(gpu_market,'fetch_rows',return_value={0:(0,59,1,1,1,1,1,1,1,1,1),60:(60,119,1,1,1,1,1,1,1,1,1)}), patch.object(gpu_market,'build_sma_analysis',return_value=marker), patch.object(torch,'tensor',side_effect=cpu_tensor):
            prices,analysis,builder,strategy=load_market(job,object())
        self.assertIsNone(analysis)
        self.assertIs(builder,marker)
        self.assertIs(prices,output.prices)
    def test_response_during_pause_does_not_timeout(self):
        from unittest.mock import patch
        from research.core.cli import gpu_market
        class IPC:
            def sendFAR(self, **kwargs):
                self.callback = kwargs['farrHandler']
                return 9
            def cancelFAR(self, request):
                self.detached = request
        ipc = IPC()
        def resume():
            ipc.callback('DATAMANAGER', 9, {'result': 'SDF', 'data': [(0, 59)]})
            return False
        with patch.object(gpu_market.time, 'monotonic', side_effect=[0, 100]):
            self.assertEqual(list(fetch_rows(ipc, 'BTCUSDT', 'kline', [0, 0], 1, resume)), [0])
        self.assertFalse(hasattr(ipc, 'detached'))


class MarketAnalysisFullCoverageTests(unittest.TestCase):
    """Compare optimization histories with the existing full-history CUDA path."""

    def test_all_17_analysis_fp16_request_floor_fp32_and_fp64_match_legacy_cache_and_search(self):
        import copy
        import torch
        from research.core.cli.gpu_market import AnalysisParameterBinding
        from research.core.optimization.market_analysis import MarketAnalysisBuilder
        from research.core.optimization.parameter_optimizer import ParameterSpec
        from research.core.simulation.gpu.analysis import _PACKAGES
        from research.core.simulation.gpu.pipeline import prepare_market
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from test_gpu_analysis import PRECISIONS, marketRows
        from test_gpu_indicator_profile import ProfileModel, settings
        if not torch.cuda.is_available():
            self.skipTest('CUDA required')

        cases = copy.deepcopy(settings())
        cases['NNA'].update(alpha=.5, beta=2)
        self.assertEqual(len(cases), 17)
        self.assertEqual(set(cases), set(_PACKAGES) | {'NNA'})
        changes = {code: ('nSamples', 9) for code in cases if 'nSamples' in cases[code]}
        changes.update(IVP=('nSamples', 7), STS=('OSCScale', 1.25),
                       PSAR=('acceleration', .01), SWING=('swingRange', .04),
                       MMACD=('signal_nSamples', 6), NNA=('alpha', .75))
        self.assertEqual(set(changes), set(cases))
        specs, columns = [], {}
        for code in cases:
            fields = ('NNA',) if code == 'NNA' else _PACKAGES[code][1]
            columns[code] = slice(len(specs), len(specs) + len(fields))
            specs.extend(FeatureSpec(code + '_' + field, 0, 'indicator', field, code,
                         tuple(cases[code].items()), closed=code != 'NNA') for field in fields)
        self.assertEqual(len(specs), 74)
        binding = AnalysisParameterBinding(specs, {0: {code + '_0': params for code, params in cases.items()}})
        ranges = []
        for code, (parameter, changed) in changes.items():
            default = cases[code][parameter]
            ranges.append(ParameterSpec('0.' + code + '_0.' + parameter,
                min(default, changed), max(default, changed),
                decimals=0 if type(default) is int else 3, kind='analysis'))
        binding.validate_specs(ranges)
        raw = {'TEST': marketRows(96)}
        models = {'profile': ProfileModel()}
        base_settings = binding.resolve({})
        base_features = {'TEST': binding.bind({})}

        def compare(actual, expected, precision, phase, report):
            self.assertEqual(tuple(actual.shape), (1, 96, len(specs)))
            self.assertEqual(actual.dtype, torch.float64 if precision==64 else torch.float32)
            for code, selection in columns.items():
                with self.subTest(precision=precision, phase=phase, analysis=code):
                    left, right = actual[:, :, selection], expected[:, :, selection]
                    finite = torch.isfinite(left) & torch.isfinite(right)
                    delta = (left[finite] - right[finite]).abs()
                    maximum = delta.max().item() if delta.numel() else 0.
                    nan_mismatch = int((torch.isnan(left) != torch.isnan(right)).sum().item())
                    if code in report:
                        print('MARKET_ANALYSIS_PARITY', 'precision=' + str(precision),
                              'phase=' + phase, 'module=' + code,
                              'fields=' + str(left.shape[-1]), 'finite=' + str(int(finite.sum().item())),
                              'max_abs_diff=' + str(maximum), 'nan_mismatch=' + str(nan_mismatch), flush=True)
                    torch.testing.assert_close(left, right, rtol=0, atol=0, equal_nan=True,
                        msg='precision=%s phase=%s module=%s' % (precision, phase, code))

        for precision in (16, 32, 64):
            with self.subTest(precision=precision):
                context = prepare_market(raw, {'TEST': PRECISIONS}, base_features['TEST'],
                    precision=precision, models=models, analysis_parameters={'TEST': base_settings},
                    max_bytes=128 * 1024 * 1024)
                builder = MarketAnalysisBuilder(context, raw)
                fp32 = (prepare_market(raw, {'TEST': PRECISIONS}, base_features['TEST'],
                    precision=32, models=models, analysis_parameters={'TEST': base_settings},
                    max_bytes=128 * 1024 * 1024) if precision==16 else None)
                try:
                    expected = context.build_features(base_features)
                    if fp32 is not None:
                        compare(expected,fp32.build_features(base_features),precision,'fp32-floor',cases)
                    initial = builder.build_features(base_features)
                    compare(initial, expected, precision, 'initial', cases)
                    # Every module, including IVP, must exercise actual values.
                    for code, selection in columns.items():
                        self.assertTrue(bool(torch.isfinite(expected[:, :, selection]).any()), code)
                    self.assertEqual(builder.misses, 17)
                    self.assertEqual(builder.hits, 0)
                    self.assertEqual((builder.inference_hits, builder.inference_misses), (0, 1))
                    misses, hits = builder.misses, builder.hits
                    compare(builder.build_features(base_features), expected, precision, 'cache', cases)
                    self.assertEqual(builder.misses, misses)
                    self.assertEqual(builder.hits - hits, len(cases))
                    original_entries = dict(builder.entries)
                    for code, (parameter, value) in changes.items():
                        name = '0.' + code + '_0.' + parameter
                        selected = {name: value}
                        resolved = binding.resolve(selected)
                        self.assertEqual(resolved[0][code + '_0'][parameter], value)
                        self.assertEqual(binding.settings, base_settings)
                        context.analysis_parameters = {'TEST': resolved}
                        changed_features = {'TEST': binding.bind(selected)}
                        misses, hits = builder.misses, builder.hits
                        inference_hits = builder.inference_hits
                        changed = builder.build_features(changed_features)
                        if fp32 is not None:
                            fp32.analysis_parameters={'TEST':resolved}
                            compare(changed,fp32.build_features(changed_features),precision,'changed-fp32-floor',cases)
                        compare(changed, context.build_features(changed_features), precision,
                                'change:' + name, {code, 'NNA'})
                        # Raw-only NNA inputs are independent of every ordinary
                        # indicator setting. Only changing NNA's own score
                        # parameters requires scoring its reusable predictions.
                        new_modules = 1
                        self.assertEqual(builder.misses - misses, new_modules)
                        self.assertEqual(builder.hits - hits, len(cases) - new_modules)
                        self.assertEqual(builder.inference_misses, 1)
                        self.assertEqual(builder.inference_hits - inference_hits, int(code == 'NNA'))
                        self.assertTrue(bool(torch.isfinite(changed[:, :, columns[code]]).any()), code)
                        for key, output in original_entries.items():
                            self.assertIs(builder.entries[key], output)
                        misses, hits = builder.misses, builder.hits
                        inference_hits = builder.inference_hits
                        compare(builder.build_features(changed_features), changed, precision,
                                'changed-cache:' + name, {code})
                        self.assertEqual(builder.misses, misses)
                        self.assertEqual(builder.hits - hits, len(cases))
                        self.assertEqual(builder.inference_hits, inference_hits)
                        context.analysis_parameters = {'TEST': binding.resolve({})}
                        hits = builder.hits
                        compare(builder.build_features(base_features), expected, precision,
                                'restore:' + name, {code})
                        self.assertEqual(builder.misses, misses)
                        self.assertEqual(builder.hits - hits, len(cases))
                        self.assertEqual(builder.inference_hits, inference_hits)
                        self.assertEqual(builder.inference_misses, 1)
                    self.assertLessEqual(builder.nbytes, builder.cache_limit)
                finally:
                    builder.clear()
                    context.clear()
                    if fp32 is not None:fp32.clear()


class StreamingScoreFamilyTests(unittest.TestCase):
    def test_combined_score_variants_share_scheduler_approved_predictions(self):
        import copy
        import torch
        from research.core.cli.gpu_market_mixed import iter_score_group_chunks
        from research.core.simulation.gpu.strategy_registry import FeatureSpec, CombinedSpec, StrategyRegistry
        from test_gpu_analysis import marketRows, PRECISIONS
        if not torch.cuda.is_available():
            self.skipTest('CUDA required; no CPU fallback')
        registry = StrategyRegistry()
        def generate(timestamp, dataRaw, dataAggregated, dataCombined):
            return {'value': next(reversed(dataRaw['kline'].values()))[5]}
        generate.optimization_cache_safe = True
        registry.register_combined(CombinedSpec('Echo', ('value',), generate))
        class Model:
            optimization_cache_safe = True
            calls = 0
            def getAnalysisScope(self): return 'combined'
            def getDevice(self): return 'cuda'
            def getMinInterval(self): return 90
            def getNKlines(self): return 2
            def getInputs(self):
                return [dict(source='combined', target='VIEW', field='value', normalization='minmax')]
            def forward(self, inputData):
                self.calls += 1
                return inputData[:, -1, :1] * .25 + .5
        model = Model()
        configuration = {'VIEW': {'analysisType': 'Echo', 'minInterval': 90,
            'dependencies': [dict(source='raw', target='kline', referenceLength=1)], 'params': {}},
            'MODEL': {'analysisType': 'NNA', 'nnCode': 'saved', 'alpha': .5, 'beta': 2}}
        features = {'TEST': (FeatureSpec('view', 0, 'combined', 'value', 'VIEW'),
                             FeatureSpec('score', 0, 'combined', 'NNA', 'MODEL'))}
        groups = []
        for alpha in (.25, .75):
            changed = copy.deepcopy(configuration)
            changed['MODEL']['alpha'] = alpha
            groups.append(({'TEST': {}}, features, {'TEST': changed}))
        raw, precisions = {'TEST': marketRows(17)}, {'TEST': PRECISIONS}
        options = dict(models={'saved': model}, registry=registry, precision=64, engine_precision=64,
                       device='cuda', max_bytes=128*1024*1024, chunk_bars=7)
        references = [torch.cat([chunk[0].features for chunk in iter_score_group_chunks(
            raw, precisions, (group,), **options)], dim=1) for group in groups]
        independent_calls, model.calls = model.calls, 0
        chunks = list(iter_score_group_chunks(raw, precisions, groups, **options))
        self.assertEqual(model.calls * len(groups), independent_calls)
        for index, expected in enumerate(references):
            torch.testing.assert_close(torch.cat([chunk[index].features for chunk in chunks], dim=1),
                                       expected, rtol=0, atol=0, equal_nan=True)

    def test_family_key_retains_non_score_dependencies_and_model(self):
        from copy import deepcopy
        from research.core.cli.gpu_market_mixed import score_group_key
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        feature = FeatureSpec('score', 0, 'indicator', 'NNA', 'NNA',
            (('nnCode', 'saved'), ('alpha', .5), ('beta', 2)), closed=False)
        base = ({'TEST': {0: {'SMA_0': {'nSamples': 3},
            'NNA_0': {'nnCode': 'saved', 'alpha': .5, 'beta': 2}}}},
            {'TEST': (feature,)}, {'TEST': {}})
        changed = deepcopy(base)
        changed[0]['TEST'][0]['NNA_0'].update(alpha=.25, beta=4)
        self.assertEqual(score_group_key(base), score_group_key(changed))
        changed[0]['TEST'][0]['SMA_0']['nSamples'] = 5
        self.assertNotEqual(score_group_key(base), score_group_key(changed))
        changed = deepcopy(base)
        changed[0]['TEST'][0]['NNA_0']['nnCode'] = 'different'
        self.assertNotEqual(score_group_key(base), score_group_key(changed))

    def test_multiple_nna_columns_share_inference_across_score_groups_and_residual(self):
        import torch
        from research.core.cli.gpu_market_mixed import iter_score_group_chunks
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from test_gpu_analysis import marketRows, PRECISIONS
        if not torch.cuda.is_available():
            self.skipTest('CUDA required; no CPU fallback')
        class Model:
            optimization_cache_safe = True
            calls = 0
            def getDevice(self): return 'cuda'
            def getNKlines(self): return 3
            def getInputs(self):
                return [dict(source='raw', target='kline', field='CLOSEPRICE', normalization='maxabs')]
            def forward(self, inputData):
                self.calls += 1
                return torch.sigmoid(inputData.mean(dim=(1, 2)))[:, None]
        model = Model()
        raw = {symbol: marketRows(17, missing=True) for symbol in ('TEST', 'OTHER')}
        precisions = {symbol: PRECISIONS for symbol in raw}
        groups = []
        for alpha, beta in ((.25, 2), (.75, 4)):
            period = 3 if alpha == .25 else 5
            features = tuple(FeatureSpec('score' + str(index), 0, 'indicator', 'NNA', 'NNA',
                (('nnCode', 'saved'), ('alpha', score), ('beta', beta)), closed=False)
                for index, score in enumerate((alpha, .5)))
            features += (FeatureSpec('ordinary', 0, 'indicator', 'SMA', 'SMA', (('nSamples', period),)),)
            groups.append(({symbol: {0: {'SMA_0': {'nSamples': period}}} for symbol in raw},
                           {symbol: features for symbol in raw}, {}))
        options = dict(models={'saved': model}, registry=None, precision=64, engine_precision=64,
                       device='cuda', max_bytes=128*1024*1024, chunk_bars=7)
        reference = []
        for group in groups:
            chunks = list(iter_score_group_chunks(raw, precisions, (group,), **options))
            self.assertEqual([len(chunk[0].timestamps) for chunk in chunks], [7, 7, 3])
            reference.append(torch.cat([chunk[0].features for chunk in chunks], dim=1))
        separate_calls = model.calls
        model.calls = 0
        grouped = list(iter_score_group_chunks(raw, precisions, groups, **options))
        self.assertEqual(model.calls * len(groups), separate_calls)
        for index, expected in enumerate(reference):
            actual = torch.cat([chunk[index].features for chunk in grouped], dim=1)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
            self.assertTrue(all(chunk[index].features.is_contiguous() for chunk in grouped))
            self.assertTrue(all(chunk[index].symbols == tuple(raw) for chunk in grouped))

    def test_raw_nna_family_keeps_nonraw_dependencies_and_analysis_references_separate(self):
        from copy import deepcopy
        from dataclasses import replace
        from research.core.cli.gpu_market_mixed import dependency_group_key
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        class Model:
            optimization_cache_safe = True
            source = 'raw'
            def getDevice(self): return 'cuda'
            def getNKlines(self): return 3
            def getInputs(self):
                return [dict(source=self.source, target='kline' if self.source == 'raw' else 'SMA_0',
                    field='CLOSEPRICE' if self.source == 'raw' else 'SMA', intervalID=0, normalization='none')]
        model = Model()
        score = FeatureSpec('score', 0, 'indicator', 'NNA', 'NNA', (('nnCode', 'saved'),), closed=False)
        ordinary = FeatureSpec('ordinary', 0, 'indicator', 'SMA', 'SMA', (('nSamples', 3),))
        base = ({'TEST': {0: {'SMA_0': {'nSamples': 3}}}}, {'TEST': (score, ordinary)}, {})
        changed = deepcopy(base)
        changed[0]['TEST'][0]['SMA_0']['nSamples'] = 5
        changed[1]['TEST'] = (score, replace(ordinary, parameters=(('nSamples', 5),)))
        key = lambda resolved: dependency_group_key(resolved, models={'saved': model})
        self.assertEqual(key(base), key(changed))
        model.source = 'analysis'
        self.assertNotEqual(key(base), key(changed))
        model.source = 'raw'
        changed[1]['TEST'] = (score, replace(ordinary, parameters=(('nSamples', 3), ('analysisCode', 'SMA_1'))))
        self.assertNotEqual(key(base), key(changed))
        changed = deepcopy(base)
        changed[1]['TEST'] = (replace(score, interval=1), ordinary)
        self.assertNotEqual(key(base), key(changed))


class NNAHigherWindowVectorizationTests(unittest.TestCase):
    """Exact forming-window comparisons; no saved models, DB or new files."""
    def _context(self, inputs, precision=64, bars=401, max_bytes=128*1024*1024):
        import torch
        from research.core.simulation.gpu.pipeline import prepare_market
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from test_gpu_analysis import marketRows, PRECISIONS
        from test_gpu_indicator_profile import settings
        if not torch.cuda.is_available():
            self.skipTest('CUDA required')
        class Model:
            def getInputs(self): return inputs
            def getNKlines(self): return 4
        model = Model()
        raw = marketRows(bars, missing=True)
        # Start inside a candle: the original prefix includes that initial
        # partial aggregate when seeding the next candle's indicator history.
        raw = {name:{stamp:row for stamp,row in rows.items() if stamp>=120} for name,rows in raw.items()}
        configuration = {interval:{code+'_0':dict(params) for code,params in settings().items() if code!='NNA'}
                         for interval in (0,1,2,3,5)}
        feature = FeatureSpec('score',0,'indicator','NNA','NNA',(('nnCode','model'),),closed=False)
        context = prepare_market({'TEST':raw},{'TEST':PRECISIONS},(feature,),precision=precision,
            max_bytes=max_bytes,models={'model':model},analysis_parameters={'TEST':configuration})
        return context,model

    def _reference(self, context, model, indices):
        """Original independent prefix/cache calculation, without new helpers."""
        import torch
        from bisect import bisect_right
        from common.neural_networks.features import _fieldIndexes
        from research.core.simulation.gpu.analysis import AnalysisCache
        state=context.states['TEST']
        inputs=model.getInputs()
        output=torch.full((len(indices),model.getNKlines(),len(inputs)),float('nan'),
            dtype=context.dtype,device=context.prices.device)
        for column,spec in enumerate(inputs):
            interval=0 if spec['source']=='raw' else spec['intervalID']
            field=_fieldIndexes(spec['target'])[spec['field'].upper()] if spec['source'] in ('raw','aggregated') else spec['field']
            for row,index in enumerate(indices):
                tables=context.prefix('TEST',interval,index,ivp=spec['source']=='analysis' and spec['target'].split('_')[0]=='IVP')
                if spec['source'] in ('raw','aggregated'):
                    vector=tables[spec['target']][:,field]
                else:
                    parameters=context.analysis_parameters['TEST'][interval][spec['target']]
                    cache=AnalysisCache({interval:tables},context.precisions['TEST'],precision=context.precision,
                        max_bytes=context.max_bytes//8//max(1,len(state['market'])))
                    try:
                        vector=cache.get(interval,spec['target'].split('_')[0],parameters)[field]
                        count=min(model.getNKlines(),len(vector))
                        output[row,-count:,column]=vector[-count:]
                    finally:
                        cache.clear()
                    continue
                count=min(model.getNKlines(),len(vector))
                output[row,-count:,column]=vector[-count:]
        return output

    def test_all_indicator_higher_forming_windows_match_original_prefixes_all_precisions(self):
        import torch
        from research.core.simulation.gpu.analysis import _PACKAGES
        from research.core.simulation.gpu.nna import market_windows
        inputs=[dict(source='raw',target='kline',field='CLOSEPRICE',normalization='none'),
                dict(source='aggregated',target='depth',field='BIDS0',intervalID=1,normalization='maxabs')]
        inputs += [dict(source='analysis',target=code+'_0',field=fields[-1],intervalID=2,normalization='none')
                   for code,(_,fields) in _PACKAGES.items()]
        indices=(0,1,17,55,155,350,351,352,353,354,359,360,380)
        for precision in (16,32,64):
            with self.subTest(precision=precision):
                context,model=self._context(inputs,precision)
                try:
                    expected=self._reference(context,model,indices)
                    actual=market_windows(context,'TEST',model,indices)
                    for column,spec in enumerate(inputs):
                        torch.testing.assert_close(actual[:,:,column],expected[:,:,column],rtol=0,atol=0,equal_nan=True,
                            msg='precision=%s module=%s' % (precision,spec['target']))
                finally:
                    context.clear()

    def test_unsorted_duplicate_indices_parameters_and_cancellation_preserve_windows(self):
        import torch
        from research.core.simulation.gpu.nna import market_windows
        from research.core.optimization.parameter_optimizer import OptimizationCancelled
        inputs=[dict(source='analysis',target='EMA_0',field='EMA',intervalID=2,normalization='zscore'),
                dict(source='analysis',target='SMA_0',field='SMA',intervalID=3,normalization='minmax')]
        context,model=self._context(inputs)
        indices=(353,350,351,354,355,357,352,352,160,0,19,55)
        try:
            actual=market_windows(context,'TEST',model,indices)
            torch.testing.assert_close(actual,self._reference(context,model,indices),rtol=0,atol=0,equal_nan=True)
            context.analysis_parameters['TEST'][2]['EMA_0']['nSamples']=3
            context.analysis_parameters['TEST'][3]['SMA_0']['nSamples']=5
            changed=market_windows(context,'TEST',model,indices)
            torch.testing.assert_close(changed,self._reference(context,model,indices),rtol=0,atol=0,equal_nan=True)
            calls=[0]
            def stop():
                calls[0]+=1
                return calls[0]>=3
            with self.assertRaises(OptimizationCancelled):
                market_windows(context,'TEST',model,indices,should_stop=stop)
            torch.testing.assert_close(market_windows(context,'TEST',model,indices),changed,rtol=0,atol=0,equal_nan=True)
        finally:
            context.clear()

    def test_future_rows_do_not_change_earlier_forming_windows(self):
        import torch
        from research.core.simulation.gpu.nna import market_windows
        inputs=[dict(source='analysis',target='MMACD_0',field='MSDELTA',intervalID=2,normalization='none'),
                dict(source='aggregated',target='kline',field='VOLBASE',intervalID=3,normalization='none')]
        shorter,model=self._context(inputs,bars=190)
        longer,_=self._context(inputs,bars=401)
        indices=(0,17,55,150,151,152,153,154,155,180)
        try:
            torch.testing.assert_close(market_windows(shorter,'TEST',model,indices),
                market_windows(longer,'TEST',model,indices),rtol=0,atol=0,equal_nan=True)
        finally:
            shorter.clear()
            longer.clear()

    def test_higher_forming_window_timing_opt_in(self):
        import os
        import time
        import torch
        from research.core.simulation.gpu.nna import market_windows
        if os.environ.get('ATM_PROFILE_NNA_WINDOWS')!='confirm':
            self.skipTest('Opt-in higher-timeframe NNA window profile')
        inputs=[dict(source='analysis',target='MMACD_0',field='MSDELTA',intervalID=2,normalization='none'),
                dict(source='analysis',target='MFI_0',field='MFI',intervalID=3,normalization='none')]
        context,model=self._context(inputs,bars=1441)
        indices=tuple(range(1200,1328))
        try:
            reference=self._reference(context,model,indices)
            actual=market_windows(context,'TEST',model,indices)
            torch.testing.assert_close(actual,reference,rtol=0,atol=0,equal_nan=True)
            for label,execute in (('prefix',lambda:self._reference(context,model,indices)),
                                  ('preview',lambda:market_windows(context,'TEST',model,indices))):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                before=torch.cuda.memory_allocated()
                started=time.perf_counter()
                execute()
                torch.cuda.synchronize()
                print('NNA_HIGHER_WINDOWS',label,'seconds=',time.perf_counter()-started,
                      'peak_bytes=',torch.cuda.max_memory_allocated()-before,flush=True)
        finally:
            context.clear()

    def test_small_workspace_preserves_original_single_prefix_capacity(self):
        import torch
        from unittest.mock import patch
        from research.core.simulation.gpu import nna
        inputs=[dict(source='analysis',target='SMA_0',field='SMA',intervalID=2,normalization='none')]
        context,model=self._context(inputs)
        # The shared single-field history fits; a continuation retaining all
        # input columns does not. This must preserve the original success path.
        context.max_bytes=16*1024
        indices=(350,351,352,380)
        try:
            expected=self._reference(context,model,indices)
            with patch.object(nna,'_forming_analysis_windows',wraps=nna._forming_analysis_windows) as forming:
                actual=nna.market_windows(context,'TEST',model,indices)
                self.assertEqual(forming.call_count,1)
            torch.testing.assert_close(actual,expected,rtol=0,atol=0,equal_nan=True)
        finally:
            context.clear()
