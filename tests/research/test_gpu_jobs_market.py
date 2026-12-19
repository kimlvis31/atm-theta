import unittest
from research.core.cli.gpu_market import validate_market,fetch_rows


class AnalysisBindingTests(unittest.TestCase):
    def binding(self):
        from research.core.cli.gpu_market import AnalysisParameterBinding
        from research.core.simulation.gpu.strategy_registry import registry
        from test_gpu_analysis import STS_PARAMS
        return AnalysisParameterBinding(registry.resolve('PATHFINDER').features,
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
            'strategy':'PATHFINDER','symbols':{'BTCUSDT':{}},'memoryLimitMiB':256,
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
                analysis_builder=builder,strategy=model,memory_limit_bytes=256*1024*1024,record_metrics=True)
            result = ParameterOptimizer(space,objective,OptimizerConfig(seeker_points=2,batch_size=4,max_steps=1),device='cuda').run()
            self.assertGreater(result.evaluations,0)
            selected = {**result.best_parameters['analysis'].get('shared',{})}
            full = builder.resolve_settings({'BTCUSDT':selected})['BTCUSDT']
            self.assertEqual(full[5]['MST_0']['nSamples'],int(selected['5.MST_0.nSamples']))
            self.assertEqual(full[0]['STS']['MMACDFast'],int(selected['0.STS.MMACDFast']))
            self.assertIsNotNone(result.best_metrics)

class MarketTests(unittest.TestCase):
    def test_selected_precision_uses_safe_market_buffers(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import torch
        from research.core.cli import gpu_market
        from research.core.simulation.gpu import pipeline,strategy_registry,precision
        spec=SimpleNamespace(features=(),build=lambda project:'strategy')
        config=SimpleNamespace(price_precision=1,quantity_precision=3,quote_precision=8)
        output=SimpleNamespace(prices=torch.ones((1,2,4)),features=torch.ones((1,2,0)))
        job={'project':'.','kind':'simulation','configs':[config],'input':{'strategy':'mock_strategy',
            'symbols':{'BTCUSDT':{}},'data':{'market':{'simulationRange':[0,120]}}}}
        with patch.object(strategy_registry,'load_registry',return_value=SimpleNamespace(resolve=lambda name:spec)),\
             patch.object(gpu_market,'fetch_rows',return_value={0:(0,59),60:(60,119)}),\
             patch.object(pipeline,'build_analysis',return_value=output) as build,\
             patch.object(precision,'DATATYPE_PRECISION',64):
            for selected,storage in (('FP16',32),(32,32),(64,64)):
                job['input']['precision']=selected
                gpu_market.load_market(job,object())
                self.assertEqual(build.call_args.kwargs['precision'],storage)

    def test_joint_indicator_and_nna_search_updates_nna_dependency_settings(self):
        from types import SimpleNamespace
        from unittest.mock import patch,Mock
        import torch
        from research.core.cli import gpu_market
        from research.core.simulation.gpu import pipeline,nna,strategy_registry
        features = (strategy_registry.FeatureSpec('indicator',0,'indicator','MST','MST'),
                    strategy_registry.FeatureSpec('signal',0,'indicator','NNA','NNA'))
        spec = SimpleNamespace(features=features,build=lambda project:'strategy')
        configs = [SimpleNamespace(price_precision=1,quantity_precision=3,quote_precision=8)]
        context = SimpleNamespace(symbols=('BTCUSDT',),timestamps=(0,60),depth=None,
            prices=torch.ones((1,2,4)),clear=Mock())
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
             patch.object(gpu_market,'fetch_rows',return_value={0:(0,59),60:(60,119)}),\
             patch.object(pipeline,'prepare_market',return_value=context):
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
        spec = SimpleNamespace(features=(feature,),build=lambda project:'strategy')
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
        with patch.object(registry,'load_registry',return_value=SimpleNamespace(resolve=lambda name:SimpleNamespace(features=(),build=lambda project:'strategy'))), patch.object(pipeline,'build_analysis',return_value=output), patch.object(gpu_market,'fetch_rows',return_value={0:(0,59,1,1,1,1,1,1,1,1,1),60:(60,119,1,1,1,1,1,1,1,1,1)}), patch.object(gpu_market,'build_sma_analysis',return_value=marker), patch.object(torch,'tensor',side_effect=cpu_tensor):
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
