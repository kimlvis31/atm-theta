import unittest
from research.core.cli.gpu_market import validate_market,fetch_rows

class MarketTests(unittest.TestCase):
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
