"""Bounded optimization market sessions using the simulator's original inputs."""
import unittest
from unittest import mock

import numpy as np
import torch

from research.core.optimization.streaming_market_analysis import StreamingMarketAnalysis
from research.core.simulation.gpu.market_input import DenseMarketTable
from research.core.simulation.gpu.pipeline import PreparedAnalysis
from research.core.simulation.gpu.strategy_registry import FeatureSpec


class StreamingMarketAnalysisTests(unittest.TestCase):
    def _raw(self,bars):
        timestamps = np.arange(bars,dtype=np.int64)*60
        rows = np.full((bars,13),np.nan,dtype=np.float64)
        rows[:,0],rows[:,1] = timestamps,timestamps+59
        rows[:,2:6],rows[:,-2],rows[:,-1] = 100.,1.,0.
        return {'TEST':{'kline':DenseMarketTable(tuple(map(int,timestamps)),rows,timestamps)}}

    def test_month_and_remainder_are_host_views_and_each_iteration_resets_state(self):
        raw = self._raw(30*1440+17)
        feature = FeatureSpec('close',0,'kline',5)
        instances, calls = [], []
        class Engine:
            def __init__(self,*args,**kwargs):
                self.processed,self.cleared = 0,False
                self.depth = None
                instances.append(self)
            def prepare(self,chunk):
                table = chunk['TEST']['kline']
                calls.append((table.timestamps,np.shares_memory(table.rows,raw['TEST']['kline'].rows),self.depth is None))
                prices = torch.from_numpy(table.rows[:,2:6].copy())[None]
                values = torch.arange(self.processed,self.processed+len(table),dtype=torch.float64)[None,:,None]
                self.processed += len(table)
                result = PreparedAnalysis(('TEST',),table.timestamps,prices,values)
                self.depth = result.depth = prices
                return result
            def clear(self): self.cleared = True
        with mock.patch('research.core.simulation.gpu.streaming.StreamingAnalysis',side_effect=Engine) as factory, \
             mock.patch('research.core.simulation.gpu.streaming_work.stage_values',
                        side_effect=lambda values,**kwargs:torch.tensor(values,dtype=kwargs['dtype'])):
            provider = StreamingMarketAnalysis(raw,{'TEST':{}},features_by_symbol={'TEST':(feature,)},max_bytes=128*2**20)
            factory.assert_not_called()
            self.assertEqual(provider.shape,(1,30*1440+17,4))
            self.assertEqual(provider.device,torch.device('cuda'))
            for _ in range(2):
                sizes, seen = [], 0
                iterator = provider.iter_chunks()
                for prepared in iterator:
                    sizes.append(len(prepared.timestamps))
                    self.assertEqual(prepared.timestamps[0],seen*60)
                    self.assertEqual(prepared.features[0,0,0].item(),seen)
                    self.assertEqual(prepared.cuda_timestamps.tolist(),list(prepared.timestamps))
                    seen += len(prepared.timestamps)
                    del prepared
                self.assertEqual(sizes,[30*1440,17])
                self.assertEqual(seen,provider.shape[1])
                self.assertTrue(instances[-1].cleared)
            self.assertEqual(len(instances),2)
            self.assertTrue(all(shared and released for _,shared,released in calls))

    def test_cancellation_close_concurrency_and_budget_release_sessions(self):
        from research.core.optimization.parameter_optimizer import OptimizationCancelled
        feature = FeatureSpec('close',0,'kline',5)
        provider = StreamingMarketAnalysis(self._raw(9),{'TEST':{}},features_by_symbol={'TEST':(feature,)})
        engine = mock.Mock()
        def prepare(raw):
            times = raw['TEST']['kline'].timestamps
            return PreparedAnalysis(('TEST',),times,torch.zeros((1,len(times),4)),torch.zeros((1,len(times),1)))
        engine.prepare.side_effect = prepare
        stopped = [False]
        with mock.patch.object(provider,'_engine',return_value=engine), \
             mock.patch('research.core.simulation.gpu.streaming_work.stage_values',return_value=torch.empty(0,dtype=torch.int64)):
            iterator = provider.iter_chunks(chunk_bars=4,should_stop=lambda:stopped[0])
            prepared = next(iterator)
            with self.assertRaises(RuntimeError): next(provider.iter_chunks(chunk_bars=4))
            del prepared
            stopped[0] = True
            with self.assertRaises(OptimizationCancelled): next(iterator)
            engine.clear.assert_called_once_with()
            stopped[0] = False
            iterator = provider.iter_chunks(chunk_bars=4)
            prepared = next(iterator)
            del prepared
            iterator.close()
            self.assertEqual(engine.clear.call_count,2)
            before = engine.prepare.call_count
            with self.assertRaises(MemoryError): next(provider.iter_chunks(chunk_bars=1))
            self.assertEqual(engine.prepare.call_count,before)
        tiny = StreamingMarketAnalysis(self._raw(9),{'TEST':{}},features_by_symbol={'TEST':(feature,)},max_bytes=1)
        with mock.patch.object(tiny,'_engine') as factory,self.assertRaises(MemoryError):
            next(tiny.iter_chunks())
        factory.assert_not_called()

    def test_invalid_or_misaligned_inputs_fail_before_any_cuda_allocation(self):
        feature = FeatureSpec('close',0,'kline',5)
        raw = self._raw(9)
        altered = self._raw(9)
        altered['TEST']['kline'].rows[2,1] += 1
        with self.assertRaises(ValueError):
            StreamingMarketAnalysis(altered,{'TEST':{}},features_by_symbol={'TEST':(feature,)})
        raw['OTHER'] = self._raw(8)['TEST']
        with self.assertRaises(ValueError):
            StreamingMarketAnalysis(raw,{'TEST':{},'OTHER':{}},features_by_symbol={'TEST':(feature,),'OTHER':(feature,)})

    def test_expanded_dependency_workspace_reduces_chunks_before_preparation(self):
        from types import SimpleNamespace
        feature = FeatureSpec('close',0,'kline',5)
        provider = StreamingMarketAnalysis(self._raw(9),{'TEST':{}},features_by_symbol={'TEST':(feature,)},max_bytes=4096)
        nested = SimpleNamespace(features={'TEST':(feature,)*100},max_bytes=2048)
        engine = SimpleNamespace(inputs=nested,clear=mock.Mock())
        def prepare(raw):
            times = raw['TEST']['kline'].timestamps
            return PreparedAnalysis(('TEST',),times,torch.zeros((1,len(times),4)),torch.zeros((1,len(times),1)))
        engine.prepare = mock.Mock(side_effect=prepare)
        with mock.patch.object(provider,'_engine',return_value=engine), \
             mock.patch('research.core.simulation.gpu.streaming_work.stage_values',return_value=torch.empty(0,dtype=torch.int64)):
            sizes = [len(prepared.timestamps) for prepared in provider.iter_chunks(chunk_bars=9)]
        self.assertEqual(sizes,[3,3,3])
        engine.clear.assert_called_once_with()
        self.assertEqual(engine.prepare.call_count,3)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_exact_simulator_features_depth_liquidity_and_timestamps_across_chunks(self):
        from research.core.simulation.gpu.streaming import StreamingAnalysis
        from test_gpu_analysis import marketRows, PRECISIONS
        raw = {'FIRST':marketRows(321,missing=True),'SECOND':marketRows(321)}
        features = (
            FeatureSpec('origin',0,'timestamp',0,closed=False),
            FeatureSpec('sma',0,'indicator','SMA','SMA',(('nSamples',5),)),
            FeatureSpec('forming',2,'indicator','EMA','EMA',(('nSamples',3),),closed=False),
            FeatureSpec('closed',2,'indicator','PSAR','PSAR',(('start',.02),('acceleration',.005),('maximum',.2)),
                        linearized=True))
        specs = {symbol:features for symbol in raw}
        precisions = {symbol:PRECISIONS for symbol in raw}
        for bits,engine_bits in ((16,32),(32,32),(16,64),(32,64),(64,64)):
            with self.subTest(precision=bits,engine_precision=engine_bits):
                baseline = StreamingAnalysis(precisions,specs,precision=bits,engine_precision=engine_bits,
                    max_bytes=64*2**20,include_depth=True)
                try: expected = baseline.prepare(raw)
                finally: baseline.clear()
                provider = StreamingMarketAnalysis(raw,precisions,features_by_symbol=specs,precision=bits,
                    engine_precision=engine_bits,max_bytes=128*2**20,include_depth=True,partial_limit_fills=True)
                for size in (37,128):
                    begin = 0
                    for prepared in provider.iter_chunks(chunk_bars=size):
                        end = begin+len(prepared.timestamps)
                        self.assertEqual(prepared.symbols,expected.symbols)
                        self.assertEqual(prepared.timestamps,expected.timestamps[begin:end])
                        for name in ('prices','features','depth'):
                            torch.testing.assert_close(getattr(prepared,name),getattr(expected,name)[:,begin:end],
                                                       rtol=0,atol=0,equal_nan=True)
                        self.assertEqual(prepared.cuda_timestamps.tolist(),list(prepared.timestamps))
                        liquidity = torch.tensor([[[float('nan') if raw[symbol]['kline'][stamp][column] is None
                            else raw[symbol]['kline'][stamp][column] for column in (7,9,12)]
                            for stamp in prepared.timestamps] for symbol in raw],
                            dtype=torch.float64 if engine_bits==64 else torch.float32,device=prepared.prices.device)
                        self.assertEqual(prepared.prices.dtype,liquidity.dtype)
                        self.assertEqual(prepared.liquidity.dtype,liquidity.dtype)
                        torch.testing.assert_close(prepared.liquidity,liquidity,rtol=0,atol=0,equal_nan=True)
                        output_bytes = sum(value.numel()*value.element_size() for value in
                            (prepared.prices,prepared.features,prepared.depth,prepared.liquidity,prepared.cuda_timestamps))
                        self.assertLessEqual(output_bytes,provider.max_bytes-provider.workspace_bytes)
                        begin = end
                        del prepared, liquidity
                    self.assertEqual(begin,provider.shape[1])
