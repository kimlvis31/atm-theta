"""Research GPU measurements. Keep the original arrays and measure the same inputs again."""
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
import unittest

import numpy as np
import torch

from gpu_regression_market import DEFAULT_ARCHIVE, Market
from research.core.simulation.gpu.plugins import get_plugin
from research.core.simulation.gpu.pipeline import build_analysis
from research.core.simulation.gpu.runtime import _Kernel
from research.core.simulation.gpu.strategy_registry import FeatureSpec
from research.core.simulation.gpu.streaming import StreamingAnalysis


CODES = ('SMA','EMA','WMA','VOL','BOL')
ROOT = DEFAULT_ARCHIVE.parent/'indicator_batch'


def _features():
    from common.constants import KLINE_INTERVAL_ID_5m
    fields = []
    for code in CODES:
        for interval in (0,KLINE_INTERVAL_ID_5m):
            for period, kind in ((5,'EMA'),(17,'WMA')):
                parameters = dict(nSamples=period)
                if code in ('BOL','VOL'):
                    parameters['MAType'] = kind
                if code == 'BOL':
                    parameters['bandWidth'] = 2.
                for name in get_plugin(code).FIELDS:
                    fields.append(FeatureSpec(f'{code}_{interval}_{period}_{name}',interval,
                        'indicator',name,code,tuple(parameters.items())))
    return tuple(fields)


@contextmanager
def _launches():
    """Observe actual driver launches on a separate run, outside the timing loop."""
    monitor = sys.monitoring
    slot = next(i for i in range(5,-1,-1) if monitor.get_tool(i) is None)
    counts = Counter()
    def observe(code, offset):
        counts[sys._getframe(1).f_locals['self'].name] += 1
    monitor.use_tool_id(slot,'Research indicator launches')
    try:
        monitor.register_callback(slot,monitor.events.PY_START,observe)
        monitor.set_local_events(slot,_Kernel.__call__.__code__,monitor.events.PY_START)
        yield counts
    finally:
        monitor.set_local_events(slot,_Kernel.__call__.__code__,0)
        monitor.register_callback(slot,monitor.events.PY_START,None)
        monitor.free_tool_id(slot)


class IndicatorBatchPerformanceTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('ATM_PROFILE_MARKET_WEEK')=='confirm',
                         'Use the frozen public market archive on the GPU test server')
    def test_market_week_indicators_and_causal_partitions(self):
        from gpu_regression_market import TARGETS
        from test_gpu_indicator_profile import ProfileModel, settings
        import psutil
        day, week = 1440, 10080
        with Market(DEFAULT_ARCHIVE) as market:
            digits = {s:market.markets[s] for s in list(market.markets)[:3]}
            raw = {s:{t:market.rows(s,t,market.start,market.start+week*60) for t in TARGETS}
                   for s in digits}
            record = dict(start=market.start,bars=week+1,archive=market.archive_id,
                          symbols=list(digits),device=torch.cuda.get_device_name(),precision=64)
        config = settings()
        config['IVP'].update(nSamples=30,gammaFactor=.05,distance=5,prominence=.1,height=.5)
        models = {'profile':ProfileModel()}
        specs = tuple(FeatureSpec(code+'_'+field,0,'indicator',field,code,tuple(params.items()),
                                  closed=code!='NNA') for code,params in config.items()
                      for field in (('NNA',) if code=='NNA' else get_plugin(code).FIELDS))
        record.update(features=repr(specs),model_seed=419,modules=list(config))
        def measure(chunk, change=None, length=week+1, include_ivp=True):
            columns = specs if include_ivp else tuple(f for f in specs if f.analysis!='IVP')
            engine = StreamingAnalysis(digits,dict.fromkeys(raw,columns),precision=64,models=models)
            outputs, elapsed, peak, rss = [], 0., 0, 0
            try:
                for offset in range(0,length,chunk):
                    lo = record['start']+offset*60
                    hi = record['start']+min(offset+chunk,length)*60
                    block = {s:{t:{k:v for k,v in data.items() if lo<=k<hi}
                                for t,data in tables.items()} for s,tables in raw.items()}
                    if change is not None and lo<=change<hi:
                        for target,table in block[next(iter(raw))].items():
                            if change in table:
                                row = list(table[change])
                                for col in (range(2,6) if target=='kline' else (2,)):
                                    if row[col] is not None:
                                        row[col] *= 1.2
                                table[change] = row
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    result = engine.prepare(block).features
                    torch.cuda.synchronize()
                    elapsed += time.perf_counter()-start
                    peak = max(peak,torch.cuda.max_memory_allocated())
                    outputs.append(result.cpu())
                    del result
                    rss = max(rss,psutil.Process().memory_info().rss)
            finally:
                engine.clear()
            return torch.cat(outputs,dim=1),dict(seconds=elapsed,kips=len(raw)*length/elapsed/1000,
                                                  peak_mib=peak/2**20,sampled_rss_mib=rss/2**20)
        measure(128,length=128)
        _,record['without_ivp'] = measure(week,include_ivp=False)
        reference,record['weekly'] = measure(week)
        daily,record['daily'] = measure(day)
        self.assertEqual(reference.shape,(len(raw),week+1,len(specs)))
        def equal(a,b):
            torch.testing.assert_close(a,b,atol=0,rtol=0,equal_nan=True)
        equal(reference,daily)
        for boundary,original in ((day,daily),(week,reference)):
            changed,_ = measure(boundary,record['start']+boundary*60,length=boundary+1)
            equal(changed[:,:boundary],original[:,:boundary])
            equal(changed[1:,boundary],original[1:,boundary])
            self.assertTrue(bool((changed[0,boundary]-original[0,boundary]).abs().gt(0).any()))
        path = ROOT/('week_'+str(time.time_ns())+'.json')
        with path.open('x',encoding='utf-8') as target:
            json.dump(record,target,allow_nan=False)
        print('WEEK',path.name,record['without_ivp'],record['weekly'],record['daily'])

    @unittest.skipUnless(os.environ.get('ATM_PROFILE_GROUP') in ('ordinary','ivp','nna'),
                         'Select an isolated indicator group for timing')
    def test_group_coverage_and_cost(self):
        """Measure production paths, counting driver launches outside timed iterations."""
        from test_gpu_analysis import marketRows, PRECISIONS
        from test_gpu_indicator_profile import ProfileModel, settings
        import psutil
        group = os.environ['ATM_PROFILE_GROUP']
        config = settings()
        codes = dict(ordinary=tuple(c for c in config if c not in ('IVP','NNA')),
                     ivp=('IVP',),nna=('NNA',))[group]
        models = {'profile':ProfileModel()} if group=='nna' else None
        specs = tuple(FeatureSpec(code+'_'+field,0,'indicator',field,code,
                      tuple(config[code].items()),closed=code!='NNA')
                      for code in codes for field in (('NNA',) if code=='NNA' else get_plugin(code).FIELDS))
        bars = 240
        raw = {}
        for index in range(10):
            data = marketRows(bars)
            for tick, row in data['kline'].items():
                for col in range(2,6):
                    row[col] += index * (1 if tick<7800 else 1.5)
                data['metric'][tick][2] += index * (tick//60%7)
            raw['TEST'+str(index)] = data
        digits = dict.fromkeys(raw,PRECISIONS)
        def full():
            return build_analysis(raw,digits,specs,precision=64,models=models).features
        def stream():
            engine = StreamingAnalysis(digits,dict.fromkeys(raw,specs),precision=64,models=models)
            try:
                return engine.prepare(raw).features
            finally:
                engine.clear()
        conditions = dict(group=group,symbols=list(raw),bars=bars,specs=repr(specs),precision=64,
            fixture=hashlib.sha256(repr(raw).encode()).hexdigest(),gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),warmup=1,repeats=5)
        recording = os.environ.get('ATM_RECORD_INDICATOR_BASELINE')=='confirm'
        reference = ROOT/(group+'_reference.npz')
        if recording:
            self.assertFalse(reference.exists(),'Do not overwrite the original measurements')
        outputs, report = {}, {}
        for path,run in (('full',full),('stream',stream)):
            with _launches() as calls:
                observed = run()
            outputs[path] = observed.cpu().numpy()
            self.assertTrue(np.isfinite(outputs[path]).any())
            del observed
            times = []
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            for _ in range(conditions['repeats']):
                start = time.perf_counter()
                values = run()
                torch.cuda.synchronize()
                times.append((time.perf_counter()-start)*1000)
                del values
            median = statistics.median(times)
            report[path] = dict(milliseconds=times,median_ms=median,kips=bars*len(raw)/median,
                calls=dict(calls),launches=sum(calls.values()),peak_mib=torch.cuda.max_memory_allocated()/2**20,
                rss_mib=psutil.Process().memory_info().rss/2**20)
            if not recording:
                with np.load(reference,allow_pickle=False) as saved:
                    self.assertEqual(json.loads(str(saved['conditions'])),conditions)
                    np.testing.assert_array_equal(outputs[path],saved[path])
            print('GROUP_COST',group,path,json.dumps(report[path]),flush=True)
        if recording:
            ROOT.mkdir(exist_ok=True)
            with reference.open('xb') as handle:
                np.savez(handle,conditions=json.dumps(conditions),**outputs)
        with (ROOT/(group+'_'+str(time.time_ns())+'.json')).open('x',encoding='utf-8') as handle:
            json.dump(dict(conditions=conditions,recording=recording,report=report),handle,indent=2)

    def test_distinct_sma_jobs_for_strategy_and_model(self):
        from test_gpu_analysis import marketRows, PRECISIONS
        from research.core.simulation.gpu.indicator_batch import launch_batch_kernel

        class Model:
            def getInputs(self):
                return [dict(source='analysis',target='SMA_0',field='SMA',intervalID=0,normalization='none')]
            def getNKlines(self):
                return 3
            def getDevice(self):
                return 'cuda'
            def forward(self,inputData):
                return torch.sigmoid(inputData.mean(dim=(1,2))*.01)[:,None]

        raw = {s:marketRows(71) for s in ('A','B')}
        for row in raw['B']['kline'].values():
            row[5] += .25
        settings = {s:{0:{'SMA_0':dict(nSamples=3)}} for s in raw}
        model = FeatureSpec('score',0,'indicator','NNA','NNA',(('nnCode','mlp'),),closed=False)
        primary = FeatureSpec('price',0,'indicator','SMA','SMA',(('nSamples',3),))
        extra = FeatureSpec('second',0,'indicator','SMA','SMA',(('nSamples',7),))
        specs = dict(A=(primary,model,extra),B=(primary,model,primary))
        monitor, counts = sys.monitoring, []
        slot = next(i for i in range(5,-1,-1) if monitor.get_tool(i) is None)
        def observe(code, offset):
            frame = sys._getframe(1).f_locals
            counts.append((frame['code'],len(frame['jobs'])))
        monitor.use_tool_id(slot,'Indicator job count')
        try:
            monitor.register_callback(slot,monitor.events.PY_START,observe)
            monitor.set_local_events(slot,launch_batch_kernel.__code__,monitor.events.PY_START)
            original = None
            for reverse in (False,True):
                counts.clear()
                ordered = {s:tuple(reversed(row)) if reverse else row for s,row in specs.items()}
                engine = StreamingAnalysis(dict.fromkeys(raw,PRECISIONS),ordered,models={'mlp': Model()},
                    analysis_parameters=settings)
                try:
                    result = engine.prepare(raw).features
                finally:
                    engine.clear()
                self.assertEqual(counts,[('SMA',3)])
                if reverse:
                    torch.testing.assert_close(result.flip(-1),original,rtol=0,atol=0,equal_nan=True)
                else:
                    original = result
                    self.assertTrue(bool(torch.isfinite(result[:,10:,1]).all()))
                    self.assertFalse(torch.equal(result[0,10:,0],result[0,10:,2]))
                    torch.testing.assert_close(result[1,:,0],result[1,:,2],rtol=0,atol=0,equal_nan=True)
        finally:
            monitor.set_local_events(slot,launch_batch_kernel.__code__,0)
            monitor.register_callback(slot,monitor.events.PY_START,None)
            monitor.free_tool_id(slot)

    def test_ragged_jobs_previews_and_state(self):
        from test_gpu_analysis import marketRows, cudaTables, PRECISIONS
        from test_gpu_indicator_profile import settings
        from research.core.simulation.gpu.streaming import IndicatorContinuation
        from research.core.simulation.gpu.indicator_batch import advance_many, preview_many
        def equal(actual, expected):
            torch.testing.assert_close(actual,expected,rtol=0,atol=0,equal_nan=True)
        for bits in (32,64):
            jobs = []
            for index,(code,defaults) in enumerate(settings().items()):
                if code in ('IVP','NNA'):
                    continue
                for count,period in ((1,3),(127,5),(128,7),(129,9),(185,16)):
                    params = dict(defaults)
                    if 'nSamples' in params:
                        params['nSamples'] = period
                    if code in ('BOL','VOL'):
                        params['MAType'] = ('SMA','WMA','EMA')[period%3]
                    if code == 'BOL':
                        params['bandWidth'] = 2.
                    digits = dict(PRECISIONS,price=2+index%5)
                    data = cudaTables(marketRows(count+20,missing=True),bits)
                    single, batch = [IndicatorContinuation(code,params,digits,precision=bits,device='cuda',
                        max_bytes=32*1024**2) for _ in range(2)]
                    jobs.append((single,batch,data,count))
            for step in ('seed','preview','preview','commit'):
                requests, expected = [], []
                for single,batch,data,count in jobs:
                    tables = {key:value[:count] if step=='seed' else value[count:]
                              for key,value in data.items() if key in single.required}
                    if step == 'preview':
                        requests.append((batch,tables))
                        expected.append(single.preview(tables))
                    else:
                        requests.append((batch,tables,True))
                        expected.append(single.advance(tables))
                actual = preview_many(requests) if step=='preview' else advance_many(requests)
                self.assertEqual(len(actual),len(expected))
                for (single,batch,_,count),result,reference in zip(jobs,actual,expected):
                    with self.subTest(precision=bits,code=batch.analysis,count=count,phase=step):
                        equal(result,reference)
                        equal(batch.tail,single.tail)
                        equal(batch.output_tail,single.output_tail)
                        self.assertEqual(batch.processed,single.processed)
                jobs.reverse()

    def test_fixed_ten_symbol_requests(self):
        self.assertTrue(torch.cuda.is_available())
        with Market(DEFAULT_ARCHIVE) as market:
            raw = {symbol:{'kline':market.rows(symbol,'kline',market.start,market.start+1439*60)}
                   for symbol in market.markets}
            precisions = market.markets
            archive = market.archive_id
        features = _features()
        def full():
            return build_analysis(raw,precisions,features,precision=64).features
        def stream():
            engine = StreamingAnalysis(precisions,dict.fromkeys(raw,features),precision=64)
            try:
                return engine.prepare(raw).features
            finally:
                engine.clear()

        recording = os.environ.get('ATM_RECORD_INDICATOR_BASELINE') == 'confirm'
        reference = ROOT/'original.npz'
        metadata = ROOT/'original.json'
        conditions = dict(symbols=list(raw), bars=1440, precision=64,
            features=repr(features), archive=archive, gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__), warmup=1, repeats=5)
        if recording:
            self.assertFalse(reference.exists() or metadata.exists(),'Preserved original already exists')
        else:
            original = json.loads(metadata.read_text(encoding='utf-8'))
            self.assertEqual(original['conditions'],conditions)
            with reference.open('rb') as stream_file:
                self.assertEqual(hashlib.file_digest(stream_file,'sha256').hexdigest(),original['sha256'])
        outputs, report = {}, {}
        for name,run in (('full',full),('stream',stream)):
            with _launches() as launches:
                observed = run()
            self.assertTrue(launches)
            outputs[name] = observed.cpu().numpy()
            del observed
            if not recording:
                with np.load(reference,allow_pickle=False) as saved:
                    np.testing.assert_array_equal(outputs[name],saved[name])
            times = []
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            for _ in range(conditions['repeats']):
                started = time.perf_counter()
                values = run()
                torch.cuda.synchronize()
                times.append(1000*(time.perf_counter()-started))
                del values
            median = statistics.median(times)
            report[name] = dict(milliseconds=times,median_ms=median,kips=len(raw)*1440/median,
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                calls=dict(launches), driver_launches=sum(launches.values()))
            if not recording:
                report[name]['change_percent'] = (median/original['report'][name]['median_ms']-1)*100
            print('INDICATOR_TIMING',name,json.dumps(report[name]),flush=True)
        np.testing.assert_array_equal(outputs['full'],outputs['stream'])
        ROOT.mkdir(exist_ok=True)
        if recording:
            with reference.open('xb') as stream_file:
                np.savez(stream_file,**outputs)
            with reference.open('rb') as stream_file:
                digest = hashlib.file_digest(stream_file,'sha256').hexdigest()
        else:
            metadata = ROOT/(str(time.time_ns())+'.json')
            digest = original['sha256']
        with metadata.open('x',encoding='utf-8') as stream_file:
            json.dump(dict(conditions=conditions,sha256=digest,report=report),stream_file,indent=2)
