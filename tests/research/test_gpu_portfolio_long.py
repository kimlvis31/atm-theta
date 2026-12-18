"""Opt-in offline two-year PATHFINDER replay, one parameter set, no search."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib
import os
import statistics
import time
import unittest


def _timestamp(date):
    return int(datetime.fromisoformat(date).replace(tzinfo=timezone.utc).timestamp())


_START = _timestamp('2024-07-01')
_CHECKS = tuple((_timestamp(day)-_START)//60 for day in
                ('2024-07-08', '2025-01-01', '2025-07-01', '2026-01-01', '2026-07-01'))
_BARS = _CHECKS[-1]
_MIB = 1024**2


def _read_symbol(symbol):
    import numpy as np
    from common import constants
    from gpu_portfolio_data import _generate_pathfinder, _history, _pathfinder
    prices = np.empty((_BARS,4), dtype=np.float64)
    features = np.empty((_BARS,5), dtype=np.float64)
    results, scalars, previous = {}, {}, {}
    missing = {}
    # Compare the first split with the existing contiguous one-week fixture.
    weekly = _pathfinder(symbol,_START,_CHECKS[0])
    _history.cache_clear()
    begin = 0
    while begin < _BARS:
        end = min(begin+14*1440, _BARS) if begin else 3*1440
        data, config, precision, raw = _history(symbol,_START+60*begin,end-begin)
        prices[begin:end] = data
        for name, rows in raw.items():
            missing[name] = missing.get(name,0)+sum(row[-1]==constants.FORMATTEDDATATYPE_DUMMY
                                                    for row in rows.values())
        features[begin:end] = _generate_pathfinder(precision,raw,data,results,scalars,previous)
        if begin < _CHECKS[0] <= end:
            np.testing.assert_array_equal(weekly,features[:_CHECKS[0]])
            print('LONG_SPLIT_OK',symbol,flush=True)
        # One full day exceeds all minute lookbacks for these fixed STS parameters.
        keep = _START+(end-1440)*60
        previous = {ts:row for ts,row in raw['kline'].items() if ts>=keep}
        scalars = {ts:row for ts,row in scalars.items() if ts>=keep}
        _history.cache_clear()
        del raw
        begin = end
    np.testing.assert_array_equal(features[:,2],prices[:,3])
    print('LONG_DATA',symbol,missing,np.isfinite(features[:,3:]).sum(axis=0).tolist(),
          hashlib.sha256(prices.tobytes()).hexdigest(),hashlib.sha256(features.tobytes()).hexdigest(),flush=True)
    return prices,features,config


def _cpu_replay(symbols,times,prices,configs,analysis,params,trace=None):
    import numpy as np
    from test_gpu_portfolio_parity import advance_cpu,create_cpu,evaluate_cpu,snapshot_cpu
    from test_gpu_portfolio_pathfinder import _KEYS
    sim = create_cpu(symbols,times,configs,tef_function='PATHFINDER',tef_params=params)
    snapshots = {}
    started = time.perf_counter()
    for i,t in enumerate(times):
        timestamp = int(t)
        advance_cpu(sim,symbols,timestamp,prices[:,i])
        if trace is not None:
            trace[i,0]=len(sim._Simulation__tradeLogs)
            for j,symbol in enumerate(symbols):
                trace[i,j+1]=sim._Simulation__positions[symbol]['quantity']
            trace[i,-1]=sim._Simulation__assets['USDT']['walletBalance']
        if i+1 in _CHECKS:
            snapshots[i+1] = snapshot_cpu(sim,symbols)
            print('LONG_CPU',i+1,snapshots[i+1].tolist(),time.perf_counter()-started,flush=True)
        values = {symbol:dict(zip(_KEYS,(None if np.isnan(x) else float(x) for x in analysis[j,i])))
                  for j,symbol in enumerate(symbols)}
        evaluate_cpu(sim,timestamp,values)
    print('LONG_CPU_SECONDS',time.perf_counter()-started,flush=True)
    return snapshots


def _check_fp64_path(test,symbols,times,prices,configs,analysis,params,strategy,initial):
    """Compare each execution minute, then re-run the regular untraced kernel."""
    import numpy as np
    import torch
    from research.core.simulation.gpu.engine import GPUSimulator
    expected=np.empty((len(times),len(symbols)+2),dtype=np.float64)
    _cpu_replay(symbols,times,prices,configs,analysis,params,trace=expected)
    tensors=[torch.as_tensor(a,device='cuda',dtype=torch.float64)
             for a in (prices,analysis,params[None])]
    trace=torch.empty(expected.shape,device='cuda',dtype=torch.float64)
    engine=GPUSimulator()
    def run(path):
        return engine.evaluate(*tensors,configs,initial_balance=initial,
                               strategy=strategy,precision=64,trace=path)
    result=run(trace)
    observed=trace.cpu().numpy()
    plain=run(None)
    test.assertTrue(torch.equal(result.stats,plain.stats))
    test.assertTrue(torch.equal(result.positions,plain.positions))
    for n in _CHECKS:
        print('LONG_TRACE',n,observed[n-1].tolist(),flush=True)
    for j,field in enumerate(('trades',*symbols,'wallet')):
        rows=np.flatnonzero(expected[:,j]!=observed[:,j])
        print('LONG_FP64',field,'differences',len(rows),'max_abs',
              np.max(np.abs(expected[:,j]-observed[:,j])).item(),flush=True)
        if len(rows):
            i=int(rows[0])
            print('LONG_FIRST',field,i+1,int(times[i]),'CPU',expected[max(0,i-1):i+1].tolist(),
                  'GPU',observed[max(0,i-1):i+1].tolist(),flush=True)
    np.testing.assert_array_equal(expected,observed)
    np.testing.assert_array_equal(expected[-1],[plain.field('trade_count').item(),
                                  *plain.positions[0,:,0].tolist(),plain.field('wallet_balance').item()])


@unittest.skipUnless(os.getenv('ATM_PORTFOLIO_TEST')=='confirm' and os.getenv('ATM_PORTFOLIO_LONG')=='confirm',
                     'Requires explicit offline long replay')
class LongPortfolio(unittest.TestCase):
    def testTwoYears(self):
        import numpy as np
        import torch
        from gpu_portfolio_data import SYMBOLS
        from research.core.simulation.gpu.engine import GPUSimulator
        from research.core.simulation.gpu.strategies import pathfinder_strategy
        from test_gpu_portfolio_pathfinder import _INITIAL, _PROJECT
        if not torch.cuda.is_available():
            self.skipTest('CUDA required')
        started = time.perf_counter()
        with ProcessPoolExecutor(max_workers=len(SYMBOLS)) as pool:
            rows = list(pool.map(_read_symbol,SYMBOLS))
        prices,analysis,configs = zip(*rows)
        prices,analysis = np.stack(prices),np.stack(analysis)
        del rows
        times = _START+np.arange(_BARS,dtype=np.int64)*60
        model = importlib.import_module('data.common.trading_strategies.tef.functions.teff_PATHFINDER')
        params = np.array([[d['defaultValue'] for d in model.DESCRIPTOR] for _ in SYMBOLS],dtype=np.float64)
        self.assertEqual(params.shape,(3,24))
        self.assertEqual(prices.shape,(3,1051200,4))
        self.assertEqual(analysis.shape,(3,1051200,5))
        print('LONG_READY',torch.cuda.get_device_name(),time.perf_counter()-started,flush=True)
        engine = GPUSimulator()
        strategy = pathfinder_strategy(_PROJECT)
        if os.getenv('ATM_PORTFOLIO_TRACE')=='confirm':
            return _check_fp64_path(self,SYMBOLS,times,prices,configs,analysis,params,strategy,_INITIAL)
        samples = {32:[],64:[]}
        checks = {32:{},64:{}}
        references = {}

        def measure(bits, length, timed):
            dtype = torch.float32 if bits==32 else torch.float64
            torch.cuda.synchronize()
            baseline = torch.cuda.memory_allocated()
            tensors = [torch.as_tensor(np.ascontiguousarray(a),device='cuda',dtype=dtype)
                       for a in (prices[:,:length],analysis[:,:length],params[None])]
            torch.cuda.synchronize()
            loaded = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter_ns()
            result = engine.evaluate(*tensors,configs,initial_balance=_INITIAL,
                                     strategy=strategy,precision=bits)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter_ns()-start)/1e6
            peak = torch.cuda.max_memory_allocated()
            stats,positions = result.stats.cpu(),result.positions.cpu()
            self.assertTrue(torch.isfinite(stats).all().item())
            self.assertTrue(torch.isfinite(positions).all().item())
            if timed:
                self.assertTrue(torch.equal(stats,references[bits][0]))
                self.assertTrue(torch.equal(positions,references[bits][1]))
                samples[bits].append((elapsed,(loaded-baseline)/_MIB,(peak-loaded)/_MIB,(peak-baseline)/_MIB))
                print('LONG_SAMPLE',bits,samples[bits][-1],flush=True)
            else:
                snapshot = np.array([result.field('trade_count').item(),result.field('wallet_balance').item(),
                                     *positions[0,:,0].tolist()])
                checks[bits][length] = snapshot
                print('LONG_GPU',bits,length,snapshot.tolist(),elapsed,flush=True)
                if length==_BARS:
                    references[bits] = stats,positions
                    if os.getenv('ATM_PORTFOLIO_COMPARE')=='confirm':
                        from test_gpu_portfolio_speed import previous_engine
                        previous = previous_engine(aligned=True).evaluate(*tensors,configs,initial_balance=_INITIAL,
                                                              strategy=strategy,precision=bits)
                        for actual,old in ((stats,previous.stats),(positions,previous.positions)):
                            self.assertTrue(actual.numpy().tobytes()==old.cpu().numpy().tobytes())
                        print('LONG_PREVIOUS_IDENTICAL',bits,length,flush=True)

        for bits in (32,64):
            torch.cuda.empty_cache()
            for length in _CHECKS:
                measure(bits,length,False)
            print('LONG_RESERVED_MIB',bits,torch.cuda.memory_reserved()/_MIB,flush=True)
        for i in range(6):
            for bits in ((64,32) if i%2 else (32,64)):
                measure(bits,_BARS,True)
        for bits,rows in samples.items():
            durations = [row[0] for row in rows]
            print('LONG_SUMMARY',bits,statistics.mean(durations),statistics.median(durations),
                  min(durations),max(durations),np.max(rows,axis=0)[1:].tolist(),flush=True)
        cpu = _cpu_replay(SYMBOLS,times,prices,configs,analysis,params)
        for bits,records in checks.items():
            for length,values in records.items():
                print('LONG_DELTA',bits,length,(values-cpu[length]).tolist(),flush=True)
        for length in _CHECKS:
            with self.subTest(bars=length):
                np.testing.assert_array_equal(checks[64][length],cpu[length])
