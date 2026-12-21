"""Reusable read-only Research IPC optimizer workload; imported by test_research_launch.

Enable ATM_RESEARCH_BENCHMARK=confirm and ATM_RESEARCH_OPTIMIZER_SCALE=confirm.
ATM_OPT_SCALE_WIDTH=1|3|10|50, DAYS=1|7|30, GROUPS=2, CANDIDATES=16,
BITS=32,16 selects analysis and strategy parameter precision; engine stays FP32.
REPEATS=1 (all prefixed ATM_OPT_SCALE_).
COMBINED=ON|OFF (default ON), CHANGES=all|single (default all).
LEDGER=confirm also compares the winner with a recorded standalone simulation.
PROFILE=confirm measures per-module host and stream spans for the first group.
single changes only one analysis setting per group from the baseline; all
changes every setting together. Use the same seed/input settings for paired runs.
No saved model or trading policy is claimed: the existing seeded ProfileModel
is synthetic, and an explicit commodity adapter turns actual values of all 17
indicators plus combined/combined-NNA into target_strategy inputs. Nonfinite
indicator values contribute zero in that test policy; market rows are untouched.
All data are fetched once through the existing Research IPC route and reused.
The optional public market archive contains only market rows and symbol precisions.
"""
import copy
import hashlib
import json
import os
import time
import unittest
import zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor


def _emit(event, **values):
    print(json.dumps(dict(event=event, **values), sort_keys=True, allow_nan=False), flush=True)


def _commodity_policy(values):
    """Existing scale-test policy; preserve its warmup and field weighting."""
    import torch
    valid = torch.isfinite(values[:,1:]) & torch.isfinite(values[:,:-1])
    delta = (values[:,1:]-values[:,:-1])/(1+values[:,:-1].abs())
    terms = torch.where(valid, torch.tanh(delta), torch.zeros_like(delta))
    signal = torch.nn.functional.pad(terms.mean(dim=2), (1,0))
    direction = torch.sign(signal)
    return torch.stack((direction, .1 + .4*signal.abs()), dim=2).contiguous()


def run_regression_search(test, market, output_dir, reference_dir, chunk_days, *, buffer_count=1):
    """Permanent fixed-input baseline; invoked only by the opt-in regression runner."""
    from gpu_regression_search import run_regression_search as run
    return run(test, market, output_dir, reference_dir, chunk_days, buffer_count=buffer_count)


_ARCHIVE = Path(__file__).resolve().parent / 'result_benchmark_public_7d' / 'market.zip'
_START = 1719792000
_TARGETS = ('kline', 'depth', 'metric', 'aggTrade')


def export_public_market(test, ipc, coverage):
    """Write seven days of public quotes via the read-only Research data manager."""
    from research.core.cli.gpu_market import fetch_rows
    markets = coverage(_START, 10080)
    symbols = list(markets)[:50]
    test.assertEqual(len(symbols), 50)
    precision = {s: {k: markets[s][k] for k in ('price','quantity','quote')} for s in symbols}
    _ARCHIVE.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(_ARCHIVE, 'x', zipfile.ZIP_DEFLATED, compresslevel=1) as out, ThreadPoolExecutor(1) as worker:
        for i, symbol in enumerate(symbols, 1):
            test.assertRegex(symbol, r'^\w+USDT$')
            for target in _TARGETS:
                for day in range(7):
                    first = _START + day * 86400
                    request = worker.submit(fetch_rows, ipc, symbol, target, [first,first+1439*60], 90)
                    while not request.done():
                        ipc.processFARRs()
                        time.sleep(.001)
                    payload = json.dumps(list(request.result().values()), separators=(',',':'), allow_nan=False)
                    out.writestr(f'{symbol}/{target}/{day}.json', payload)
            if i % 10 == 0:
                _emit('PUBLIC_EXPORT', symbols=i)
        out.writestr('manifest.json', json.dumps(dict(start=_START, markets=precision)))
    with _ARCHIVE.open('rb') as data:
        _emit('PUBLIC_ARCHIVE', bytes=_ARCHIVE.stat().st_size, sha256=hashlib.file_digest(data,'sha256').hexdigest())


class _PublicMarket:
    def __init__(self, archive):
        self.archive = archive
        manifest = json.loads(archive.read('manifest.json'))
        self.markets = manifest['markets']
        if manifest['start'] != _START or len(self.markets) != 50:
            raise ValueError('Expected 50 public markets starting 2024-07-01 UTC')

    def coverage(self, start, bars):
        if start != _START or bars > 10080:
            raise ValueError('Outside archived market range')
        return self.markets

    def processFARRs(self):
        pass

    def sendFAR(self, *, targetProcess, functionID, functionParams, farrHandler, farrHandlerThread):
        symbol, target = functionParams['symbol'], functionParams['target']
        first, last = functionParams['fetchRange']
        day, offset = divmod(first-_START, 86400)
        if (targetProcess != 'DATAMANAGER' or functionID != 'fetchMarketData' or
                symbol not in self.markets or target not in _TARGETS or not 0 <= day < 7 or
                offset or not first <= last < first+86400):
            raise ValueError('Expected a single day of archived public data')
        rows = json.loads(self.archive.read(f'{symbol}/{target}/{day}.json'))
        farrHandler('DATAMANAGER', 1, dict(result='SDF', data=[tuple(row) for row in rows if row[0] <= last]))
        return 1


class PublicMarketReplayTests(unittest.TestCase):
    _input_fields = dict(SMA='SMA',EMA='EMA',WMA='WMA',VOL='MA_BASE',BOL='MA',MST='MST',NES='NES',
                         WOI='WOI',MFI='MFI',DMIxADX='ADX',MMACD='MMACD',PSAR='PSAR',TPD='TPD',
                         SWING='LSPRICE',STS='S')

    def _markets(self):
        from research.core.cli.gpu_market import fetch_rows
        symbols = ('BTCUSDT','ADAUSDT','XRPUSDT')
        raw = {s:{target:{} for target in _TARGETS} for s in symbols}
        with zipfile.ZipFile(_ARCHIVE) as archive:
            ipc = _PublicMarket(archive)
            precisions = {s:ipc.markets[s] for s in symbols}
            for symbol in symbols:
                for target in _TARGETS:
                    for day in range(7):
                        first = _START + day*86400
                        raw[symbol][target].update(fetch_rows(ipc,symbol,target,[first,first+1439*60],90))
        return symbols,raw,precisions

    @unittest.skipUnless(os.environ.get('ATM_RESEARCH_PUBLIC_NNA') == 'confirm',
                         'Opt-in seven-day indicator to NNA profile')
    def testNeuralIndicatorsOnArchivedMarkets(self):
        """Feed actual indicator histories to the same seeded network at each precision."""
        import statistics
        import torch
        from common.neural_networks.inference import createModel
        from research.core.simulation.nna_inference import create_research_inference_model
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from research.core.simulation.gpu.streaming import StreamingAnalysis
        from test_gpu_indicator_profile import settings
        symbols,raw,precisions = self._markets()
        fields = self._input_fields
        params = {k+'_0':v for k,v in settings().items() if k not in ('IVP','NNA')}
        self.assertEqual(set(params),{code+'_0' for code in fields})
        inputs = [dict(source='analysis',target=code+'_0',field=field,intervalID=0,normalization='minmax')
                  for code,field in fields.items()]
        inputs.append(dict(source='raw',target='kline',field='CLOSEPRICE',normalization='minmax'))
        specs = (FeatureSpec('NN0',0,'indicator','NNA','NNA',(('nnCode','profile'),),closed=False),)
        for network in ('MLP','CNN','RNN'):
            metadata = dict(formatVersion=2,analysisScope='combined',neuralNetworkType=network,
                            nKlines=16,hiddenSize=64,device='cpu',inputs=inputs,minInterval=60)
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(7149)
                metadata['stateDict'] = createModel(metadata).state_dict()
            reference = None
            for inference in (32,16,8):
                model = create_research_inference_model(metadata,device='cuda',precision=inference)
                for bits in (32,16):
                    times,peaks = [],[]
                    for repeat in range(4):
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        base = torch.cuda.memory_allocated()
                        begin = time.perf_counter()
                        stream = StreamingAnalysis(precisions,{s:specs for s in symbols},precision=bits,
                            engine_precision=32,models={'profile':model},analysis_parameters={s:{0:params} for s in symbols})
                        try:
                            packed = stream.prepare(raw)
                        finally:
                            stream.clear()
                        torch.cuda.synchronize()
                        elapsed = time.perf_counter()-begin
                        peak = torch.cuda.max_memory_allocated()-base
                        self.assertEqual(packed.prices.dtype,torch.float64)
                        values = packed.features[:,:,0].cpu().double()
                        del packed
                        if repeat:
                            times.append(elapsed)
                            peaks.append(peak)
                            torch.testing.assert_close(values,first,rtol=0,atol=0,equal_nan=True)
                        else:
                            first = values
                    if reference is None:
                        reference = values
                    both = torch.isfinite(reference)&torch.isfinite(values)
                    self.assertTrue(bool(both.any(dim=1).all()))
                    self.assertFalse(bool(values.isinf().any()))
                    norm = reference[both].norm()
                    self.assertGreater(float(norm),0)
                    wall = statistics.median(times)
                    _emit('PUBLIC_NNA',network=network,bits=bits,inference=inference,seconds=wall,samples=times,
                          symbols=symbols,bars=10080,peak_bytes=max(peaks),symbol_kips=len(symbols)*10.08/wall,
                          finite=int(both.sum()),missing=int((reference.isnan()!=values.isnan()).sum()),
                          only_reference=int((reference.isfinite()&values.isnan()).sum()),
                          only_actual=int((reference.isnan()&values.isfinite()).sum()),
                          direction_agreement_percent=float((reference[both].sign()==values[both].sign()).double().mean()*100),
                          relative_l2_percent=float((values[both]-reference[both]).norm()/norm*100),
                          digest=hashlib.sha256(values.contiguous().numpy().tobytes()).hexdigest())
                del model

    @unittest.skipUnless(os.environ.get('ATM_RESEARCH_PUBLIC_INDICATORS') == 'confirm',
                         'Opt-in seven-day ordinary indicator profile')
    def testOrdinaryIndicatorsOnArchivedMarkets(self):
        """Compare all ordinary outputs on the same quotes, without timing file I/O or assertions."""
        import statistics
        import torch
        from research.core.simulation.gpu.analysis import _PACKAGES
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from research.core.simulation.gpu.streaming import StreamingAnalysis
        from test_gpu_indicator_profile import settings
        symbols,raw,precisions = self._markets()
        cases = {k:v for k,v in settings().items() if k not in ('IVP','NNA')}
        self.assertEqual(len(cases),15)
        specs, columns = [], {}
        for code, params in cases.items():
            start = len(specs)
            for field in _PACKAGES[code][1]:
                specs.append(FeatureSpec(code+'_'+field,0,'indicator',field,code,tuple(params.items()),closed=True))
            columns[code] = slice(start,len(specs))
        features = {s:tuple(specs) for s in symbols}
        def run(bits):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            begin = time.perf_counter()
            stream = StreamingAnalysis(precisions,features,precision=bits,engine_precision=32)
            try:
                packed = stream.prepare(raw)
            finally:
                stream.clear()
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-begin
            peak = torch.cuda.max_memory_allocated()-base
            self.assertEqual(packed.prices.dtype,torch.float64)
            self.assertEqual(tuple(packed.features.shape),(len(symbols),10080,len(specs)))
            return elapsed,peak,packed.features.cpu(),packed.prices.cpu()
        reference = {}
        times, peaks = {32:[],16:[]}, {32:[],16:[]}
        for order in ((32,16),(16,32),(32,16),(16,32),(32,16)):
            for bits in order:
                elapsed,peak,output,prices = run(bits)
                if bits not in reference:
                    reference[bits] = output,prices
                    continue
                torch.testing.assert_close(output,reference[bits][0],rtol=0,atol=0,equal_nan=True)
                torch.testing.assert_close(prices,reference[32][1],rtol=0,atol=0,equal_nan=True)
                times[bits].append(elapsed)
                peaks[bits].append(peak)
        for bits in (32,16):
            wall = statistics.median(times[bits])
            _emit('PUBLIC_INDICATOR_TIME',bits=bits,symbols=symbols,bars=10080,modules=len(cases),
                  fields=len(specs),seconds=wall,samples=times[bits],peak_bytes=max(peaks[bits]),
                  symbol_kips=len(symbols)*10.08/wall,
                  digest=hashlib.sha256(reference[bits][0].contiguous().numpy().tobytes()).hexdigest())
        for code, section in columns.items():
            baseline,actual = (reference[b][0][:,:,section].double() for b in (32,16))
            both = torch.isfinite(baseline)&torch.isfinite(actual)
            self.assertTrue(bool(both.any()),code)
            delta = (actual[both]-baseline[both]).norm()
            norm = baseline[both].norm()
            field = self._input_fields[code]
            index = _PACKAGES[code][1].index(field)
            good = both[:,:,index]
            ref,observed = baseline[:,:,index][good],actual[:,:,index][good]
            self.assertGreater(ref.numel(),0)
            _emit('PUBLIC_INDICATOR_ERROR',module=code,checked=actual.numel(),finite=int(both.sum()),
                  field=field,field_pairs=ref.numel(),field_negative=int((observed<0).sum()),
                  field_l2_percent=float((observed-ref).norm()/ref.norm()*100) if ref.norm() else None,
                  field_flips=int((observed.sign()!=ref.sign()).sum()),
                  field_only_reference=int((baseline[:,:,index].isfinite()&actual[:,:,index].isnan()).sum()),
                  field_only_actual=int((baseline[:,:,index].isnan()&actual[:,:,index].isfinite()).sum()),
                  changed=int(((baseline!=actual)&both).sum()),
                  flips=int(((baseline.sign()!=actual.sign())&both).sum()),
                  missing=int((actual.isnan()!=baseline.isnan()).sum()),
                  infinite=int(actual.isinf().sum()),
                  relative_l2_percent=float(delta/norm*100) if norm else None)
            self.assertFalse(bool(actual.isinf().any()),code)

    @unittest.skipUnless(os.environ.get('ATM_RESEARCH_PUBLIC_REPLAY') == 'confirm', 'Opt-in public market benchmark')
    def testRegisteredStrategies(self):
        with zipfile.ZipFile(_ARCHIVE) as archive:
            ipc = _PublicMarket(archive)
            measure_registered_search(self, Path(__file__).resolve().parents[2], ipc, ipc.coverage)


def _peak_rss():
    if os.name == 'nt':
        import psutil
        return psutil.Process().memory_info().peak_wset
    import resource
    import sys
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1024 if sys.platform.startswith('linux') else 1)


def observe_registered_inputs(test):
    """Observe a prior FP32 result by balance and count. No inputs are replaced in either run."""
    from unittest.mock import patch
    from functools import wraps
    import torch
    from research.core.simulation.gpu.engine import GPUSimulator
    evaluate = GPUSimulator.evaluate
    captured = {}
    balance = float(os.environ['ATM_RESEARCH_OBSERVE_BALANCE'])
    trades = int(os.environ['ATM_RESEARCH_OBSERVE_TRADES'])
    @wraps(evaluate)
    def observed(self,prices,analysis,candidates,configs,**options):
        result = evaluate(self,prices,analysis,candidates,configs,**options)
        if options.get('precision')!=32:
            return result
        searching = options.get('operation')=='optimization'
        if searching:
            matches = ((result.field('wallet_balance')==balance) &
                       (result.field('trade_count')==trades)).nonzero().flatten()
            if not len(matches) or captured:
                return result
            number = int(matches[0])
        else:
            number = 0
        values = dict(prices=prices,analysis=analysis,parameters=candidates[number],timestamps=options.get('timestamps'))
        snapshot = {key:value.detach().cpu().clone() for key,value in values.items() if value is not None}
        snapshot['configs'] = [vars(c).copy() for c in configs]
        snapshot['options'] = {k:options.get(k) for k in ('initial_balance','precision','engine_precision',
            'analysis_precision','strategy_parameter_precision','inference_precision','consider_slippage','partial_limit_fills')}
        if searching:
            captured.update(snapshot)
            captured['symbols'] = tuple(configs)
            _emit('WINNER_INPUT_CAPTURE',index=number,group_size=len(candidates))
        elif captured:
            for index,(left,right) in enumerate(zip(captured['configs'],snapshot['configs'])):
                fields=[key for key in left if left[key]!=right.get(key)]
                if fields:_emit('WINNER_CONFIG_DIFF',symbol_index=index,fields=fields)
            _emit('WINNER_OPTIONS',search=captured['options'],replay=snapshot['options'])
            for key,actual in snapshot.items():
                if not isinstance(actual,torch.Tensor):
                    continue
                expected=captured[key]
                differences=[]
                if expected.shape==actual.shape:
                    unequal=~((expected==actual)|(expected.isnan()&actual.isnan()))
                    for index in unequal.nonzero()[:6].tolist():
                        differences.append((index,str(float(expected[tuple(index)])),str(float(actual[tuple(index)]))))
                    count=int(unequal.sum())
                else:
                    count=None
                _emit('WINNER_INPUT_DIFF',field=key,count=count,search_shape=list(expected.shape),
                      replay_shape=list(actual.shape),types=[str(expected.dtype),str(actual.dtype)],examples=differences)
            # Separate diagnostic calls using the production kernel. Keep their
            # observations independent of the saved search and replay results.
            test.assertTrue(torch.equal(captured['parameters'],snapshot['parameters']))
            test.assertTrue(torch.equal(captured['prices'],snapshot['prices']))
            for label,features in [('search',captured['analysis'].to(analysis.device)),('replay',analysis)]:
                for model,settings in [('search',captured['symbols']),('replay',configs)]:
                    check=evaluate(self,prices,features,candidates,settings,**options)
                    _emit('WINNER_ISOLATION',analysis=label,margin=model,
                          balance=float(check.field('wallet_balance')[0]),trades=int(check.field('trade_count')[0]))
        return result
    test.enterContext(patch.object(GPUSimulator,'evaluate',observed))


def _evolve_registered(test,project,ipc,data,assignments,points,bits,configs):
    """Exercise the real queue, result store and TC handoff on the same ordered input."""
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from research.core.cli.gpu_jobs import OptimizationJobs
    import torch
    steps = int(os.environ.get('ATM_OPT_SCALE_STEPS','12'))
    test.assertTrue(3 <= steps <= 100)
    test.assertIn(bits,(16,32))
    settings = dict(seeker_points=points,batch_size=min(52000,points*7),max_steps=steps,
                    repetitions=1,seed=1729,scoring_samples=min(5,steps-1),
                    termination_threshold=.0001,repopulation_interval=3)
    code = 'registered_' + str(bits)
    data = dict(data,enginePrecision=32,analysisPrecision=bits,strategyParameterPrecision=bits,optimizer=settings,jobCode=code)
    with TemporaryDirectory(dir=Path(__file__).parent,prefix='result_benchmark_') as directory:
        jobs = OptimizationJobs(directory)
        def job(name):
            return dict(kind='optimization',input=dict(data,jobCode=name),project=str(project),
                        ipcA=ipc,paths={'market':data['data']['market']},configs=configs)
        def poll():
            ipc.processFARRs()
            time.sleep(.001)
        try:
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            jobs.start(job(code))
            queued = jobs.start(job(code+'_discard'))
            test.assertEqual(jobs.pause(queued)['state'],'paused')
            test.assertEqual(jobs.resume(queued)['state'],'queued')
            jobs.cancel(queued)
            test.assertEqual(jobs.status(queued)['state'],'cancelled')
            observed, paused = [], False
            while True:
                poll()
                state = jobs.status(code)
                test.assertLess(time.perf_counter()-start,7200)
                progress = state['progress']
                if progress and (not observed or observed[-1]['step'] != progress['step']):
                    observed.append(progress)
                    _emit('REGISTERED_STEP',bits=bits,**progress)
                    if not paused and not progress['stopped'] and progress['step']<steps and state['state']=='running':
                        test.assertEqual(jobs.pause(code)['state'],'paused')
                        for _ in range(10):
                            poll()
                        test.assertEqual(jobs.resume(code)['state'],'running')
                        paused = True
                if state['state'] in ('completed','cancelled','failed'):
                    test.assertEqual(state['state'],'completed',state.get('error'))
                    break
            elapsed = time.perf_counter()-start
            test.assertTrue(paused)
            test.assertEqual([row['step'] for row in observed],list(range(1,observed[-1]['step']+1)))
            test.assertTrue(observed[-1]['stopped'] or observed[-1]['step']==steps)
            test.assertEqual(jobs.store.list(),[code])
            saved = jobs.store.read(code)['results']
            test.assertEqual(len(saved),len(assignments))
            trades, mst = {}, {}
            scores = [r['score'] for r in saved['0']['records']]
            test.assertEqual(sorted(set(scores)),scores)
            test.assertEqual(scores[-1],observed[-1]['best_score'])
            best = saved['0']['bestResult']
            for i,(symbol,name) in enumerate(assignments.items()):
                entry = saved[str(i)]
                test.assertEqual(entry['config']['engineArithmetic'],'FP32')
                test.assertEqual([entry['config'][key] for key in
                    ('enginePrecision','analysisPrecision','strategyParameterPrecision')],[32,max(32,bits),bits])
                test.assertEqual(entry['config']['statisticsPrecision'],64)
                test.assertEqual(entry['positionSymbol'],symbol)
                test.assertEqual(entry['bestResult'],entry['records'][-1])
                test.assertEqual(scores,[r['score'] for r in entry['records']])
                tc = jobs.store.read_trade_config(code,i)
                test.assertEqual(tc.get('teff_functionType',tc.get('strategyType')),name)
                params = entry['bestResult']['modelParams']
                test.assertEqual(tc.get('teff_functionParams',tc.get('strategyParams')),
                                 params['strategy'] if isinstance(params,dict) else params)
                trades[symbol] = tc
                if name=='PATHFINDER':
                    mst[symbol] = entry['config']['analysisParameters']['5']['MST_0']['nSamples']
            total = sum(row['evaluations'] for row in observed)
            span = data['data']['market']['simulationRange']
            _emit('REGISTERED_EVOLUTION',bits=bits,steps=len(observed),points=points,evaluations=total,
                  stopped=observed[-1]['stopped'],repopulated=sum(v['repopulated'] for v in observed),
                  initial_score=observed[0]['best_score'],score=best['score'],records=len(scores),
                  seconds=elapsed,symbol_kips=total*len(assignments)*(span[1]-span[0])/60/elapsed/1000,
                  cuda_peak_bytes=torch.cuda.max_memory_allocated(),balance=best['finalBalance'],
                  trades=best['nTrades'],saved_targets=len(trades),pause_resume=paused)
            return dict(assignments=assignments,trades=trades,mst=mst,span=span,
                        enginePrecision=32,analysisPrecision=max(32,bits),strategyParameterPrecision=bits,
                        inferencePrecision=data.get('inferencePrecision',32),
                        initial=data['initialBalance'],best=best)
        finally:
            jobs.close()


def measure_registered_search(test, project, ipc, coverage):
    """Opt in with ATM_RESEARCH_REGISTERED_SEARCH. Same ordered candidates, own strategy per symbol."""
    import torch
    from common.trade_core import margin
    from common.trade_strat.teffunctions import TEFFUNCTIONS_DESCRIPTORS
    from research.core.cli import gpu_jobs
    from research.core.optimization.parameter_optimizer import ParameterSpace, ParameterSpec, SimulationObjective
    from research.core.simulation.gpu.engine import SymbolConfig
    from research.core.simulation.gpu.strategy_registry import load_registry
    from test_gpu_tef_parity import TEFRealMarketParityTests
    start = 1719792000
    bars, width, count = (int(os.environ.get('ATM_OPT_SCALE_' + key, default)) for key, default
                          in (('BARS',1440),('WIDTH',10),('CANDIDATES',32)))
    test.assertIn(bars, (240,1440,10080,43201,86401))
    test.assertIn(width, (10,50))
    test.assertTrue(4 <= count <= 52000)
    bits_list = tuple(map(int,os.environ.get('ATM_OPT_SCALE_BITS','32,16').split(',')))
    test.assertTrue(bits_list and set(bits_list) <= {16,32})
    markets = coverage(start, bars)
    symbols = tuple(markets)[:width]
    test.assertEqual(len(symbols), width)
    registry = load_registry(project)
    names = tuple(sorted(set(TEFFUNCTIONS_DESCRIPTORS).intersection(registry.names()))) + ('example_momentum',)
    test.assertLessEqual(len(names),width)
    assignments = {symbol:names[i % len(names)] for i,symbol in enumerate(symbols)}
    base = gpu_jobs.prepare(project,'example_pathfinder_market.json','optimization')['input']
    definitions, settings, inputs, owners = {}, {}, {}, {}
    for symbol, name in assignments.items():
        spec = registry.resolve(name)
        precision = markets[symbol]
        inputs[symbol] = dict(isolated=True, leverage=1, allocation_ratio=1/width,
            price_precision=precision['price'], quantity_precision=precision['quantity'], quote_precision=precision['quote'])
        if os.environ.get('ATM_RESEARCH_DEFAULT_TIERS')!='confirm':
            inputs[symbol]['maintenance_tiers'] = tuple((r[1],r[2],r[4],r[5])
                for r in margin._LEVERAGEMARGINTABLE[symbol])
        if name == 'example_momentum':
            values = dict(threshold=.0005, quantity=1.)
        else:
            values = dict(zip(spec.parameter_names,
                (float(field['defaultValue']) for field in TEFFUNCTIONS_DESCRIPTORS[name]), strict=True))
            if name == 'PATHFINDER':
                settings[symbol] = base['data']['market']['analysisSettings']
            else:
                config = TEFRealMarketParityTests._configuration(spec,bars,start,precision,'PERPETUAL','MARKET',False)
                settings[symbol] = next(iter(config['currencyAnalysisConfigurations'].values()))
        for key,value in values.items():
            owners.setdefault(key,{})[symbol] = value
    for key, values in owners.items():
        shared = len(set(values.values())) == 1
        for symbol, value in values.items():
            scope = 'shared' if shared else symbol
            lower, upper = {'threshold':(.0001,.01), 'MST_Deadzone':(.05,.2)}.get(key,(None,None))
            definitions[key,scope] = (dict(name=key,minimum=value-1e-7,maximum=value+1e-7,fixed=value,
                decimals=8,scope=scope) if lower is None else
                dict(name=key,minimum=lower,maximum=upper,decimals=8,scope=scope))
    first = next(symbol for symbol,name in assignments.items() if name == 'PATHFINDER')
    specs = list(definitions.values()) + [dict(name='5.MST_0.nSamples',minimum=3,maximum=6,
        decimals=0,scope=first,kind='analysis')]
    data = dict(strategy=assignments,symbols=inputs,parameterSpecs=specs,initialBalance=100000.,
        data=dict(market=dict(simulationRange=[start,start+bars*60],
        timeoutSeconds=120,analysisSettingsBySymbol=settings)))
    if os.environ.get('ATM_OPT_SCALE_ENGINE')=='16':
        raise ValueError('ATM_OPT_SCALE_ENGINE=16 is unsupported; use ATM_OPT_SCALE_BITS=16 for analysis and strategy parameters with the FP32 engine')
    paired = os.environ.get('ATM_OPT_SCALE_ENGINE')=='paired'
    if paired:
        test.assertEqual(set(bits_list),{32,16})
    _emit('REGISTERED_INPUT',symbols=assignments,bars=bars,count=count,groups=4,start=start,
          engine_bits=data.get('enginePrecision',32),
          indicators={name:sorted({f.analysis for f in registry.resolve(name).features if f.source=='indicator'})
                      for name in names})
    if os.environ.get('ATM_RESEARCH_EVOLVE') == 'confirm':
        test.assertEqual(len(bits_list),1)
        return _evolve_registered(test,project,ipc,data,assignments,count,bits_list[0],
            [SymbolConfig(**row) for row in inputs.values()])

    def evaluate(bits):
        job = dict(kind='optimization',input=dict(data,enginePrecision=32,analysisPrecision=bits,strategyParameterPrecision=bits),project=str(project),ipcA=ipc,
                   paths={'market':data['data']['market']},configs=[SymbolConfig(**row) for row in inputs.values()])
        gpu_jobs._require_job_precision(job,'optimization')
        fields = {s:spec.parameter_names for s,spec in job['_strategySpecs'].items()}
        space = ParameterSpace([ParameterSpec(**row) for row in specs],symbols,strategy_parameters=fields)
        columns = []
        for i, spec in enumerate(space.specs):
            if spec.fixed is not None:
                column = torch.full((count,),spec.fixed,dtype=torch.float64,device='cuda')
            elif spec.kind == 'analysis':
                column = torch.arange(count,device='cuda',dtype=torch.float64) % 4 + 3
            else:
                column = torch.linspace(spec.minimum,spec.maximum,count,device='cuda',dtype=torch.float64)
                column = (column.roll(i*113).mul(1e8).round()/1e8)
            columns.append(column)
        candidates = torch.stack(columns,dim=1)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        prices, analysis, builder, strategy = gpu_jobs._load_arrays(job)
        try:
            stream = job.get('_marketStream')
            test.assertEqual(stream is not None,bars>43200)
            available = gpu_jobs._available_gpu_bytes(job,'evaluation')
            def guard(plan):
                free = gpu_jobs._available_gpu_bytes(job,'evaluation')
                if plan.estimated_gpu_additional_bytes > free:
                    raise MemoryError('Planned evaluation exceeds available GPU memory')
            def create():
                return SimulationObjective(space,prices,job['configs'],strategy_parameters=fields,
                    analysis=analysis,analysis_builder=builder,strategy=strategy,initial_balance=data['initialBalance'],
                    record_metrics=True,plan_callback=guard,
                    timestamps=job.get('_timestamps'),market_stream=stream,
                    engine_precision=32,analysis_precision=bits,strategy_parameter_precision=bits,
                    inference_precision=data.get('inferencePrecision'))
            objective = create()
            test.assertEqual(objective.precisionGroups.engine_carrier,32)
            if stream is None:
                test.assertEqual(prices.dtype,torch.float32)
            torch.cuda.synchronize()
            prepared = time.perf_counter()
            scores = objective(candidates)
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-prepared
            test.assertTrue(bool(torch.isfinite(scores).all()))
            winner = int(scores.argmax())
            metrics = objective.best_metrics
            peak = torch.cuda.max_memory_allocated()
            replay = create()
            test.assertEqual(float(scores[winner]),float(replay(candidates[winner:winner+1])[0]))
            test.assertEqual(metrics,replay.best_metrics)
            host_scores = scores.detach().cpu().contiguous()
            _emit('REGISTERED_RESULT',bits=bits,engine_bits=data.get('enginePrecision',32),
                  account_bits=objective.precisionGroups.engine_carrier,
                  free_before_evaluation=available,
                  price_dtype=str(prices.dtype) if stream is None else 'stream',
                  bars=bars,width=width,count=count,streamed=stream is not None,
                  concurrent_groups=objective.last_plan.concurrent_groups,
                  planned_additional_bytes=objective.last_plan.estimated_gpu_additional_bytes,
                  score_sha256=hashlib.sha256(host_scores.numpy().tobytes()).hexdigest(),
                  prepare_s=prepared-t,seconds=elapsed,symbol_kips=bars*width*count/elapsed/1000,
                  cuda_peak_bytes=peak,peak_rss=_peak_rss(),
                  winner=winner,metrics=metrics,top10=scores.argsort(descending=True,stable=True)[:10].tolist(),
                  single_replay_exact=True)
            return host_scores
        finally:
            if hasattr(builder,'close'):
                builder.close()
    results = {}
    with ThreadPoolExecutor(max_workers=1) as worker:
        for bits in bits_list:
            if paired:
                data.update(enginePrecision=32,analysisPrecision=bits,strategyParameterPrecision=bits,inferencePrecision=bits)
            pending = worker.submit(evaluate,bits)
            while not pending.done():
                ipc.processFARRs()
                time.sleep(.001)
            results[bits] = pending.result()
    if set(results)=={16,32}:
        fp32, fp16 = results[32],results[16]
        best = int(fp32.argmax())
        delta = (fp32-fp16).abs()
        nonzero = fp32 != 0
        relative = delta[nonzero] / fp32[nonzero].abs() * 100
        _emit('REGISTERED_PRECISION',same_winner=best==int(fp16.argmax()),
            mean_error_percent=float(relative.mean()) if relative.numel() else None,
            max_error_percent=float(relative.max()) if relative.numel() else None,
            changed_zero_reference=int(((~nonzero)&(delta!=0)).sum()),
            different_scores=int((delta!=0).sum()),max_score_delta=float(delta.max()),
            winner_regret_percent=100*float(fp32[best]-fp32[fp16.argmax()])/max(abs(float(fp32[best])),1e-30))


def _profile_first_group(builder, selected, should_stop, bits):
    """Observe actual preparations. Stream spans include host dispatch gaps and can overlap."""
    from unittest.mock import patch
    from contextlib import ExitStack
    from research.core.optimization.market_analysis import PreparedStreamingAnalysis
    from research.core.simulation.gpu.ivp import StreamingIVP
    import sys
    import torch
    samples = []
    ivp = []
    kernels = []
    waits = {}
    detailed = os.environ.get('ATM_OPT_SCALE_IVP_TIMING') == 'confirm'
    from research.core.simulation.gpu.runtime import _Kernel
    def transfers(frame,event,call):
        if (frame.f_code not in (StreamingIVP.advance.__code__, StreamingIVP._advance_profiles.__code__) or
                event not in ('c_call','c_return') or getattr(call,'__name__','') != 'cpu'):
            return
        name = frame.f_code.co_name
        timing = waits.setdefault(name, dict(calls=0,seconds=0.))
        if event == 'c_call':
            timing['start'] = time.perf_counter()
        elif 'start' in timing:
            timing['seconds'] += time.perf_counter() - timing.pop('start')
            timing['calls'] += 1
    def ivp_return(frame, event, result):
        if event == 'return':
            ivp.append(dict(fallback=result is None, **{k:frame.f_locals.get(k)
                for k in ('capacity','staged','tile_bars')}))
        return ivp_return
    def trace(frame, event, arg):
        if detailed and event == 'call' and frame.f_code is _Kernel.__call__.__code__:
            name = frame.f_locals['self'].name
            if 'ivp' in name:
                frame.f_trace_lines = False
                start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record()
                tick = time.perf_counter()
                def finish(frame, event, result):
                    if event == 'return':
                        end.record()
                        kernels.append((name,time.perf_counter()-tick,start,end))
                    return finish
                return finish
        if event == 'call' and frame.f_code is StreamingIVP._advance_profiles.__code__:
            frame.f_trace_lines = False
            return ivp_return
    def timed(method, label):
        def observe(obj, *args, **kwargs):
            name = label or obj.features[obj.symbols[0]][0].analysis
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            tick = time.perf_counter()
            result = method(obj, *args, **kwargs)
            elapsed = time.perf_counter()-tick
            end.record()
            samples.append((name,elapsed,start,end))
            return result
        return observe
    with ExitStack() as stack:
        if detailed and sys.getprofile() is None:
            stack.callback(sys.setprofile, None)
            sys.setprofile(transfers)
        if sys.gettrace() is None:
            stack.callback(sys.settrace, None)
            sys.settrace(trace)
        for cls, method, label in ((PreparedStreamingAnalysis,'prepare',None),
                                   (type(builder),'_nna_scores','NNA'),
                                   (type(builder),'_combined_uncached','combined')):
            stack.enter_context(patch.object(cls,method,timed(getattr(cls,method),label)))
        values = builder.build_features(selected, should_stop=should_stop)
    torch.cuda.synchronize()
    totals = {}
    for name,elapsed,start,end in samples:
        row = totals.setdefault(name,dict(calls=0,host_s=0.,stream_s=0.))
        row['calls'] += 1
        row['host_s'] += elapsed
        row['stream_s'] += start.elapsed_time(end)/1000
    _emit('OPT_SCALE_FIRST_GROUP',bits=bits,cache_misses=builder.misses,modules=totals,ivp=ivp)
    if detailed:
        stages = {}
        for name,elapsed,start,end in kernels:
            row = stages.setdefault(name,dict(calls=0,host_s=0.,stream_s=0.))
            row['calls'] += 1
            row['host_s'] += elapsed
            row['stream_s'] += start.elapsed_time(end)/1000
        _emit('OPT_SCALE_IVP_TIMING', bits=bits, stages=stages,host_waits=waits)
    return values


def measure_optimizer_scale(test, project, ipc, coverage):
    import numpy as np
    import psutil
    import torch
    from research.core.cli.gpu_market import AnalysisParameterBinding, fetch_rows
    from research.core.optimization.market_analysis import MarketAnalysisBuilder
    from research.core.optimization.parameter_optimizer import (
        ParameterSpace, ParameterSpec, SimulationObjective, ScoreConfig, score_results,
        OptimizerConfig, ParameterOptimizer)
    from research.core.simulation.gpu.analysis import _PACKAGES
    from research.core.simulation.gpu.engine import GPUSimulator, SymbolConfig
    from research.core.simulation.gpu.pipeline import prepare_market
    from research.core.simulation.gpu.strategy_registry import (
        FeatureSpec, StrategyRegistry, CombinedSpec)
    from research.core.simulation.gpu.strategies import target_strategy
    from test_gpu_indicator_profile import ProfileModel, settings

    test.assertTrue(torch.cuda.is_available(), 'CUDA required; no CPU fallback')
    def setting(name, default):
        return int(os.environ.get('ATM_OPT_SCALE_' + name, str(default)))
    width, days = setting('WIDTH', 1), setting('DAYS', 1)
    groups, count, repeats = setting('GROUPS', 2), setting('CANDIDATES', 16), setting('REPEATS', 1)
    bits_list = tuple(int(value) for value in os.environ.get('ATM_OPT_SCALE_BITS', '32,16').split(','))
    limit = torch.cuda.mem_get_info()[0]
    combined_mode = os.environ.get('ATM_OPT_SCALE_COMBINED', 'ON').upper()
    change_mode = os.environ.get('ATM_OPT_SCALE_CHANGES', 'all').lower()
    test.assertIn(combined_mode, ('ON', 'OFF'))
    test.assertIn(change_mode, ('all', 'single'))
    include_combined = combined_mode == 'ON'
    test.assertIn(width, (1, 3, 10, 50))
    test.assertIn(days, (1, 7, 30))
    test.assertTrue(1 <= groups <= min(256, count) and 0 <= repeats <= 40 and count <= 1000000)
    test.assertTrue(bits_list and len(set(bits_list)) == len(bits_list) and set(bits_list) <= {16, 32})
    test.assertGreater(limit,0)
    bars, start = days * 1440, 1719792000
    eligible = coverage(start, bars)
    symbols = tuple(eligible)[:width]
    test.assertEqual(len(symbols), width, 'Insufficient read-only descriptor coverage')
    raw, digest = {}, hashlib.sha256()
    begin = time.perf_counter()
    def fetch(target, symbol, span):
        # fetch_rows waits on its callback; MAIN must keep dispatching FARRs.
        with ThreadPoolExecutor(max_workers=1) as worker:
            pending = worker.submit(fetch_rows, ipc, symbol, target, span, 90)
            while not pending.done():
                ipc.processFARRs()
                time.sleep(.001)
            return pending.result()
    for symbol in symbols:
        raw[symbol] = {}
        for target in ('kline', 'depth', 'metric', 'aggTrade'):
            rows = {}
            for offset in range(0, bars, 1440):
                first = start + offset * 60
                rows.update(fetch(target, symbol,
                    (first, min(start + (bars-1)*60, first + 1439*60))))
            test.assertEqual(tuple(rows), tuple(range(start, start+bars*60, 60)), (symbol, target))
            raw[symbol][target] = rows
            digest.update(symbol.encode())
            digest.update(target.encode())
            digest.update(repr(tuple(rows.values())).encode())
    load_seconds = time.perf_counter()-begin
    _emit('OPT_SCALE_INPUT', symbols=symbols, days=days, bars=bars, groups=groups,
          candidates=count, bits=bits_list, load_seconds=load_seconds,
          input_digest=digest.hexdigest(), read_only=True, model='synthetic seeded ProfileModel',
          combined=include_combined, change_mode=change_mode)

    class CombinedProfile(ProfileModel):
        optimization_cache_safe = True
        def getAnalysisScope(self): return 'combined'
        def getMinInterval(self): return 60
        def getInputs(self):
            return [dict(source='combined', target='COMMODITY', field='VALUE', normalization='minmax')]

    cases = copy.deepcopy(settings())
    cases['NNA'].update(alpha=.5, beta=2)
    # Same real-market profile settings as _measureIVP in test_research_launch.
    # NB9 is the fifth upper boundary, often legitimately absent. Request the
    # nearest lower/upper boundaries and require actual finite IVP observations.
    cases['IVP'] = dict(nSamples=30, gammaFactor=.05, deltaFactor=1.,
                        prominence=.1, distance=5, height=.5)
    test.assertEqual(set(cases), set(_PACKAGES) | {'NNA'})
    features, module_columns = [], {}
    for code, params in cases.items():
        fields = ('NNA',) if code == 'NNA' else ('NB4', 'NB5') if code == 'IVP' else (_PACKAGES[code][1][-1],)
        module_columns[code] = list(range(len(features), len(features)+len(fields)))
        features.extend(FeatureSpec(code+'_'+field, 0, 'indicator', field, code,
            tuple(params.items()), closed=code != 'NNA') for field in fields)
    if include_combined:
        for name, field, code in (('combined', 'VALUE', 'COMMODITY'), ('combined_nna', 'NNA', 'NNA_0')):
            module_columns[name] = [len(features)]
            features.append(FeatureSpec(name, 0, 'combined', field, code))
    registry = StrategyRegistry()
    def combined(timestamp, dataRaw, scale=1., **kwargs):
        return {'VALUE': next(reversed(dataRaw['kline'].values()))[5] * scale}
    combined.optimization_cache_safe = True
    registry.register_combined(CombinedSpec('scale_commodity', ('VALUE',), combined))
    combined_settings = {
        'COMMODITY': dict(analysisType='scale_commodity', minInterval=60, params={'scale': 1.},
            dependencies=[dict(source='raw', target='kline', referenceLength=1)]),
        'NNA_0': dict(analysisType='NNA', nnCode='combined_profile', minInterval=60,
            alpha=.5, beta=2, dependencies=[dict(source='combined', target='COMMODITY', referenceLength=16)])}
    if not include_combined:
        combined_settings = {}
    binding = AnalysisParameterBinding(features, {0: {code+'_0': value for code,value in cases.items()}}, combined_settings)
    changes = {code: ('nSamples', cases[code]['nSamples']+max(1, groups-1))
               for code in cases if 'nSamples' in cases[code]}
    changes.update(STS=('OSCScale', 1.25), PSAR=('acceleration', .01), SWING=('swingRange', .04),
                   MMACD=('signal_nSamples', 6), NNA=('alpha', .75))
    if change_mode == 'single':
        levels = max(1, (groups-2)//(len(changes)+int(include_combined))+1)
        changes['MMACD'] = ('signal_nSamples', cases['MMACD']['signal_nSamples']+max(2, levels))
    specs = []
    for code, (parameter, stop) in changes.items():
        value = cases[code][parameter]
        specs.append(ParameterSpec('0.'+code+'_0.'+parameter, min(value,stop), max(value,stop),
            decimals=0 if type(value) is int else 4, kind='analysis'))
    if include_combined:
        specs.append(ParameterSpec('combined.COMMODITY.params.scale', 1., 1.5, decimals=4, kind='analysis'))
    specs.append(ParameterSpec('scale', .1, .9, decimals=4, kind='strategy'))
    binding.validate_specs(specs)
    space = ParameterSpace(specs, symbols)
    # Deterministic unique analysis groups, each with multiple strategy candidates.
    rows = np.repeat(np.asarray(space.minimum, dtype=np.float64)[None], count, axis=0)
    analysis_indices = [i for i,spec in enumerate(space.specs) if spec.kind=='analysis']
    single_levels = max(1, (groups-2)//len(analysis_indices)+1)
    for index, spec in enumerate(space.specs):
        for row in range(count):
            group = row % groups
            if spec.kind == 'strategy':
                fraction = row/max(1,count-1)
            elif change_mode == 'all':
                fraction = group/max(1,groups-1)
            else:
                coordinate = (group-1) % len(analysis_indices)
                level = (group-1)//len(analysis_indices)+1
                fraction = level/single_levels if group and index == analysis_indices[coordinate] else 0.
            rows[row,index] = round(spec.minimum+(spec.maximum-spec.minimum)*fraction, spec.decimals)
    expected_groups = len(set(map(tuple, rows[:, [i for i,s in enumerate(space.specs) if s.kind=='analysis']])))
    test.assertEqual(expected_groups, groups)
    if change_mode == 'single':
        for group in range(1,groups):
            test.assertEqual(int(np.count_nonzero(rows[group,analysis_indices] != rows[0,analysis_indices])), 1)
    _emit('OPT_SCALE_SETTINGS', change_mode=change_mode, combined=include_combined,
          ivp_parameters=cases['IVP'], selected_fields={name:[features[i].field for i in positions]
              for name,positions in module_columns.items()},
          group_sizes=[count//groups + int(index < count%groups) for index in range(groups)])
    configs = [SymbolConfig(isolated=True, leverage=1, allocation_ratio=1/width,
        price_precision=eligible[s]['price'], quantity_precision=eligible[s]['quantity'],
        quote_precision=eligible[s]['quote']) for s in symbols]
    scores_by_bits = {}
    for bits in bits_list:
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        rss_start = psutil.Process().memory_info().rss
        phase = dict(analysis=0., adapter=0., simulation=0.)
        models = {'profile': ProfileModel()}
        if include_combined:
            models['combined_profile'] = CombinedProfile()
        tick = time.perf_counter()
        context = prepare_market(raw, {s: eligible[s] for s in symbols}, features,
            precision=bits,engine_precision=32, models=models, analysis_parameters={s: binding.resolve({}) for s in symbols}, max_bytes=limit)
        builder = MarketAnalysisBuilder(context, raw, registry=registry)
        torch.cuda.synchronize()
        prepare_seconds = time.perf_counter()-tick
        candidates = torch.tensor(rows, device='cuda', dtype=torch.float64)
        timestamps = torch.tensor(context.timestamps, dtype=torch.int64, device='cuda')
        checked = False
        def analysis(parameters, *, should_stop=None):
            nonlocal checked
            torch.cuda.synchronize()
            tick = time.perf_counter()
            context.analysis_parameters = {s: binding.resolve(parameters[s]) for s in symbols}
            builder.combined = {s: binding.resolve_combined(parameters[s]) for s in symbols}
            selected_features = {s: binding.bind(parameters[s]) for s in symbols}
            if not checked and os.environ.get('ATM_OPT_SCALE_PROFILE') == 'confirm':
                values = _profile_first_group(builder, selected_features, should_stop, bits)
            else:
                values = builder.build_features(selected_features, should_stop=should_stop)
            torch.cuda.synchronize()
            phase['analysis'] += time.perf_counter()-tick
            if not checked:
                test.assertEqual(tuple(values.shape), (width, bars, len(features)))
                finite = torch.isfinite(values).sum(dim=(0,1)).cpu().tolist()
                finite_modules = {name:sum(finite[i] for i in positions) for name,positions in module_columns.items()}
                test.assertTrue(all(value > 0 for value in finite_modules.values()), finite_modules)
                _emit('OPT_SCALE_FEATURES', bits=bits, finite_by_module=finite_modules,
                      finite_by_field=dict(zip((f.name for f in features), finite)))
                checked = True
            tick = time.perf_counter()
            # Commodity policy: every requested field participates in a
            # bounded one-minute change signal; missing warmup means no contribution.
            output = _commodity_policy(values)
            torch.cuda.synchronize()
            phase['adapter'] += time.perf_counter()-tick
            return output
        class TimedSimulator:
            def evaluate(self, *args, **kwargs):
                torch.cuda.synchronize()
                tick = time.perf_counter()
                result = GPUSimulator().evaluate(*args, **kwargs)
                torch.cuda.synchronize()
                phase['simulation'] += time.perf_counter()-tick
                return result
        def guard(plan):
            free, _ = torch.cuda.mem_get_info()
            test.assertLessEqual(plan.estimated_gpu_additional_bytes, min(limit, free))
        objective = SimulationObjective(space, context.prices, configs, strategy_parameters=('scale',),
            analysis_builder=analysis, strategy=target_strategy(), scoring=ScoreConfig(),
            initial_balance=100000., memory_limit_bytes=limit, plan_callback=guard,
            record_metrics=True, timestamps=timestamps, engine_precision=32,analysis_precision=bits,
            strategy_parameter_precision=bits,simulator=TimedSimulator())
        local_objective = None
        analysis.workspace_bytes = builder.workspace_limit
        try:
            reference = None
            for repeat in range(repeats+1):
                phase.update(dict.fromkeys(phase, 0.))
                torch.cuda.synchronize()
                tick = time.perf_counter()
                scores = objective(candidates)
                torch.cuda.synchronize()
                elapsed = time.perf_counter()-tick
                test.assertEqual(objective.last_plan.analysis_groups, groups)
                test.assertTrue(torch.isfinite(scores).all().item())
                current = scores.cpu().numpy().copy()
                if reference is None: reference = current
                else: np.testing.assert_array_equal(reference, current)
                _emit('OPT_SCALE_TIMING', bits=bits, repeat=repeat, seconds=elapsed,
                    change_mode=change_mode, combined=include_combined,
                    symbol_kips=count*width*(bars-1)/elapsed/1000,
                    analysis_seconds=phase['analysis'], adapter_seconds=phase['adapter'],
                    simulation_seconds=phase['simulation'],
                    other_seconds=max(0.,elapsed-sum(phase.values())), prepare_seconds=prepare_seconds,
                    cuda_peak_bytes=torch.cuda.max_memory_allocated()-base,
                    cuda_active_bytes=torch.cuda.memory_allocated(),cuda_reserved_bytes=torch.cuda.memory_reserved(),
                    cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    private_bytes=getattr(psutil.Process().memory_info(),'private',None),
                    rss_bytes=psutil.Process().memory_info().rss, rss_start_bytes=rss_start,
                    cache_hits=builder.hits, cache_misses=builder.misses,
                    inference_cache_hits=builder.inference_hits, inference_cache_misses=builder.inference_misses,
                    cache_bytes=builder.nbytes, best_score=float(current.max()),
                    best_index=int(current.argmax()), score_digest=hashlib.sha256(current.tobytes()).hexdigest())
            scores_by_bits[bits] = reference
            winner = int(reference.argmax())
            # Fresh simulator instance, same real inputs; verifies grouped packing
            # and score restoration. This is explicitly NOT an independent CPU engine.
            selected = {s: {spec.name: float(rows[winner,i]) for i,spec in enumerate(space.specs)
                           if spec.kind=='analysis'} for s in symbols}
            single_features = analysis(selected)
            single = GPUSimulator().evaluate(context.prices, single_features,
                space.strategy_tensor(candidates[winner:winner+1], ('scale',)), configs,
                strategy=target_strategy(), initial_balance=100000., operation='optimization',engine_precision=32,analysis_precision=bits,strategy_parameter_precision=bits,
                timestamps=timestamps)
            actual = float(score_results(single, 100000., objective.scoring)[0])
            test.assertEqual(actual, float(reference[winner]))
            test.assertGreater(float(single.field('trade_count')[0]), 0)
            _emit('OPT_SCALE_WINNER', bits=bits, index=winner, score=actual,
                  balance=float(single.field('wallet_balance')[0]), trades=float(single.field('trade_count')[0]),
                  independent_cpu_simulator=False)
            if os.environ.get('ATM_OPT_SCALE_LEDGER') == 'confirm':
                tick = time.perf_counter()
                recorded = GPUSimulator().evaluate(context.prices, single_features,
                    space.strategy_tensor(candidates[winner:winner+1], ('scale',)), configs,
                    strategy=target_strategy(), initial_balance=100000., operation='simulation',
                    engine_precision=32,analysis_precision=bits,strategy_parameter_precision=bits,timestamps=timestamps, record_events=True)
                torch.cuda.synchronize()
                _emit('OPT_SCALE_LEDGER', bits=bits, seconds=time.perf_counter()-tick,
                      balance=float(recorded.field('wallet_balance')[0]), trades=float(recorded.field('trade_count')[0]))
                torch.testing.assert_close(recorded.stats, single.stats, rtol=0, atol=0, equal_nan=True)
                del recorded
            # One genuine optimizer step in the selected group's local strategy
            # space; the exhaustive workload above covers all requested groups.
            local_specs = [ParameterSpec(spec.name, spec.minimum, spec.maximum, decimals=spec.decimals,
                kind=spec.kind, fixed=float(rows[winner,i]) if spec.kind=='analysis' else None)
                for i,spec in enumerate(space.specs)]
            local_space = ParameterSpace(local_specs, symbols)
            local_objective = SimulationObjective(local_space, context.prices, configs,
                strategy_parameters=('scale',), analysis_builder=analysis, strategy=target_strategy(),
                initial_balance=100000., record_metrics=True, timestamps=timestamps,engine_precision=32,
                analysis_precision=bits,strategy_parameter_precision=bits,
                memory_limit_bytes=limit, plan_callback=guard)
            tick = time.perf_counter()
            optimized = ParameterOptimizer(local_space, local_objective,
                OptimizerConfig(seeker_points=2, batch_size=16, max_steps=1, seed=1729),
                device='cuda', precision=bits).run()
            torch.cuda.synchronize()
            test.assertEqual(optimized.best_score, optimized.records[-1]['score'])
            _emit('OPT_SCALE_OPTIMIZER', bits=bits, seconds=time.perf_counter()-tick,
                  evaluations=optimized.evaluations, best_score=optimized.best_score,
                  scope='strategy refinement in best measured analysis group')
            test.assertLessEqual(torch.cuda.max_memory_allocated()-base, limit)
        finally:
            builder.clear()
            context.clear()
            del objective, local_objective, builder, context, models, candidates
    if 16 in scores_by_bits and 32 in scores_by_bits:
        left, right = scores_by_bits[32], scores_by_bits[16]
        order32, order16 = np.argsort(-left, kind='stable'), np.argsort(-right, kind='stable')
        ranks32, ranks16 = np.empty(count, dtype=int), np.empty(count, dtype=int)
        ranks32[order32], ranks16[order16] = np.arange(count), np.arange(count)
        top = min(10,count)
        _emit('OPT_SCALE_PRECISION', candidates=count, max_abs_score_delta=float(np.max(np.abs(left-right))),
              mean_abs_score_delta=float(np.mean(np.abs(left-right))),
              changed_scores=int(np.count_nonzero(left != right)), winner32=int(order32[0]), winner16=int(order16[0]),
              same_winner=bool(order32[0] == order16[0]),
              max_rank_delta=int(np.max(np.abs(ranks32-ranks16))),
              top_k=top, top_k_overlap=len(set(order32[:top]) & set(order16[:top])),
              ranking_equal=bool(np.array_equal(order32,order16)))
