"""Offline reference measurements against a local, unmodified TEFFPSeeker checkout.

Use the Seeker interpreter with -B tests/run_tests.py test_teffpseeker_baseline.
ATM_SEEKER_ROOT is the absolute checkout path. Select one mode and one precision
per process with ATM_SEEKER_MODE (TEST/SEEK) and ATM_SEEKER_BITS (TEST 32/64, SEEK 32).
For SEEK with ATM_COMPARE_GPU_BATCH=confirm, set ATM_VERIFY_BULK=confirm to
compare the pre-optimization Theta revision as well. Six measured samples
place each of the three engines first, second and last twice.
ATM_COMPARE_PARITY=confirm benchmarks the correction against d8d4415 instead.
In this mode check repeatability per engine and report changes between engines.
"""
import ast
import hashlib
import ctypes
import inspect
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import unittest


def _emit(**data):
    print('SEEKER_BASELINE ' + json.dumps(data, allow_nan = False), flush = True)


def _summarize(values):
    return dict(count = len(values), mean = statistics.mean(values), median = statistics.median(values),
                minimum = min(values), maximum = max(values))


def _elapsed(start):
    return (time.perf_counter_ns() - start) / 1e6


def _kernel_resources():
    from research.core.simulation.gpu import runtime
    driver = runtime._runtime
    kernel = next(k for k in reversed(driver.kernels.values()) if k.name == 'simulate_candidates')
    with driver.context(kernel.device):
        def attribute(key):
            result = ctypes.c_int()
            driver.checkDriver(driver.driver.cuFuncGetAttribute(ctypes.byref(result),key,kernel.function),
                               'cuFuncGetAttribute')
            return result.value
        _emit(stage='cuda_resources', registers_per_thread=attribute(4), local_bytes_per_thread=attribute(3),
              static_shared_bytes=attribute(1), max_threads=attribute(0))


class SeekerBaseline(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('ATM_SEEKER_ROOT'), 'Requires a local TEFFPSeeker installation')
    def test_original_engine(self):
        root = Path(os.environ['ATM_SEEKER_ROOT'])
        self.assertTrue(root.is_absolute() and (root / 'exitFunction_base.py').is_file())
        mode = os.environ.get('ATM_SEEKER_MODE', 'TEST')
        bits = int(os.environ.get('ATM_SEEKER_BITS', '32'))
        self.assertIn(mode, ('TEST', 'SEEK'))
        self.assertIn(bits, (32, 64))
        seek = mode == 'SEEK'
        if seek:
            self.assertEqual(bits, 32, 'FP64 is reserved for individual correctness runs')
        count = int(os.environ.get('ATM_SEEKER_SAMPLES', '5' if seek else '10'))
        self.assertGreater(count, 0)
        started = time.perf_counter_ns()
        if os.environ.get('ATM_THETA_ONLY') == 'confirm':
            self.assertTrue(seek and bits == 32)
            self._standalone(root, count)
            return
        sys.path.insert(0, str(root))
        import config
        self.assertEqual(Path(config.__file__).resolve(), (root / 'config.py').resolve())
        # The original modules read this supported setting once at import time.
        config.DATATYPE_PRECISION = bits
        import numpy
        import torch
        import triton
        self.assertTrue(torch.cuda.is_available())
        torch.manual_seed(1729)
        torch.cuda.synchronize()
        _emit(stage = 'runtime', mode = mode, bits = bits, platform = sys.platform,
              torch = str(torch.__version__), cuda = torch.version.cuda, triton = triton.__version__,
              gpu = torch.cuda.get_device_name(), python = sys.version.split()[0])
        import exitFunction_base as base
        self.assertEqual(Path(base.__file__).resolve(), (root / 'exitFunction_base.py').resolve())
        self.assertEqual(base.PTDTYPE, torch.float64 if bits == 64 else torch.float32)
        target = config.SEEKERTARGETS[0] if seek else config.PARAMETERTEST
        model = target['exitFunctionType']
        prefix = root / 'analysisData' / target['analysisData'].replace('\\', '/')
        prices = prefix.with_name(prefix.name + '_data.npy')
        descriptor = prefix.with_name(prefix.name + '_descriptor.json')
        table = root / 'binance_futures_leverage_margin_table.json'
        with table.open(encoding = 'utf-8') as f:
            margins = json.load(f)['table']
        setup = _elapsed(started)
        start = time.perf_counter_ns()
        meta = json.loads(descriptor.read_text(encoding = 'utf-8'))
        array = numpy.load(prices, allow_pickle = False)
        load = _elapsed(start)
        _emit(stage = 'loaded', dataset = prefix.name, shape = array.shape, load_ms = load,
              strategy = model, registered = model in base.TEFFUNCTIONS_MODEL)
        self.assertIn(model, base.TEFFUNCTIONS_MODEL, 'Strategy import failed. See the first Triton exception above.')
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter_ns()
        settings = {name: target[name] for name in ('balance_initial', 'balance_allocation_max',
                    'leverage', 'isolated', 'orderType', 'orderOffset', 'tradingFee_limit',
                    'tradingFee_market', 'pslReentry')}
        engine = base.exitFunction(modelName = model, isSeeker = seek, **settings,
                    precision_price = meta['pricePrecision'], precision_quantity = meta['quantityPrecision'],
                    precision_quote = meta['quotePrecision'], lmTable = margins[meta['positionSymbol']])
        prepared = engine.preprocessData(linearizedAnalysis = array, indexIdentifier = meta['indexIdentifier'])
        torch.cuda.synchronize()
        preprocess = _elapsed(start)
        self.assertIsNotNone(prepared)
        n = engine._exitFunction__data_prices.size(0)
        self.assertGreater(n, 0)
        self.assertEqual(engine._exitFunction__data_analysis.size(0), n)
        opened = array[-n:, meta['indexIdentifier']['OPENTIME']]
        _emit(stage = 'prepared', mode = mode, bits = bits, strategy = model, symbol = meta['positionSymbol'],
              platform = sys.platform, numpy = numpy.__version__, pandas = base.pandas.__version__,
              gpu = torch.cuda.get_device_name(), torch = str(torch.__version__), cuda = torch.version.cuda,
              triton = triton.__version__, python = sys.version.split()[0], dataset = prefix.name,
              shape = array.shape, effective_rows = n, first_ts = int(opened[0]), last_ts = int(opened[-1]),
              setup_ms = setup, load_ms = load, preprocess_ms = preprocess, validity = list(map(float, prepared)),
              seed = 1729, free_gpu_bytes = torch.cuda.mem_get_info()[0])
        batch = 1
        if seek:
            start = time.perf_counter_ns()
            options = {name: target[name] for name in inspect.signature(engine.initializeSeeker).parameters}
            actual = engine.initializeSeeker(**options)
            batch = actual['nSeekerPoints'] * (len(actual['tradeParamConfig']) + len(actual['modelParamConfig'])) * 2
            torch.cuda.synchronize()
            init = _elapsed(start)
            _emit(stage = 'initialized', init_ms = init, candidates = batch, batch_size = engine.parameterBatchSize,
                  scoring = actual['scoring'], points = actual['nSeekerPoints'])
            start = time.perf_counter_ns()
            ok, detail = engine.warmupAutotune()
            torch.cuda.synchronize()
            self.assertTrue(ok, detail)
            self.assertEqual(engine._exitFunction__data_prices.size(0), n)
            _emit(stage = 'autotuned', elapsed_ms = _elapsed(start))
            if os.environ.get('ATM_COMPARE_GPU_BATCH') == 'confirm':
                self.assertEqual(bits, 32, 'The paired search benchmark is FP32 only')
                self.assertEqual(model, 'PATHFINDER')
                self._compareBatch(engine, target, meta, margins[meta['positionSymbol']], count)
                return
        else:
            params = [target['tradeParams'] + target['modelParams']]
        samples = []
        reference = None
        begin = torch.cuda.Event(enable_timing = True)
        end = torch.cuda.Event(enable_timing = True)
        for index in range(count + 1):
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            begin.record()
            outputs = engine.runSeeker() if seek else engine.performOnParams(params = params)
            end.record()
            torch.cuda.synchronize()
            wall = _elapsed(start)
            event = begin.elapsed_time(end)
            if seek:
                done, epoch, step, best, sim_ms, _ = outputs
                details = dict(epoch = int(epoch), step = int(step), done = bool(done),
                               trades = int(best[7]), final = float(best[2]), score = float(best[6]),
                               simulation_ms = float(sim_ms) * batch)
            else:
                self.assertEqual(tuple(outputs[0].shape), (1, n))
                details = dict(trades = int(outputs[6].item()), final = float(outputs[0][0, -1].item()),
                               margin = float(outputs[1][0, -1].item()), volume = float(outputs[5].item()))
                if reference is None:
                    reference = details
                self.assertEqual(details, reference)
            self.assertTrue(math.isfinite(details['final']))
            record = dict(wall_ms = wall, event_ms = event, **details)
            _emit(stage = 'first' if index == 0 else 'sample', index = index, **record)
            if index:
                samples.append(record)
            del outputs
            if seek and done:
                break
        self.assertEqual(len(samples), count)
        wall = _summarize([s['wall_ms'] for s in samples])
        sim = _summarize([s['simulation_ms'] for s in samples]) if seek else None
        rate = batch * 1000 / wall['mean']
        _emit(stage = 'summary', wall_ms = wall, event_ms = _summarize([s['event_ms'] for s in samples]),
              simulation_ms = sim, candidates_per_s = rate, candidate_bars_per_s = n * rate,
              allocated_peak_bytes = torch.cuda.max_memory_allocated(),
              reserved_peak_bytes = torch.cuda.max_memory_reserved())
        for path in (prices, descriptor, table, root / 'config.py', root / 'exitFunction_base.py',
                     root / 'teffunctions' / 'simulatorFunctions.py', root / 'teffunctions' / ('teff_' + model + '.py')):
            with path.open('rb') as f:
                _emit(stage = 'input', file = path.name, sha256 = hashlib.file_digest(f, 'sha256').hexdigest())

    def _standalone(self, root, count):
        """Recreate only the documented first FP32 input batch. No Triton import or timing."""
        import numpy
        import torch
        def assignment(path, name):
            tree = ast.parse(path.read_text(encoding='utf-8-sig'))
            return next(node.value for node in tree.body if isinstance(node,ast.Assign)
                        and any(isinstance(t,ast.Name) and t.id==name for t in node.targets))
        target_node = assignment(root/'config.py','SEEKERTARGETS').elts[0]
        names = ('analysisData','exitFunctionType','balance_initial','balance_allocation_max','leverage',
                 'isolated','orderType','orderOffset','tradingFee_limit','tradingFee_market','pslReentry',
                 'nSeekerPoints','tradeParamConfig','deltaRatio')
        pairs = {ast.literal_eval(k):v for k,v in zip(target_node.keys,target_node.values)}
        target = {k:ast.literal_eval(pairs[k]) for k in names}
        self.assertEqual(target['exitFunctionType'],'PATHFINDER')
        model_config = pairs['modelParamConfig']
        if isinstance(model_config,ast.BinOp) and isinstance(model_config.op,ast.Mult):
            values = ast.literal_eval(model_config.left)
            self.assertEqual(ast.literal_eval(model_config.right),24)
            self.assertEqual(values,(None,))
        else:
            self.assertEqual(tuple(ast.literal_eval(model_config)),(None,)*24)
        descriptor = root/'teffunctions'/'teff_PATHFINDER.py'
        specs = ast.literal_eval(assignment(root/'exitFunction_base.py','TRADEPARAMS'))
        specs += ast.literal_eval(assignment(descriptor,'MODEL'))
        self.assertEqual(len(specs),26)
        self.assertEqual(target['nSeekerPoints'],1000)
        self.assertEqual(len(target['tradeParamConfig']),2)
        prefix = root/'analysisData'/target['analysisData'].replace('\\','/')
        meta = json.loads(Path(str(prefix)+'_descriptor.json').read_text(encoding='utf-8'))
        table = json.loads((root/'binance_futures_leverage_margin_table.json').read_text(encoding='utf-8'))
        array = numpy.load(str(prefix)+'_data.npy',mmap_mode='r',allow_pickle=False)
        self.assertEqual(array.shape[0],1046879)
        self.assertEqual(meta['positionSymbol'],'XRPUSDT')
        def tensor(values):
            return torch.as_tensor(values,device='cuda',dtype=torch.float32)
        def columns(keys):
            return tensor(numpy.ascontiguousarray(array[:,[meta['indexIdentifier'][k] for k in keys]]))[None]
        prices=columns(('KLINE_OPENPRICE','KLINE_HIGHPRICE','KLINE_LOWPRICE','KLINE_CLOSEPRICE'))
        self.assertTrue(torch.isfinite(prices).all().item())
        analysis=columns(ast.literal_eval(assignment(descriptor,'INPUTDATAKEYS')))
        torch.manual_seed(1729)
        factors=10.**tensor([[s['PRECISION'] for s in specs]])
        def rounded(x):
            return torch.round(x*factors)/factors
        lo,hi=(rounded(tensor([[s['LIMIT'][i] for s in specs]])) for i in (0,1))
        base=rounded(torch.rand((target['nSeekerPoints'],len(specs)),device='cuda',dtype=torch.float32)*(hi-lo)+lo)
        fixed=tensor(target['tradeParamConfig'])
        base[:,:2]=torch.round(fixed*factors[:,:2])/factors[:,:2]
        offsets=torch.diag_embed(torch.maximum(rounded(base*target['deltaRatio']),1./factors))
        probes=torch.stack([rounded(base[:,None,:]+offsets),rounded(base[:,None,:]-offsets)],dim=1)
        params=torch.maximum(torch.minimum(probes,hi),lo).reshape(-1,len(specs))
        params[:,:2]=base[0,:2]
        del offsets,probes,base
        _emit(stage='standalone_inputs',seed=1729,rows=prices.size(1),candidates=len(params),
              parameter_sha256=hashlib.sha256(params.cpu().numpy().tobytes()).hexdigest(),
              gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda)
        self._compareBatch(None,target,meta,table['table'][meta['positionSymbol']],count,(prices,analysis,params))

    def _compareBatch(self, engine, target, meta, tiers, count, inputs=None):
        """Same first batch on both engines. Exclude optimizer updates and scoring."""
        import torch
        from research.core.simulation.gpu.engine import GPUSimulator, SymbolConfig
        from research.core.simulation.gpu.strategies import pathfinder_strategy
        if engine is None:
            prices,analysis,params=inputs
        else:
            prices = engine._exitFunction__data_prices.unsqueeze(0)
            analysis = engine._exitFunction__data_analysis.unsqueeze(0)
            params, _, _ = engine._exitFunction__getTestParams()
            _emit(stage='original_candidates',parameter_sha256=hashlib.sha256(params.cpu().numpy().tobytes()).hexdigest())
        self.assertEqual(params.shape[1], 26)
        self.assertTrue(torch.all(params[:,:2] == params[0,:2]).item())
        config = SymbolConfig(leverage = target['leverage'], isolated = target['isolated'],
                              max_allocation = target['balance_allocation_max'] or math.inf,
                              price_precision = meta['pricePrecision'], quantity_precision = meta['quantityPrecision'],
                              quote_precision = meta['quotePrecision'], market_fee = target['tradingFee_market'],
                              limit_fee = target['tradingFee_limit'], order_type = target['orderType'],
                              order_offset = target['orderOffset'], fsl_immediate = float(params[0,0]),
                              fsl_close = float(params[0,1]), post_stop_loss_reentry = target['pslReentry'],
                              maintenance_tiers = tuple((lo,hi,r,a) for _,lo,hi,_,r,a in tiers))
        strategy = pathfinder_strategy(Path(__file__).resolve().parents[2])
        simulator = GPUSimulator()
        if os.environ.get('ATM_COMPARE_REPORTS') == 'confirm':
            from test_gpu_portfolio_speed import previous_engine
            def evaluate(runner):
                return runner.evaluate(prices, analysis, params[:, 2:], [config],
                                       initial_balance = target['balance_initial'], strategy = strategy,
                                       precision = 32)
            previous = evaluate(previous_engine(before_reports = True))
            current = evaluate(simulator)
            liquidated = previous.field('liquidation_count') > 0
            trades = previous.field('trade_count') != current.field('trade_count')
            changed = ((previous.stats != current.stats).any(dim = 1) |
                       (previous.positions != current.positions).flatten(1).any(dim = 1))
            _emit(stage = 'report_regression', liquidated = int(liquidated.sum()),
                  trade_counts_changed = int(trades.sum()), outputs_changed = int(changed.sum()),
                  changed_without_liquidation = int((changed & ~liquidated).sum()),
                  previous_trades = int(previous.field('trade_count').sum()),
                  current_trades = int(current.field('trade_count').sum()))
            self.assertFalse(bool((changed & ~liquidated).any()))
            self.assertTrue(torch.equal(liquidated, current.field('liquidation_count') > 0))
            del previous, current
        # Check all statistics and final position fields using the same 52,000 rows.
        # Only CPU copies survive this optional verification, outside the timed samples.
        original = None
        compare_parity = os.environ.get('ATM_COMPARE_PARITY')=='confirm'
        if compare_parity or os.environ.get('ATM_VERIFY_BULK')=='confirm':
            from test_gpu_portfolio_speed import previous_engine
            length = int(os.environ.get('ATM_THETA_PREFIX',prices.size(1)))
            self.assertTrue(2 <= length <= prices.shape[1])
            old = previous_engine(before_bulk=not compare_parity,before_parity=compare_parity)
            def verify_run(runner):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                initial = torch.cuda.memory_allocated()
                out = runner.evaluate(prices[:,:length],analysis[:,:length],params[:,2:],[config],
                                      initial_balance=target['balance_initial'],strategy=strategy,precision=32)
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated()-initial
                return (out.stats.cpu().numpy().tobytes(),out.positions.cpu().numpy().tobytes()),peak
            original,old_peak = verify_run(old)
            aligned,_ = verify_run(previous_engine(aligned=True))
            current,new_peak = verify_run(simulator)
            self.assertLessEqual(new_peak,old_peak)
            import numpy
            from research.core.simulation.gpu.engine import STAT_FIELDS
            # The historical aligned revision predates the isolated liquidation
            # credit and the post-liquidation reset. Keep bitwise comparison for
            # every unaffected candidate, and rerun affected rows individually.
            def unpack(output):
                return (numpy.frombuffer(output[0], dtype=numpy.float64).reshape(len(params), -1),
                        numpy.frombuffer(output[1], dtype=numpy.float32).reshape(len(params), -1))
            base_stats, base_positions = unpack(aligned)
            stats, positions = unpack(current)
            liquidations = STAT_FIELDS.index('liquidation_count')
            affected = base_stats[:, liquidations] > 0
            self.assertTrue(numpy.array_equal(affected, stats[:, liquidations] > 0))
            for baseline, observed in ((base_stats, stats), (base_positions, positions)):
                self.assertTrue(baseline[~affected].tobytes() == observed[~affected].tobytes(),
                                'Non-liquidated candidate diverged from the aligned revision')
            for index in numpy.flatnonzero(affected):
                single = simulator.evaluate(prices[:, :length], analysis[:, :length],
                                            params[index:index+1, 2:], [config],
                                            initial_balance = target['balance_initial'],
                                            strategy = strategy, precision = 32)
                self.assertEqual(single.stats.cpu().numpy().tobytes(), stats[index].tobytes(), index)
                self.assertEqual(single.positions.cpu().numpy().tobytes(), positions[index].tobytes(), index)
                del single
            _emit(stage='isolated_liquidation_rechecks', candidates=int(affected.sum()))
            trades = numpy.frombuffer(current[0], dtype=numpy.float64).reshape(len(params),-1)[:,2]
            old_trades = numpy.frombuffer(original[0],dtype=numpy.float64).reshape(len(params),-1)[:,2]
            _emit(stage='parity_change',before_trades=int(old_trades.sum()),
                  changed_trade_counts=int((trades!=old_trades).sum()))
            _emit(stage='bulk_check',rows=length,candidates=len(params),before_bytes=old_peak,
                  active_candidates=int((trades>0).sum()),trade_count=int(trades.sum()),
                  after_bytes=new_peak,stats_sha256=hashlib.sha256(current[0]).hexdigest(),
                  positions_sha256=hashlib.sha256(current[1]).hexdigest())
        # A short Theta-only smoke run avoids spending a complete search step
        # on each iteration. Paired timings below always use the full history.
        if engine is None or os.environ.get('ATM_THETA_PREFIX'):
            length = int(os.environ.get('ATM_THETA_PREFIX',prices.size(1)))
            self.assertTrue(2 <= length <= prices.shape[1])
            if os.environ.get('ATM_THETA_COMPARE_HALF') == 'confirm':
                self.assertIsNone(engine)
                durations = {16: [], 32: []}
                peaks = {16: [], 32: []}
                reference = {}
                for index in range(count + 1):
                    for bits in ((32, 16) if index % 2 == 0 else (16, 32)):
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        initial = torch.cuda.memory_allocated()
                        start = time.perf_counter_ns()
                        result = simulator.evaluate(prices[:,:length], analysis[:,:length], params[:,2:], [config],
                                                    initial_balance=target['balance_initial'], strategy=strategy,
                                                    precision=bits, operation='optimization')
                        torch.cuda.synchronize()
                        ms = _elapsed(start)
                        peak = torch.cuda.max_memory_allocated() - initial
                        stats = result.stats.cpu()
                        self.assertEqual(stats.dtype, torch.float64)
                        self.assertTrue(torch.isfinite(stats).all().item())
                        if not index:
                            reference[bits] = stats
                        else:
                            self.assertTrue(torch.equal(stats, reference[bits]))
                            durations[bits].append(ms)
                            peaks[bits].append(peak)
                        del result
                for bits in (32, 16):
                    stats = reference[bits]
                    trades = stats[:, 2]
                    _emit(stage='strategy_precision', bits=bits, rows=length, candidates=len(params),
                          wall_ms=_summarize(durations[bits]), peak_bytes=max(peaks[bits]),
                          kips=len(params)*length/statistics.mean(durations[bits]), trades=int(trades.sum()),
                          sha256=hashlib.sha256(trades.numpy().tobytes()).hexdigest(),
                          different_trade_counts=int((trades != reference[32][:, 2]).sum()),
                          mean_abs_wallet_delta=float((stats[:, 0] - reference[32][:, 0]).abs().mean()))
                return
            sizes = [int(v) for v in os.environ['ATM_THETA_BLOCKS'].split(',')] if 'ATM_THETA_BLOCKS' in os.environ else [None]
            reference = None
            schedule = [(i, b) for i in range(count+1) for b in (sizes if i%2 else sizes[::-1])]
            # Seeker groups neighbours of one base point. Compare it with
            # processing the same perturbation across all base points first.
            layouts = ['neighbors']
            layout_indices = {'neighbors': (None, None, len(params))}
            if os.environ.get('ATM_THETA_LAYOUTS')=='confirm':
                layouts.extend(('coordinate','interleaved','aligned','aligned_interleaved'))
                family = 2 * params.shape[1]
                self.assertEqual(len(params)%family,0)
                original = torch.arange(len(params),device=params.device).view(-1,family)
                interleaved = original.view(-1,2,params.shape[1]).transpose(1,2).reshape_as(original)
                padded = ((family+31)//32)*32
                valid_positions = (torch.arange(len(original),device=params.device)[:,None]*padded +
                                   torch.arange(family,device=params.device)[None,:]).reshape(-1)
                coordinate = original.T.reshape(-1)
                layout_indices['coordinate'] = (coordinate,coordinate.argsort().cpu(),len(params))
                adjacent = interleaved.reshape(-1)
                layout_indices['interleaved'] = (adjacent,adjacent.argsort().cpu(),len(params))
                for name,ordered in (('aligned',original),('aligned_interleaved',interleaved)):
                    # Each base's padding repeats its final original probe.
                    # Only the first `family` positions per base are restored.
                    padding = original[:,-1:].expand(-1,padded-family)
                    permutation = torch.cat((ordered,padding),dim=1).reshape(-1)
                    inverse = valid_positions[ordered.reshape(-1).argsort()].cpu()
                    layout_indices[name] = (permutation,inverse,len(permutation))
            for index,block,layout in [(i,b,l) for i,b in schedule for l in (layouts if i%2 else layouts[::-1])]:
                permutation,inverse,launch_candidates = layout_indices[layout]
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                initial = torch.cuda.memory_allocated()
                start = time.perf_counter_ns()
                batch = params if permutation is None else params.index_select(0,permutation)
                result = simulator.evaluate(prices[:,:length], analysis[:,:length], batch[:,2:], [config],
                                            initial_balance=target['balance_initial'], strategy=strategy,
                                            precision=32, block_size=block)
                torch.cuda.synchronize()
                wall = _elapsed(start)
                peak = torch.cuda.max_memory_allocated() - initial
                self.assertTrue(torch.isfinite(result.stats).all().item())
                stats,positions = result.stats.cpu(),result.positions.cpu()
                if inverse is not None:
                    stats,positions = stats[inverse], positions[inverse]
                trades = stats[:,2].numpy()
                if reference is None:
                    _kernel_resources()
                    reference = (stats,positions)
                else:
                    self.assertTrue(torch.equal(stats,reference[0]))
                    self.assertTrue(torch.equal(positions,reference[1]))
                _emit(stage='theta_prefix',index=index,block=block,layout=layout,rows=length,candidates=len(params),wall_ms=wall,
                      launch_candidates=launch_candidates,padding_candidates=launch_candidates-len(params),
                      incremental_bytes=peak,trades=float(trades.sum()),
                      sha256=hashlib.sha256(trades.tobytes()).hexdigest())
                del result,batch
            return
        source_path = Path(__file__).resolve().parents[2] / 'src/research/core/simulation/gpu/simulation.cu'
        source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
        _emit(stage = 'kernel', sha256 = source_hash)
        samples = {'seeker': [], 'theta': []}
        if original is not None:
            samples['before'] = []
        for index in range(count + 1):
            rows = {}
            order = ('seeker','theta') if index % 2 == 0 else ('theta','seeker')
            if original is not None:
                # Rotate the third engine through all positions in both orderings.
                offset = index % 3
                order = order[:offset]+('before',)+order[offset:]
            for name in order:
                runner = old if name == 'before' else simulator
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                initial = torch.cuda.memory_allocated()
                start = time.perf_counter_ns()
                if name == 'seeker':
                    result = engine._exitFunction__processBatch(params)
                else:
                    result = runner.evaluate(prices, analysis, params[:,2:], [config],
                                             initial_balance = target['balance_initial'],
                                             strategy = strategy, precision = 32)
                torch.cuda.synchronize()
                wall = _elapsed(start)
                extra = torch.cuda.max_memory_allocated() - initial
                wallet, trades = ((result[0], result[-1]) if name == 'seeker' else
                                  (result.field('wallet_balance'), result.field('trade_count')))
                self.assertTrue(bool(torch.isfinite(wallet).all()))
                rows[name] = (wallet.cpu(), trades.cpu())
                if original is not None and name!='seeker':
                    reference = original if name=='before' else current
                    self.assertTrue(reference==(result.stats.cpu().numpy().tobytes(),
                                                result.positions.cpu().numpy().tobytes()))
                digest = hashlib.sha256()
                for vector in rows[name]:
                    digest.update(vector.contiguous().numpy().tobytes())
                self.assertEqual(hashlib.sha256(source_path.read_bytes()).hexdigest(), source_hash)
                del wallet, trades, result
                _emit(stage = 'paired', index = index, engine = name, wall_ms = wall,
                      incremental_bytes = extra, candidates = len(params), rows = prices.size(1),
                      wallet_and_trade_counts_sha256 = digest.hexdigest())
                if index:
                    samples[name].append(wall)
                elif name=='theta':
                    _kernel_resources()
            _emit(stage = 'paired_diff', index = index,
                  unequal_trade_counts = int((rows['seeker'][1] != rows['theta'][1]).sum()),
                  mean_abs_balance_difference = (rows['seeker'][0] - rows['theta'][0]).abs().mean().item())
        _emit(stage = 'paired_summary', **{name+'_ms': _summarize(values)
                                          for name,values in samples.items()})
