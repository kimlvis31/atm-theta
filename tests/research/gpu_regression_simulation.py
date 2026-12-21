"""Permanent archive-backed 17-module replay; invoked by the opt-in regression runner.

No analysis, strategy, account, execution or model method is substituted. Only
DATAMANAGER requests are served by the supplied immutable market archive.
Directories are supplied by the caller; artifacts are retained on failure.
"""
from collections import Counter, defaultdict
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import shutil
import sys
import threading
import time

PROJECT = Path(__file__).resolve().parents[2]


def _hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _json_value(value):
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_json_value(item) for item in value)
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _write(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(_json_value(value), stream, sort_keys=True, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())


def _directory(path):
    path = Path(path).resolve(strict=True)
    root = Path(__file__).resolve().parent
    if not path.is_dir() or path == root or not path.is_relative_to(root):
        raise ValueError('Use a pre-created directory strictly below tests/research')
    if any(part.is_symlink() for part in (Path(path), *Path(path).parents)):
        raise ValueError('Regression directories must not traverse symlinks')
    return path


class _ArchiveIPC:
    def __init__(self, market, native):
        self.market, self.native = market, native

    def sendFAR(self, **kwargs):
        target = self.market if kwargs['targetProcess'] == 'DATAMANAGER' else self.native
        return target.sendFAR(**kwargs)

    def processFARRs(self):
        self.market.processFARRs()
        self.native.processFARRs()

    def cancelFAR(self, requestID):
        self.market.cancelFAR(requestID)


class _Measurements:
    """Read-only local-event counts and sampled process memory, with no wrappers."""
    def __init__(self):
        self.calls, self.seconds = Counter(), Counter()
        self.active = defaultdict(list)
        self.peak_rss = self.peak_private = 0
        self.private_kind = None
        self.stop_event = threading.Event()
        self.slot = None
        self.errors = []

    def sample(self):
        try:
            info = self.process.memory_full_info()
            self.peak_rss = max(self.peak_rss, info.rss)
            self.private_kind = 'private' if hasattr(info, 'private') else 'uss' if hasattr(info, 'uss') else None
            if self.private_kind:
                self.peak_private = max(self.peak_private, getattr(info, self.private_kind))
        except Exception as error:
            self.errors.append(type(error).__name__ + ': ' + str(error))

    def _sample_loop(self):
        while not self.stop_event.wait(.05):
            self.sample()

    def __enter__(self):
        import psutil
        from common.market_analysis import analyzers
        from common.neural_networks.inference import _InferenceModel
        from research.core.simulation.gpu.analysis import AnalysisCache
        from research.core.simulation.gpu.engine import GPUSimulator
        from research.core.simulation.gpu.ivp import StreamingIVP
        from research.core.simulation.gpu.runtime import _Kernel
        from research.core.simulation.gpu.streaming import IndicatorContinuation
        from research.core.simulation.nna_inference import ResearchInferenceModel
        self.process = psutil.Process()
        self.sample()
        self.thread = threading.Thread(target=self._sample_loop, name='RegressionMemory', daemon=True)
        self.thread.start()
        self.codes = {entry['FN_GENERATE'].__code__: 'cpu.' + name for name, entry in analyzers.ANALYSES.items()}
        self.codes.update({AnalysisCache.get.__code__: 'gpu.cache', IndicatorContinuation.advance.__code__: 'gpu.advance',
            StreamingIVP.advance.__code__: 'gpu.ivp', GPUSimulator.evaluate.__code__: 'gpu.evaluate',
            ResearchInferenceModel.forward.__code__: 'nna.forward.research', _InferenceModel.forward.__code__: 'nna.forward.original',
            _Kernel.__call__.__code__: 'gpu.kernel'})
        monitor = sys.monitoring
        self.slot = next((slot for slot in range(5, -1, -1) if monitor.get_tool(slot) is None), None)
        if self.slot is None:
            self.__exit__(None, None, None)
            raise RuntimeError('No sys.monitoring slot for regression measurement')
        monitor.use_tool_id(self.slot, 'Regression actual calls')
        self.thread_id = threading.get_ident()
        monitor.register_callback(self.slot, monitor.events.PY_START, self.enter)
        monitor.register_callback(self.slot, monitor.events.PY_RETURN, self.leave)
        for code in self.codes:
            monitor.set_local_events(self.slot, code, monitor.events.PY_START | monitor.events.PY_RETURN)
        return self

    def enter(self, code, offset):
        if threading.get_ident() != self.thread_id:
            return
        label = self.codes[code]
        frame = sys._getframe(1)
        while frame is not None and frame.f_code is not code:
            frame = frame.f_back
        if frame is not None:
            values = frame.f_locals
            if label == 'gpu.cache':
                label += '.' + str(values.get('analysisType'))
            elif label in ('gpu.advance', 'gpu.kernel'):
                label += '.' + str(getattr(values.get('self'), 'analysis' if label == 'gpu.advance' else 'name', 'unknown'))
        self.calls[label] += 1
        self.active[code].append((label, time.perf_counter()))

    def leave(self, code, offset, result):
        if threading.get_ident() == self.thread_id and self.active[code]:
            label, started = self.active[code].pop()
            self.seconds[label] += time.perf_counter() - started

    def __exit__(self, *args):
        if self.slot is not None:
            monitor = sys.monitoring
            for code in self.codes:
                monitor.set_local_events(self.slot, code, 0)
            monitor.register_callback(self.slot, monitor.events.PY_START, None)
            monitor.register_callback(self.slot, monitor.events.PY_RETURN, None)
            monitor.free_tool_id(self.slot)
            self.slot = None
        self.stop_event.set()
        self.thread.join()
        self.sample()

    def result(self):
        return dict(peak_rss_mib=self.peak_rss/2**20,
            peak_private_mib=self.peak_private/2**20 if self.private_kind else None,
            private_measurement=self.private_kind, memory_sampling_seconds=.05,
            calls=dict(self.calls), call_seconds=dict(self.seconds), measurement_errors=self.errors,
            timing_note='Instrumented wall time; nested call times overlap. GPU call times are host submission time.')


def _request(market):
    from common.trade_strat.teffunctions import TEFFUNCTIONS_DESCRIPTORS
    from research.core.cli.launch import readInput
    from gpu_full_market_config import MODEL_CODE, configureAll
    from test_gpu_analysis import STS_PARAMS
    from test_gpu_portfolio_pathfinder import _INITIAL
    request = readInput(PROJECT, 'simulation', 'example.json')
    symbols = tuple(market.markets)
    start, end = market.start, market.start + market.bars*60
    request.update(simulationRange=[start, end], considerSlippage=True, inferencePrecision=32)
    asset = request['assets']['USDT']
    asset.update(initialWalletBalance=_INITIAL, allocationRatio=1, _positionSymbols=list(symbols),
        _positionSymbols_crossed=list(symbols[::2]), _positionSymbols_isolated=list(symbols[1::2]))
    position = request['positions'].pop('BTCUSDT')
    trade = request['tradeConfigurations'].pop('PASSIVE')
    trade.update(orderType='MARKET', orderOffset=None, teff_functionType='PATHFINDER', postStopLossReentry=True,
        teff_functionParams=[entry['defaultValue'] for entry in TEFFUNCTIONS_DESCRIPTORS['PATHFINDER']])
    analyses = request['currencyAnalysisConfigurations']['SMA20']
    analyses['5'] = dict(analyses['0'], SMA_Master=False, MST_Master=True, MST_0_LineActive=True, MST_0_NSamples=5)
    analyses['0'].update(SMA_Master=False, STS_Master=True, **{'STS_'+key: value for key, value in STS_PARAMS.items()})
    for symbol, digits in market.markets.items():
        isolated = symbol in asset['_positionSymbols_isolated']
        targets = ('kline', 'depth', 'aggTrade', 'metric')
        request['positions'][symbol] = dict(position, precisions=dict(digits), tradeConfigurationCode=symbol,
            assumedRatio=1/len(symbols), weightedAssumedRatio=round(position['leverage']/len(symbols),3), isolated=isolated,
            firstOpenTSs=dict.fromkeys(targets, start), dataRanges={name:[[start,end-1]] for name in targets})
        request['tradeConfigurations'][symbol] = dict(trade, isolated=isolated)
    return configureAll(request, MODEL_CODE)


def _identity(market, request, reference_dir, *, record):
    from common.neural_networks.model_store import inferenceModelPath, loadInferenceData
    from gpu_full_market_config import MODEL_CODE
    model = inferenceModelPath(PROJECT, MODEL_CODE)
    if not model.is_file():
        raise FileNotFoundError('Install the existing fixed fixture model before running: '+str(model))
    data = loadInferenceData(PROJECT, MODEL_CODE)
    if data['neuralNetworkType'] != 'MLP' or data['nKlines'] != 8:
        raise ValueError('Expected the existing fixed eight-bar MLP fixture')
    models = reference_dir/'models'
    if record:
        models.mkdir(exist_ok=True)
    saved = models/model.name
    if not saved.exists():
        if not record:
            raise FileNotFoundError('The reference bundle is missing its frozen model '+str(saved))
        with model.open('rb') as source, saved.open('xb') as target:
            shutil.copyfileobj(source, target)
    digest = _hash(model)
    if _hash(saved) != digest:
        raise ValueError('The model weights changed after the reference was frozen')
    sources = {}
    for relative in ('src/common/market_analysis', 'src/common/trade_core', 'src/common/trade_strat',
                     'src/common/neural_networks', 'sys/data/common/market-analysis',
                     'sys/data/common/tef_function_models', 'sys/data/common/trading_strategies'):
        for path in sorted((PROJECT/relative).rglob('*.py')):
            if path.name != 'gpu.py':
                sources[str(path.relative_to(PROJECT))] = _hash(path)
    fixture = Path(__file__).with_name('gpu_full_market_config.py')
    sources[str(fixture.relative_to(PROJECT))] = _hash(fixture)
    for path in sorted((PROJECT/'src/research/core/simulation').glob('*.py')):
        if path.name not in ('gpu_replay.py', 'nna_fp8.py'):
            sources[str(path.relative_to(PROJECT))] = _hash(path)
    manifest = getattr(market, 'manifest', None)
    if not isinstance(manifest, dict) or not manifest.get('files'):
        raise ValueError('Archive must expose its checksum-bearing manifest before replay')
    return _json_value(dict(symbols=list(market.markets), start=market.start, bars=market.bars,
        request=request, market_manifest=manifest, models={MODEL_CODE:digest}, cpu_sources=sources,
        runtime=dict(python=sys.version), warmup_runs=0, repeats=1, seed=0,
        history_policy='Original Simulation warmup within replay; archive prehistory is retained but not injected'))


def _trade_coverage(result):
    """Reconstruct flat-to-flat episodes from recorded signed totalQuantity.

    This runs after the timed replay. It never converts fill counts into an
    assumed number of round trips or infers cancellations from absent fills.
    """
    logs = result['tradeLogs']
    symbols = tuple(result['positions'])
    counts = Counter(row['positionSymbol'] for row in logs)
    days = sorted({int(row['timestamp'])//86400 for row in logs})
    quantities = dict.fromkeys(symbols, 0.)
    active, completed, forced, invalid = {}, [], [], []
    side_counts, logic_counts = Counter(), Counter()
    normal_closes = {'EXIT','CLEAR','FSLIMMED','FSLCLOSE'}
    for index, row in enumerate(logs):
        symbol, stamp = row['positionSymbol'], int(row['timestamp'])
        before, after = quantities[symbol], row['totalQuantity']
        digits = result['positions'][symbol]['precisions']['quantity']
        delta = row['quantity'] * (1 if row['side']=='BUY' else -1)
        side_counts[row['side']] += 1
        logic_counts[row['logicSource']] += 1
        if round(before+delta,digits) != after or before*after < 0:
            invalid.append(dict(index=index,symbol=symbol,timestamp=stamp,before=before,after=after,
                filled_quantity=row['quantity'],side=row['side'],reason='Signed position transition requires review'))
        if before == 0 and after != 0:
            active[symbol] = dict(symbol=symbol,entry_timestamp=stamp,entry_index=index,
                direction='LONG' if after>0 else 'SHORT',strategy=result['tradeConfigurations'][
                    result['positions'][symbol]['tradeConfigurationCode']]['teff_functionType'],
                fills=0,additional_entry_fills=0,partial_exit_fills=0,fees=0.,profit=0.)
        cycle = active.get(symbol)
        if cycle is not None:
            cycle['fills'] += 1
            cycle['fees'] += row['tradingFee']
            cycle['profit'] += row['profit']
            if before != 0 and abs(after)>abs(before):
                cycle['additional_entry_fills'] += 1
            if before != 0 and after != 0 and abs(after)<abs(before):
                cycle['partial_exit_fills'] += 1
            if after == 0:
                cycle.update(exit_timestamp=stamp,exit_index=index,exit_reason=row['logicSource'],
                    crosses_utc_day=cycle['entry_timestamp']//86400 != stamp//86400,
                    crosses_1day_boundary=(cycle['entry_timestamp']-1719792000)//86400 != (stamp-1719792000)//86400,
                    crosses_7day_boundary=(cycle['entry_timestamp']-1719792000)//604800 != (stamp-1719792000)//604800)
                (completed if row['logicSource'] in normal_closes else forced).append(cycle)
                del active[symbol]
        quantities[symbol] = after
    round_counts = Counter(row['symbol'] for row in completed)
    round_directions = Counter(row['direction'] for row in completed)
    round_strategies = Counter(row['strategy'] for row in completed)
    return dict(unit='actual tradeLogs fills plus signed flat-to-flat position episodes', records=len(logs),
        symbols_with_records=len(counts), per_symbol={symbol:counts[symbol] for symbol in symbols},
        utc_days_with_records=days, zero_trade_symbols=[symbol for symbol in symbols if not counts[symbol]],
        completed_round_trips=len(completed), symbols_with_completed_round_trips=len(round_counts),
        round_trips_by_symbol={symbol:round_counts[symbol] for symbol in symbols},
        round_trips_by_direction=dict(round_directions), round_trips_by_strategy=dict(round_strategies),
        actual_fill_sides=dict(side_counts), actual_fill_reasons=dict(logic_counts),
        completed_episodes=completed, forced_or_unknown_closed_episodes=forced,
        unfinished_episodes=list(active.values()), ending_quantities=quantities,
        transition_issues=invalid, additional_entry_fills=sum(row['additional_entry_fills'] for row in completed),
        partial_exit_fills=sum(row['partial_exit_fills'] for row in completed),
        configured_order_types=sorted({entry['orderType'] for entry in result['tradeConfigurations'].values()}),
        round_trip_reconstruction_verified=not invalid,
        field_names=sorted({key for row in logs for key in row}),
        unverified=['Individual order IDs/types, requested sizes, partial order fills and cancellations are absent from saved tradeLogs',
                    'Partial exits are position reductions, not proof of partial order execution',
                    'This fixed scenario configures MARKET orders; LIMIT execution is not exercised',
                    'End-of-test forced closure is not introduced; unfinished positions remain excluded'])


def _differences(left, right, path='result', limit=64):
    differences = []
    def visit(a, b, key):
        if len(differences) >= limit:
            return
        if isinstance(a, dict) and isinstance(b, dict):
            for field in sorted(set(a)|set(b), key=str):
                if field not in a or field not in b:
                    differences.append(dict(field=key+'.'+str(field), reason='missing field'))
                else:
                    visit(a[field], b[field], key+'.'+str(field))
        elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            if len(a) != len(b):
                differences.append(dict(field=key, cpu_length=len(a), gpu_length=len(b)))
            for index, (x, y) in enumerate(zip(a,b)):
                visit(x,y,key+'['+str(index)+']')
        elif a != b and not (isinstance(a,float) and isinstance(b,float) and math.isnan(a) and math.isnan(b)):
            item = dict(field=key,cpu=_json_value(a),gpu=_json_value(b))
            if type(a) in (int,float) and type(b) in (int,float) and math.isfinite(a) and math.isfinite(b):
                item.update(absolute_error=abs(b-a), relative_error_percent=None if a==0 else abs((b-a)/a)*100)
            differences.append(item)
    visit(left,right,path)
    return differences


def run_regression_simulation(test, market, output_dir, reference_dir, mode, chunk_days):
    """Run/reuse CPU once, or compare an actual GPU64 replay to that complete bundle."""
    from common.comm import ipc
    from gpu_full_market_config import fullMarketRegistry
    from gpu_market_observer import ReusableMarketObserver
    from research.core.cli.simulation_input import validate
    from research.core.simulation.results.result_store import ResultWorker, readResult
    from research.core.simulation.simulation import Simulation
    import torch
    if mode not in ('CPU','GPU64') or type(chunk_days) is not int or not 1 <= chunk_days <= 30:
        raise ValueError('mode must be CPU/GPU64 and chunk_days an integer from 1 to 30')
    test.assertEqual((market.start, market.bars, len(market.markets)), (1719792000,43201,10))
    output_dir, reference_dir = _directory(output_dir), _directory(reference_dir)
    if output_dir == reference_dir:
        raise ValueError('Use separate simulation output and CPU reference directories')
    os.environ['ATM_RESEARCH_FULL_OBSERVER'] = 'confirm'
    request = _request(market)
    identity = _identity(market, request, reference_dir, record=mode=='CPU')
    bundle_path = reference_dir/'simulation_reference.json'
    bundle = None
    if bundle_path.is_file():
        bundle = json.loads(bundle_path.read_text(encoding='utf-8'))
        if bundle['identity'] != identity:
            raise ValueError('CPU reference conditions, source, archive or fixed weights changed')
        import numpy as np
        analysis_manifest = json.loads((reference_dir/'cpu_reference.json').read_text(encoding='utf-8'))
        recorded_runtime = analysis_manifest.get('identity',{}).get('runtime')
        required_runtime = dict(python=sys.version,numpy=np.__version__,torch=str(torch.__version__))
        if recorded_runtime != required_runtime:
            raise ValueError('CPU reference must record matching Python, NumPy and Torch versions; missing values are not permitted')
        for name, digest in bundle['files'].items():
            path = reference_dir/name
            if not path.resolve().is_relative_to(reference_dir) or _hash(path) != digest:
                raise ValueError('CPU reference file failed integrity verification: '+name)
        if mode == 'CPU':
            with (reference_dir/bundle['result_bin']).open('rb') as stream:
                saved_result = readResult(stream)['result']
            reused = dict(bundle['measurement'], trades=_trade_coverage(saved_result),
                reference_reused=True, reference=str(bundle_path))
            _write(output_dir/'measurement.json',reused)
            return _json_value(reused)
    elif mode != 'CPU':
        raise ValueError('Create the complete CPU bundle before the GPU comparison')
    if (output_dir/'measurement.json').exists() or (reference_dir/'cpu_reference.npy').exists() and mode=='CPU':
        raise FileExistsError('Refusing to overwrite an existing or interrupted replay; retain it and choose a fresh directory')
    code = 'regression_'+mode
    settings = dict(deepcopy(request), device='CPU' if mode=='CPU' else 'GPU', simulationCode=code)
    if mode != 'CPU':
        settings.update(enginePrecision=64, analysisPrecision=64, strategyParameterPrecision=64)
    params = validate(settings)
    observer = simulation = measurements = None
    report = dict(mode=mode, status='running', reference_reused=mode!='CPU', chunk_days=chunk_days,
        symbols=list(market.markets), bars=market.bars, modules=17, seed=0, repeats=1, warmup_runs=0,
        kips_denominator='10 symbols × 43201 observed minutes / wall seconds / 1000',
        instrumented=True, buffer_mode='existing product sequential single buffer',
        unverified=['Independent future-data mutation check is a separate short regression stage',
                    'Archive record timestamps do not establish exchange publication/receive availability'])
    import platform
    report['environment'] = dict(platform=platform.platform(),python=sys.version,torch=str(torch.__version__),
        cuda_runtime=torch.version.cuda,device='CPU' if mode=='CPU' else torch.cuda.get_device_name(),
        gpu_sources_sha256={str(path.relative_to(PROJECT)):_hash(path) for path in sorted(
            (PROJECT/'src/research/core/simulation/gpu').glob('*')) if path.suffix in ('.py','.cu','.cuh')})
    _write(output_dir/'conditions.json', dict(identity=identity, mode=mode, chunk_days=chunk_days))
    begin = time.perf_counter()
    try:
        with ExitStack() as stack:
            spec = stack.enter_context(fullMarketRegistry())
            observer = ReusableMarketObserver(tuple(market.markets), market.start, market.bars, spec.features,
                reference_dir=reference_dir, mode='record_cpu' if mode=='CPU' else 'compare_gpu')
            stack.callback(observer.close)
            channels = {name:queue.Queue() for name in ('SIMULATOR0','SIMULATIONMANAGER')}
            client, server = ipc.IPCAssistant('SIMULATOR0',channels), ipc.IPCAssistant('SIMULATIONMANAGER',channels)
            stack.callback(client.terminate)
            stack.callback(server.terminate)
            updates = []
            for name in ('onSimulationUpdate','onSimulationCompletion'):
                server.addFARHandler(name,lambda requester, **event: updates.append(event),
                    executionThread=ipc._THREADTYPE_MT,immediateResponse=False)
            worker = ResultWorker(output_dir,server)
            worker.start()
            stack.callback(worker.terminate)
            original_path = worker.store.resultPath(code)
            if original_path.exists():
                raise FileExistsError('Refusing to replace preserved original result '+str(original_path))
            if mode != 'CPU':
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            with _Measurements() as measurements:
                begin = time.perf_counter()
                kwargs = dict(gpuChunkDays=chunk_days) if mode!='CPU' else {}
                simulation = Simulation(str(PROJECT),0,_ArchiveIPC(market,client),creationTime=market.start,**params,**kwargs)
                simulation.start()
                (observer.start_cpu if mode=='CPU' else observer.start_gpu)(simulation)
                checkpoint = begin+60
                while simulation.getStatus() not in ('ERROR','COMPLETED'):
                    simulation.ipcA.processFARRs()
                    simulation.process()
                    server.processFARs()
                    if observer.errors:
                        raise AssertionError('Analysis observation failed: '+repr(observer.errors))
                    if time.perf_counter() >= checkpoint:
                        observer.progress()
                        checkpoint = time.perf_counter()+60
                    time.sleep(.0005)
                test.assertEqual(simulation.getStatus(),'COMPLETED',simulation._Simulation__errorMsg)
                notification_deadline = time.perf_counter()+10
                while not any(event.get('simulationCode')==code and 'simulationSummary' in event for event in updates):
                    server.processFARs()
                    if time.perf_counter() > notification_deadline:
                        raise AssertionError('Saved replay completion acknowledgement was not delivered')
                    time.sleep(.0005)
                if mode!='CPU':
                    torch.cuda.synchronize()
                elapsed = time.perf_counter()-begin
                report.update(seconds=elapsed,kips=market.bars*len(market.markets)/elapsed/1000)
            report.update(measurements.result())
            report.update(peak_vram_mib=0 if mode=='CPU' else torch.cuda.max_memory_allocated()/2**20,
                peak_vram_reserved_mib=0 if mode=='CPU' else torch.cuda.max_memory_reserved()/2**20)
            with original_path.open('rb') as stream:
                record = readResult(stream)
            result = record['result']
            report.update(original_bin=str(original_path), original_bin_sha256=_hash(original_path),
                trades=_trade_coverage(result), ending_balance=result['simulationSummary']['USDT']['walletBalance_final'])
            if mode=='CPU':
                analysis = observer.stop_cpu()
                report.update(status='complete',analysis=analysis,
                    module_measurements={code:dict(calls=measurements.calls['cpu.'+code],
                        host_seconds=measurements.seconds['cpu.'+code],
                        finite_cells=int(observer._cpu_finite[:,indices].sum()),
                        observed_cells=int(observer._checked[:,indices].sum()))
                        for code,indices in observer.groups.items()})
                files = {}
                for path in sorted(worker.store.path_results.glob('*.bin')):
                    destination = reference_dir/path.name
                    with path.open('rb') as source, destination.open('xb') as target:
                        shutil.copyfileobj(source,target)
                    files[destination.name] = _hash(destination)
                files.update({name:_hash(reference_dir/name) for name in ('cpu_reference.npy','cpu_reference.json')})
                report.update(reference_reused=False, reference=str(bundle_path))
                _write(bundle_path,dict(identity=identity,files=files,result_bin=original_path.name,measurement=report))
            else:
                with (reference_dir/bundle['result_bin']).open('rb') as stream:
                    cpu = readResult(stream)['result']
                ignored = {'enginePrecision','analysisPrecision','strategyParameterPrecision'}
                mismatches = _differences({k:v for k,v in cpu.items() if k not in ignored},
                    {k:v for k,v in result.items() if k not in ignored})
                report.update(result_comparison=dict(exact=not mismatches, first_mismatches=mismatches,
                    sample_limit=64, numeric_tolerance=0), cpu_trades=_trade_coverage(cpu))
                try:
                    report['analysis'] = observer.stop_gpu()
                except AssertionError:
                    report['analysis'] = getattr(observer,'report',None) or dict(module_totals={code:dict(checked=int(observer._checked[:,indices].sum()),
                        exact_mismatches=int(observer._exact[:,indices].sum()),outside_tolerance=int(observer._outside[:,indices].sum()))
                        for code,indices in observer.groups.items()},first_failure=observer.first_failure,
                        errors=observer.errors,windows=observer.gpu_windows)
                    raise
                expected = (market.bars+chunk_days*1440-1)//(chunk_days*1440)
                test.assertEqual(len(observer.gpu_windows),expected)
                test.assertEqual(measurements.calls['gpu.evaluate'],expected)
                report['processed_chunks'] = len(observer.gpu_windows)
                report['module_measurements'] = {code:dict(
                    cache_calls=measurements.calls['gpu.cache.'+code],
                    continuation_calls=measurements.calls['gpu.advance.'+code],
                    observed_cells=int(observer._checked[:,indices].sum()),
                    finite_cells=int(observer._gpu_finite[:,indices].sum()),
                    independent_jobs_per_launch=None,
                    limitation='Kernel counts are recorded by name; batched-job instrumentation is not implemented')
                    for code,indices in observer.groups.items()}
                test.assertFalse(mismatches,'CPU/GPU saved results differ: '+repr(mismatches[:1]))
                report['status'] = 'complete'
    except BaseException as error:
        report.update(status='failed',error=type(error).__name__+': '+str(error))
        if measurements is not None:
            report.update(measurements.result())
        report.setdefault('seconds',time.perf_counter()-begin)
        _write(output_dir/'measurement.json',report)
        raise
    finally:
        if simulation is not None:
            simulation.closeMarketTransport()
    _write(output_dir/'measurement.json',report)
    return _json_value(report)
