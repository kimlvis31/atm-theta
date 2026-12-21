"""Permanent 17-analysis search baseline using the existing scale-test policy.

The runner supplies the read-only public market and permanent output paths.
No model training, synthetic predictions, temporary projects or live orders.
"""
import dataclasses
from functools import wraps
import hashlib
import json
import os
import shutil
import platform
import inspect
import subprocess
import threading
import time
from pathlib import Path


def _digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def _json(path, values):
    from gpu_regression_simulation import _json_value
    with path.open('x', encoding='utf-8') as output:
        json.dump(_json_value(values), output, indent=2, sort_keys=True, allow_nan=False)


class _Memory:
    def __init__(self):
        import psutil
        self.process = psutil.Process()
        self.stop = threading.Event()
        self.rss = self.private = 0
        self.private_kind = 'private'
        self.error = None
        self.sample()
        self.initial_rss, self.initial_private = self.rss, self.private
        self.thread = threading.Thread(target=self.poll, name='gpu-search-memory', daemon=True)

    def sample(self):
        info = self.process.memory_info()
        private = getattr(info, 'private', None)
        if private is None:
            private = self.process.memory_full_info().uss
            self.private_kind = 'USS (platform private-memory substitute)'
        self.rss, self.private = max(self.rss, info.rss), max(self.private, private)

    def poll(self):
        try:
            while not self.stop.wait(.05):
                self.sample()
        except BaseException as error:
            self.error = error

    def finish(self):
        self.stop.set()
        self.thread.join()
        self.sample()
        if self.error is not None:
            raise self.error


def _workload(model_code):
    import numpy as np
    from test_gpu_indicator_profile import settings
    from research.core.cli.gpu_market import AnalysisParameterBinding
    from research.core.optimization.parameter_optimizer import ParameterSpec
    from research.core.simulation.gpu.analysis import _PACKAGES
    from research.core.simulation.gpu.strategy_registry import FeatureSpec
    cases = settings()
    cases['NNA'] = dict(nnCode=model_code, alpha=.01, beta=2)
    cases['IVP'] = dict(nSamples=30, gammaFactor=.05, deltaFactor=1.,
                        prominence=.1, distance=5, height=.5)
    features, columns = [], {}
    for code, params in cases.items():
        fields = ('NNA',) if code == 'NNA' else ('NB4', 'NB5') if code == 'IVP' else (_PACKAGES[code][1][-1],)
        columns[code] = list(range(len(features), len(features)+len(fields)))
        features.extend(FeatureSpec(code+'_'+field, 0, 'indicator', field, code,
            tuple(params.items()), closed=code != 'NNA') for field in fields)
    binding = AnalysisParameterBinding(features, {0: {code+'_0': value for code, value in cases.items()}})
    # Same parameter changes as measure_optimizer_scale, plus NNA beta. Twenty
    # analysis groups keep all 52,000 candidate rows distinct at four decimals.
    groups, count = 20, 52000
    changes = {code: ('nSamples', cases[code]['nSamples']+groups-1)
               for code in cases if 'nSamples' in cases[code]}
    changes.update(STS=('OSCScale', 1.25), PSAR=('acceleration', .01), SWING=('swingRange', .04),
                   MMACD=('signal_nSamples', 6), NNA=('alpha', 1.))
    specs = []
    for code, (parameter, stop) in changes.items():
        value = cases[code][parameter]
        specs.append(ParameterSpec('0.'+code+'_0.'+parameter, min(value, stop), max(value, stop),
            decimals=0 if type(value) is int else 4, kind='analysis'))
    specs.append(ParameterSpec('0.NNA_0.beta', 2, 20, decimals=0, kind='analysis'))
    specs.append(ParameterSpec('scale', .1, .9, decimals=4, kind='strategy'))
    binding.validate_specs(specs)
    rows = np.empty((count, len(specs)), dtype=np.float64)
    for index, spec in enumerate(specs):
        fraction = np.arange(count, dtype=np.float64)/(count-1) if spec.kind == 'strategy' else np.arange(count) % groups/(groups-1)
        rows[:, index] = np.round(spec.minimum+(spec.maximum-spec.minimum)*fraction, spec.decimals)
    return binding, features, columns, specs, rows


def run_regression_search(test, market, output_dir, reference_dir, chunk_days, *, buffer_count=1):
    import numpy as np
    import torch
    from gpu_full_market_config import MODEL_CODE
    from test_optimizer_scale import _commodity_policy
    from common.neural_networks.model_store import _decodeInferenceData
    from research.core.simulation.nna_inference import create_research_inference_model
    from research.core.optimization.market_analysis import MarketAnalysisBuilder
    from research.core.optimization.parameter_optimizer import ParameterSpace, SimulationObjective, ScoreConfig
    from research.core.simulation.gpu.engine import GPUSimulator, SymbolConfig, STAT_FIELDS
    from research.core.cli.gpu_market_mixed import iter_score_group_chunks, dependency_group_key
    from gpu_regression_simulation import _Measurements
    from research.core.simulation.gpu.strategies import target_strategy

    test.assertIn(chunk_days, (1, 7))
    if type(buffer_count) is not int or buffer_count not in (1,2):
        raise ValueError('buffer_count must be 1 or 2')
    test.assertTrue(torch.cuda.is_available(), 'CUDA required; no CPU fallback')
    test.assertIsInstance(output_dir, Path)
    test.assertIsInstance(reference_dir, Path)
    test.assertNotEqual(output_dir.resolve(), reference_dir.resolve())
    output_dir.mkdir(parents=True, exist_ok=True)
    reference_dir.mkdir(parents=True, exist_ok=True)
    prefix = 'search_'+str(chunk_days)+'d'
    for suffix in ('.json', '.npz', '_started.json'):
        if (output_dir/(prefix+suffix)).exists():
            raise FileExistsError('Search output is permanent; use a new output directory: '+str(output_dir/(prefix+suffix)))
    project = Path(__file__).resolve().parents[2]
    symbols = tuple(market.markets)
    start, bars, count, groups = 1719792000, 10080, 52000, 20
    test.assertEqual(len(symbols), 10)
    test.assertEqual(market.start, start)
    model_dir = reference_dir/'models'
    model_dir.mkdir(exist_ok=True)
    model_path = model_dir/(MODEL_CODE+'.safetensors')
    record_baseline = bool(os.environ.get('ATM_GPU_REGRESSION_BASELINE')) and not (reference_dir/'search_baseline.npz').exists()
    if record_baseline and (reference_dir/'search_baseline.json').exists():
        raise FileExistsError('Incomplete versioned search baseline; refusing regeneration')
    for name in ('search_candidates.npy','search_conditions.json','search_market.json',
                 'search_baseline.npz','search_baseline.json'):
        if record_baseline and name.startswith('search_baseline.'):
            continue
        if not (reference_dir/name).is_file():
            raise FileNotFoundError('Preserved search fixture required; never regenerate '+name)
    if not model_path.is_file():
        raise FileNotFoundError('Preserved search model is required: '+str(model_path))
    original_model = project/'sys/data/common/neural-networks'/(MODEL_CODE+'.safetensors')
    if original_model.exists() and _digest(original_model) != _digest(model_path):
        raise ValueError('Original NNA fixture differs from the permanent search model')
    model_hash = _digest(model_path)
    binding, features, columns, specs, generated = _workload(MODEL_CODE)
    test.assertEqual(len(columns), 17)
    candidate_path = reference_dir/'search_candidates.npy'
    candidates_host = np.load(candidate_path, allow_pickle=False)
    np.testing.assert_array_equal(candidates_host, generated)
    test.assertEqual(len(np.unique(candidates_host, axis=0)), count)
    del generated
    space = ParameterSpace(specs, symbols)
    conditions_path = reference_dir/'search_conditions.json'
    conditions = dict(format=1, symbols=list(symbols), start=start, bars=bars, candidates=count,
        groups=groups, seed=None, candidate_generation='ordered scale-test all-settings groups v1',
        candidate_sha256=_digest(candidate_path), model_code=MODEL_CODE, model_sha256=model_hash,
        engine_precision=32, analysis_precision=32, strategy_parameter_precision=32, inference_precision=32,
        initial_balance=100000., strategy='existing optimizer_scale commodity policy / target_strategy',
        policy_sha256=hashlib.sha256(inspect.getsource(_commodity_policy).encode()).hexdigest(),
        analysis_settings=binding.settings, parameters=[dataclasses.asdict(spec) for spec in specs],
        feature_fields={code: [features[i].field for i in positions] for code, positions in columns.items()},
        combined=False, warmup_runs=0, measured_runs=1, compilation_included=True,
        market_targets=['kline', 'depth', 'metric', 'aggTrade'])
    # JSON round-trip makes interval keys comparable after loading the saved manifest.
    conditions = json.loads(json.dumps(conditions, allow_nan=False))
    test.assertEqual(json.loads(conditions_path.read_text(encoding='utf-8')), conditions,
                     'Saved search settings/candidates/model differ; preserve both runs separately')
    baseline_path = reference_dir/'search_baseline.npz'
    if not record_baseline:
        baseline_metadata = json.loads((reference_dir/'search_baseline.json').read_text(encoding='utf-8'))
        test.assertEqual(_digest(baseline_path), baseline_metadata['sha256'], 'Saved baseline file is damaged')
        test.assertEqual(_digest(conditions_path), baseline_metadata['conditions_sha256'])
    try:
        revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=project, text=True).strip()
        changes = subprocess.check_output(['git', 'diff', '--binary', 'HEAD'], cwd=project)
    except (OSError, subprocess.CalledProcessError):
        revision, changes = None, b''
    version = dict(commit=revision, working_diff_sha256=hashlib.sha256(changes).hexdigest(),
        python=platform.python_version(), numpy=np.__version__, torch=torch.__version__, cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()))
    _json(output_dir/(prefix+'_started.json'), dict(conditions=conditions, version=version,
                                                  chunk_days=chunk_days, buffer_count=buffer_count))
    memory = _Memory()
    memory.thread.start()
    torch.cuda.synchronize()
    initial_vram = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    tick = time.perf_counter()
    builder = context = objective = inference_patch = measurements = None
    result = None
    phases = dict(load_seconds=0., prepare_seconds=0., analysis_seconds=0., adapter_seconds=0., simulation_seconds=0.)
    forward_calls = []
    final_stats, plans = [], []
    try:
        raw, checksum = {}, hashlib.sha256()
        load_tick = time.perf_counter()
        for symbol in symbols:
            raw[symbol] = {}
            for target in conditions['market_targets']:
                rows = {}
                for offset in range(0, bars, 1440):
                    first = start+offset*60
                    rows.update(market.rows(symbol, target, first, min(start+(bars-1)*60, first+86340)))
                test.assertEqual(tuple(rows), tuple(range(start, start+bars*60, 60)), (symbol, target))
                raw[symbol][target] = rows
                checksum.update(symbol.encode())
                checksum.update(target.encode())
                checksum.update(repr(tuple(tuple(row) for row in rows.values())).encode())
        phases['load_seconds'] = time.perf_counter()-load_tick
        market_hash = checksum.hexdigest()
        market_reference = reference_dir/'search_market.json'
        market_manifest = dict(sha256=market_hash, symbols=list(symbols), start=start, bars=bars,
                               precisions={s: {k: market.markets[s][k] for k in ('price','quantity','quote')} for s in symbols})
        test.assertEqual(json.loads(market_reference.read_text(encoding='utf-8')), market_manifest,
                         'Public market input differs from the permanent search baseline')
        metadata = _decodeInferenceData(model_path.read_bytes(), MODEL_CODE)
        model = create_research_inference_model(metadata, device='cuda', precision=32)
        from unittest import mock
        forward = type(model).forward
        @wraps(forward)
        def counted(instance, *args, **kwargs):
            if instance is model:
                inputs = args[0] if args else kwargs['inputData']
                forward_calls.append(int(inputs.shape[0]))
            return forward(instance, *args, **kwargs)
        # An instance-level forward override would disable the production
        # model-cache safety check. Count calls without changing instance metadata.
        test.assertTrue(MarketAnalysisBuilder.model_cache_safe(model))
        inference_patch = mock.patch.object(type(model), 'forward', counted)
        inference_patch.start()
        test.assertTrue(MarketAnalysisBuilder.model_cache_safe(model))
        free_bytes = int(torch.cuda.mem_get_info()[0])
        prep_tick = time.perf_counter()
        finite_cells = torch.zeros(len(features), device='cuda', dtype=torch.int64)
        class BoundMarket:
            # The existing score policy uses adjacent rows. Retain exactly one
            # raw feature row for its delta, independently of trading overlap.
            shape, device = (len(symbols),bars,4), torch.device('cuda')
            workspace_bytes = free_bytes//2
            def __init__(self):
                self.symbols = symbols
            def _resolve(self,parameters):
                return ({s:binding.resolve(parameters[s]) for s in symbols},
                        {s:binding.bind(parameters[s]) for s in symbols}, {})
            def group_key(self,parameters):
                return dependency_group_key(self._resolve(parameters),models={MODEL_CODE:model})
            def iter_chunks(self, parameters, *, chunk_bars, should_stop=None):
                iterator = self.iter_group_chunks((parameters,),chunk_bars=chunk_bars,should_stop=should_stop)
                try:
                    for prepared in iterator:
                        yield prepared[0]
                finally:
                    iterator.close()
            def iter_group_chunks(self,parameter_groups, *, chunk_bars,should_stop=None):
                iterator = iter_score_group_chunks(raw,market_manifest['precisions'],
                    tuple(self._resolve(parameters) for parameters in parameter_groups),
                    models={MODEL_CODE:model},registry=None, precision=32,engine_precision=32,
                    device=self.device,max_bytes=free_bytes,chunk_bars=chunk_bars,should_stop=should_stop)
                previous = [None]*len(parameter_groups)
                try:
                    while True:
                        stage = time.perf_counter()
                        try:
                            prepared_group = next(iterator)
                        except StopIteration:
                            break
                        phases['analysis_seconds'] += time.perf_counter()-stage
                        for index,prepared in enumerate(prepared_group):
                            values = prepared.features
                            finite_cells.add_(torch.isfinite(values).sum(dim=(0,1)))
                            stage = time.perf_counter()
                            joined = values if previous[index] is None else torch.cat((previous[index],values),dim=1)
                            output = _commodity_policy(joined)
                            prepared.features = output if previous[index] is None else output[:,1:].contiguous()
                            previous[index] = values[:,-1:].clone()
                            phases['adapter_seconds'] += time.perf_counter()-stage
                            del values,joined,output
                        yield prepared_group
                        prepared_group = prepared = None
                finally:
                    iterator.close()
        builder = BoundMarket()
        torch.cuda.synchronize()
        phases['prepare_seconds'] = time.perf_counter()-prep_tick
        candidates = torch.tensor(candidates_host, device='cuda', dtype=torch.float64)
        class ObservedSimulator:
            def evaluate(self, *args, **kwargs):
                stage = time.perf_counter()
                result = GPUSimulator().evaluate(*args, **kwargs)
                phases['simulation_seconds'] += time.perf_counter()-stage
                if not kwargs.get('return_continuation', False):
                    final_stats.append((args[2].detach().cpu().numpy().copy(),
                                        result.stats.detach().cpu().numpy().copy()))
                return result
        configs = [SymbolConfig(isolated=True, leverage=1, allocation_ratio=1/len(symbols),
            price_precision=market.markets[s]['price'], quantity_precision=market.markets[s]['quantity'],
            quote_precision=market.markets[s]['quote']) for s in symbols]
        objective = SimulationObjective(space, None, configs, strategy_parameters=('scale',),
            market_stream=builder, strategy=target_strategy(), scoring=ScoreConfig(),
            initial_balance=100000., memory_limit_bytes=free_bytes, plan_callback=lambda plan: plans.append(dataclasses.asdict(plan)),
            record_metrics=True, engine_precision=32, analysis_precision=32,
            strategy_parameter_precision=32, inference_precision=32, simulator=ObservedSimulator(),
            chunk_bars=chunk_days*1440, buffer_count=buffer_count)
        with _Measurements() as measurements:
            scores = objective(candidates).detach().cpu().numpy().copy()
        torch.cuda.synchronize()
        test.assertGreater(len(forward_calls), 0, 'NNA must execute the saved model, not synthetic scores')
        test.assertTrue(np.isfinite(scores).all())
        feature_finite = finite_cells.cpu().tolist()
        test.assertTrue(all(sum(feature_finite[i] for i in positions)>0 for positions in columns.values()),feature_finite)
        analysis_indices = [i for i, spec in enumerate(space.specs) if spec.kind == 'analysis']
        indices = {}
        for index, row in enumerate(candidates_host[:, analysis_indices]):
            indices.setdefault(tuple(row), []).append(index)
        test.assertEqual(len(indices), groups)
        test.assertEqual(len(final_stats), groups)
        stats = np.empty((count, len(STAT_FIELDS)), dtype=np.float64)
        remaining = list(indices.values())
        scale_index = next(i for i,spec in enumerate(specs) if spec.name=='scale')
        for strategy_batch, values in final_stats:
            matches = [selection for selection in remaining if np.array_equal(
                candidates_host[selection,scale_index].astype(strategy_batch.dtype),strategy_batch[:,0])]
            test.assertEqual(len(matches),1,'Final group stats must map uniquely to original candidate rows')
            selection = matches[0]
            remaining.remove(selection)
            test.assertEqual(len(selection), len(values))
            stats[selection] = values
        test.assertFalse(remaining)
        order = np.argsort(-scores, kind='stable')
        ranks = np.empty(count, dtype=np.int64)
        ranks[order] = np.arange(count)
        trades = stats[:, STAT_FIELDS.index('trade_count')]
        balances = stats[:, STAT_FIELDS.index('wallet_balance')]
        test.assertTrue(np.any(trades>0), 'Zero-trade agreement does not validate execution')
        with (output_dir/(prefix+'.npz')).open('xb') as output:
            np.savez(output, scores=scores, order=order, ranks=ranks, trades=trades, balances=balances,
                     stats=stats, candidate_indices=np.arange(count), inference_batch_rows=np.asarray(forward_calls, dtype=np.int64))
        comparisons = {}
        baseline_path = reference_dir/'search_baseline.npz'
        if record_baseline:
            with (output_dir/(prefix+'.npz')).open('rb') as source, baseline_path.open('xb') as target:
                shutil.copyfileobj(source, target)
            with (reference_dir/'search_baseline.json').open('x', encoding='utf-8') as target:
                json.dump(dict(sha256=_digest(baseline_path), conditions_sha256=_digest(conditions_path),
                    inference_calls=len(forward_calls)), target, indent=2, allow_nan=False)
        if baseline_path.exists():
            baseline_metadata = json.loads((reference_dir/'search_baseline.json').read_text(encoding='utf-8'))
            test.assertEqual(_digest(baseline_path), baseline_metadata['sha256'], 'Saved baseline file is damaged')
            test.assertEqual(_digest(conditions_path), baseline_metadata['conditions_sha256'])
            reference_inference_calls = baseline_metadata['inference_calls']
            with np.load(baseline_path, allow_pickle=False) as reference:
                for name, actual in (('scores', scores), ('order', order), ('ranks', ranks), ('trades', trades), ('balances', balances), ('stats', stats)):
                    expected = reference[name]
                    test.assertEqual(actual.shape,expected.shape,'Saved search '+name+' shape changed')
                    equal = (actual==expected) | (np.isnan(actual) & np.isnan(expected))
                    mismatch = np.flatnonzero(~equal.ravel())
                    first = int(mismatch[0]) if len(mismatch) else None
                    actual,expected = actual.ravel(),expected.ravel()
                    finite = np.isfinite(actual) & np.isfinite(expected)
                    nonzero = finite & (expected != 0)
                    relative = np.abs((actual[nonzero]-expected[nonzero])/expected[nonzero])*100
                    comparisons[name] = dict(changed=int(len(mismatch)), first_index=int(mismatch[0]) if len(mismatch) else None,
                        first_reference=float(expected[first]) if first is not None else None,
                        first_actual=float(actual[first]) if first is not None else None,
                        max_absolute_delta=float(np.max(np.abs(actual[finite]-expected[finite]))) if finite.any() else None,
                        max_relative_error_percent=float(relative.max()) if len(relative) else None,
                        zero_reference_changed=int(np.count_nonzero((expected==0) & (actual!=expected))))
            comparison_reused = not record_baseline
        else:
            raise FileNotFoundError('Preserved search baseline disappeared during execution')
        if record_baseline:
            comparisons = {}
            reference_inference_calls = None
        original_comparison = None
        if os.environ.get('ATM_GPU_REGRESSION_BASELINE'):
            original_dir = Path(__file__).resolve().parent/'result_gpu_regression'/'search'
            original_path = original_dir/'search_baseline.npz'
            original_metadata = json.loads((original_dir/'search_baseline.json').read_text(encoding='utf-8'))
            original_hash = _digest(original_path)
            test.assertEqual(original_hash,original_metadata['sha256'],'Original preserved search baseline is damaged')
            test.assertEqual(_digest(original_dir/'search_conditions.json'),original_metadata['conditions_sha256'])
            test.assertEqual(_digest(original_dir/'search_candidates.npy'),_digest(candidate_path))
            with np.load(original_path,allow_pickle=False) as old:
                original_comparison=dict(sha256=original_hash,path=str(original_path),
                    best_index_before=int(old['order'][0]),best_index_after=int(order[0]),
                    best_score_before=float(old['scores'][old['order'][0]]),best_score_after=float(scores[order[0]]),
                    ranks_changed=int(np.count_nonzero(ranks!=old['ranks'])),
                    max_rank_delta=int(np.max(np.abs(ranks-old['ranks']))),
                    trades_changed=int(np.count_nonzero(trades!=old['trades'])),
                    trade_count_delta=float(np.sum(trades-old['trades'])))
        memory.sample()
        peak_allocated, peak_reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
        elapsed = time.perf_counter()-tick
        result = dict(seconds=elapsed, kips=count*len(symbols)*(bars-1)/elapsed/1000,
            kips_denominator='52000 candidates x 10 symbols x 10079 time transitions / seconds / 1000',
            peak_rss_mib=memory.rss/2**20, peak_private_mib=memory.private/2**20,
            private_memory_kind=memory.private_kind, initial_rss_mib=memory.initial_rss/2**20,
            initial_private_mib=memory.initial_private/2**20, peak_vram_mib=peak_allocated/2**20,
            peak_vram_reserved_mib=peak_reserved/2**20, initial_vram_mib=initial_vram/2**20,
            peak_vram_delta_mib=(peak_allocated-initial_vram)/2**20, candidates=count, groups=groups,
            symbols=list(symbols), bars=bars, chunk_days=chunk_days, chunk_bars_actual=objective.chunkBars,
            analysis_storage='production StreamingMarketAnalysis; per-group recurrence and one policy bridge row',
            buffer_count=buffer_count, buffer_diagnostics=objective.last_stream_diagnostics,
            model_sha256=model_hash, candidate_sha256=_digest(candidate_path), market_sha256=market_hash,
            inference_calls=len(forward_calls), inference_rows=sum(forward_calls),
            reference_inference_calls=reference_inference_calls, inference_call_delta=None if reference_inference_calls is None else len(forward_calls)-reference_inference_calls,
            baseline_created=record_baseline, original_baseline_comparison=original_comparison,
            inference_cache_hits=None, inference_cache_misses=None,
            trades=int(trades[order[0]]), balance=float(balances[order[0]]), best_score=float(scores[order[0]]),
            best_index=int(order[0]), no_trade_candidate_fraction=float(np.mean(trades==0)),
            trade_count_distribution=dict(min=int(trades.min()), median=float(np.median(trades)), max=int(trades.max())),
            trade_unit='engine fill count; round trips and per-symbol trade histories are not available from optimization stats',
            metrics=str(output_dir/(prefix+'.npz')), conditions=str(conditions_path), version=version,
            phases=phases, plans=plans, reference_reused=comparison_reused, comparisons=comparisons,
            timing_scope='public rows load through raw result persistence; model/candidate fixture validation before timer',
            limitations=['Production score-group provider shares inference only when declared dependencies match; no cross-session inference cache is retained.',
                         'Buffer diagnostics count submissions; optional event waits are in buffer_timings.json and busy-kernel intersection is restricted to the separate short CUPTI calibration.',
                         'Stage times are overlapping host-call spans, including possible blocking; they are not additive GPU execution times.',
                         'First-call compilation is included; no warmup or optimizer refinement run.',
                         'Memory sampling interval 50 ms; Private uses USS where platform private bytes are unavailable.'])
        observed = measurements.result()
        observed.pop('initial_rss_mib',None)
        observed.pop('initial_private_mib',None)
        observed['peak_rss_mib'] = max(observed['peak_rss_mib'],memory.rss/2**20)
        observed['peak_private_mib'] = max(observed['peak_private_mib'] or 0,memory.private/2**20)
        result.update(observed, status='complete' if all(value['changed']==0 for value in comparisons.values()) else 'failed',
            module_measurements={code:dict(requests=measurements.module_requests[code],
                independent_jobs_per_launch=dict(measurements.module_kernel_jobs[code]),
                independent_jobs_per_scheduler_call=dict(measurements.grouped_launches[code]),
                kernel_calls=measurements.module_kernels[code] if code!='NNA' else None,
                observed_finite_cells=sum(feature_finite[i] for i in positions)) for code,positions in columns.items()})
        _json(output_dir/(prefix+'.json'), result)
        test.assertTrue(all(value['changed']==0 for value in comparisons.values()), comparisons)
        return result
    except BaseException as error:
        failure = dict(status='failed',error_type=type(error).__name__, error=str(error),
            seconds=time.perf_counter()-tick, inference_calls=len(forward_calls), version=version,
            phases=phases, plans=plans, buffer_count=buffer_count,
            buffer_diagnostics=getattr(objective,'last_stream_diagnostics',None),
            peak_rss_mib=memory.rss/2**20, peak_private_mib=memory.private/2**20,
            peak_vram_mib=torch.cuda.max_memory_allocated()/2**20,
            peak_vram_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        if measurements is not None:
            failure.update(measurements.result())
        _json(output_dir/(prefix+'_failed.json'), failure)
        raise
    finally:
        if inference_patch is not None:
            inference_patch.stop()
        memory.finish()
        if context is not None:
            context.clear()
