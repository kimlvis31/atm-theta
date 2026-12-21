"""Opt-in Research replay. Run with tests/run_tests.py test_gpu_regression.

Use ATM_GPU_REGRESSION_RESUME=<run directory name> only after interruption.
ATM_GPU_BUFFER_COUNT=1|2 selects the production buffer mode (default 1).
ATM_GPU_REGRESSION_PHASES=gpu1,gpu7,search7,search1 selects individual phases.
ATM_GPU_BUFFER_TIMING_CALIBRATION=confirm enables the separate short timing case.
ATM_GPU_KERNEL_PROFILE=confirm additionally enables its in-memory CUPTI trace.
ATM_GPU_BUFFER_TIMINGS=confirm adds only asynchronous wait events to workers;
leave unset for the unchanged primary wall-time/memory measurements.
ATM_GPU_REAL_TRANSITION_CALIBRATION=confirm samples one real two-buffer
transition each for gpu1/search1, in separate calibration processes.
ATM_GPU_REAL_TRANSITION_PHASES=gpu1,search1 selects those samples.
ATM_GPU_REAL_CUPTI_CPU_SCOPES=confirm optionally adds CPU scope correlation;
CUDA-only activity is the default and raw traces never leave memory.
All files under result_gpu_regression are local measurements and are retained.
"""
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import unittest

from gpu_regression_market import DEFAULT_ARCHIVE, Market


ROOT = DEFAULT_ARCHIVE.parent
PROJECT = ROOT.parents[2]
MODEL = PROJECT/'sys/data/common/neural-networks/ATM_PAPER_FIXTURE_MLP_INTERVAL_CPU.safetensors'
PHASES = ('checks', 'cpu', 'gpu1', 'gpu7', 'search7', 'search1')
CASES = (
    'test_gpu_indicator_batch.IndicatorBatchPerformanceTests.test_distinct_sma_jobs_for_strategy_and_model',
    'test_gpu_indicator_batch.IndicatorBatchPerformanceTests.test_ragged_jobs_previews_and_state',
    'test_gpu_analysis.GPUStreamingAnalysisTests.test_all_indicator_recurrences_keep_exact_chunk_boundary_state',
    'test_gpu_analysis.CausalMixedNNATests.testMixedTimeframeWindowsIncludeCurrentBarWithoutFutureRows',
    'test_gpu_jobs_market.MarketAnalysisFullCoverageTests.test_all_17_analysis_fp16_request_floor_fp32_and_fp64_match_legacy_cache_and_search',
    'test_gpu_jobs_market.NNAHigherWindowVectorizationTests.test_future_rows_do_not_change_earlier_forming_windows',
    'test_gpu_simulation.GPUSimulationTests.test_ten_symbol_partial_limit_ledger_matches_every_chunk_boundary',
)


def _digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def _write(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _now():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')


def _buffer_count():
    value = os.environ.get('ATM_GPU_BUFFER_COUNT', '1')
    if value not in ('1', '2'):
        raise ValueError('ATM_GPU_BUFFER_COUNT must be 1 or 2')
    return int(value)


def _phases():
    selected = os.environ.get('ATM_GPU_REGRESSION_PHASES')
    phases = PHASES if selected is None else tuple(selected.split(','))
    if not phases or len(set(phases)) != len(phases) or any(p not in PHASES for p in phases):
        raise ValueError('ATM_GPU_REGRESSION_PHASES must select distinct known phases')
    return phases


def _directory(name):
    if not re.fullmatch(r'[0-9]{8}T[0-9]{12}Z', name):
        raise ValueError('Invalid run identifier')
    return ROOT/'runs'/name


def _worker(test, phase, output):
    baseline = os.environ.get('ATM_GPU_REGRESSION_BASELINE')
    if baseline is not None and not re.fullmatch(r'[a-z][a-z0-9_]{0,63}', baseline):
        raise ValueError('Invalid ATM_GPU_REGRESSION_BASELINE version')
    baseline_root = ROOT/'baselines'/baseline if baseline else ROOT
    with Market(DEFAULT_ARCHIVE) as market:
        if phase.startswith('search'):
            from test_optimizer_scale import run_regression_search
            reference = baseline_root/'search'
            reference.mkdir(parents=True, exist_ok=True)
            if baseline:
                for name in ('search_candidates.npy', 'search_conditions.json', 'search_market.json'):
                    source, target = ROOT/'search'/name, reference/name
                    if not target.exists():
                        with source.open('rb') as src, target.open('xb') as dst:
                            shutil.copyfileobj(src, dst)
                    if _digest(source) != _digest(target):
                        raise ValueError('Versioned search fixture differs: '+name)
                models = reference/'models'
                models.mkdir(exist_ok=True)
                for source in (ROOT/'search'/'models').glob('*.safetensors'):
                    target = models/source.name
                    if not target.exists():
                        with source.open('rb') as src, target.open('xb') as dst:
                            shutil.copyfileobj(src, dst)
                    if _digest(source) != _digest(target):
                        raise ValueError('Versioned search model differs')
            return run_regression_search(test, market, output, reference, int(phase[-1]),
                                         buffer_count=_buffer_count())
        from gpu_regression_simulation import run_regression_simulation
        refs = baseline_root/'references'
        refs.mkdir(parents=True, exist_ok=True)
        if baseline:
            reference = refs/'cpu'
            reference.mkdir(exist_ok=True)
            mode, days = ('CPU', 30) if phase == 'cpu' else ('GPU64', int(phase[-1]))
            return run_regression_simulation(test, market, output, reference, mode, days,
                buffer_count=_buffer_count(), allow_record=phase == 'cpu')
        bundles = list(refs.glob('*/simulation_reference.json'))
        if len(bundles) > 1:
            raise ValueError('More than one published CPU baseline')
        if bundles:
            reference = bundles[0].parent
        else:
            raise FileNotFoundError('Missing preserved CPU baseline; regression never regenerates it')
        mode, days = ('CPU', 30) if phase == 'cpu' else ('GPU64', int(phase[-1]))
        return run_regression_simulation(test, market, output, reference, mode, days,
                                         buffer_count=_buffer_count())


def _inventory():
    def command(*args):
        return subprocess.check_output(args, cwd=PROJECT, text=True).strip()

    source = hashlib.sha256()
    for name in ('src/common', 'src/research/core', 'sys/data/common/market-analysis',
                 'sys/data/common/tef_function_models', 'sys/data/common/trading_strategies',
                 'tests/research', 'tests/run_tests.py'):
        root = PROJECT/name
        for path in sorted(root.rglob('*')) if root.is_dir() else (root,):
            if path.suffix in ('.py', '.cu', '.cuh', '.cpp') and not any(
                    part.startswith('result_') for part in path.relative_to(PROJECT).parts):
                source.update(str(path.relative_to(PROJECT)).encode())
                source.update(_digest(path).encode())
    with Market(DEFAULT_ARCHIVE) as market:
        return dict(commit=command('git','rev-parse','HEAD'), source=source.hexdigest(),
            gpu=command('nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'),
            python=sys.version, packages={p:importlib.metadata.version(p) for p in ('torch','numpy','psutil','safetensors')},
            model=_digest(MODEL), market=market.archive_id, symbols=list(market.markets),
            start=market.start, history=market.history_start, bars=market.bars, search_bars=10080,
            candidates=52000, repeats=1, warmup_runs=0, phases=list(_phases()),
            baseline=os.environ.get('ATM_GPU_REGRESSION_BASELINE'),
            buffer_count=_buffer_count(),buffer_wait_timings=os.environ.get('ATM_GPU_BUFFER_TIMINGS')=='confirm')


def _execute(args, log, env):
    with log.open('x', encoding='utf-8') as stream:
        process = subprocess.run([sys.executable, '-B', '-u', 'tests/run_tests.py', *args],
            env=env, cwd=PROJECT, stdout=stream, stderr=subprocess.STDOUT)
    text = log.read_text(encoding='utf-8', errors='replace')
    if process.returncode or not text.rstrip().endswith('\nOK') or 'Ran 0 tests' in text:
        raise AssertionError(f'Failed or skipped test. See {log}\n{text[-1200:]}')


def _checks(run, env):
    output = run/'checks'/_now()
    output.mkdir(parents=True)
    modules = list(dict.fromkeys(case.split('.')[0] for case in CASES))
    cases = [part for case in CASES for part in ('--case',case)]
    _execute(modules+cases, output/'short.log', env)
    reference = ROOT/'causality'
    reference.mkdir(exist_ok=True)
    causal_modules = ['test_gpu_regression_causality','test_gpu_regression_boundaries']
    _execute(causal_modules, output/'causality.log',
             dict(env, ATM_GPU_CAUSALITY_REFERENCE=str(reference)))
    with Market(DEFAULT_ARCHIVE) as market:
        verified = market.verify()
    result = dict(market=verified, short=list(CASES), causality=causal_modules,
                  availability='Archive has no exchange publication or local receipt timestamps')
    _publish(output, result)


def _publish(output, result):
    _write(output/'result.json', result)
    files = {str(p.relative_to(output)):_digest(p) for p in output.rglob('*') if p.is_file()}
    _write(output.parent/'complete.json', dict(directory=output.name, files=files))


def _read_result(path):
    record = _read(path/'complete.json')
    output = path/record['directory']
    if output.resolve().parent != path.resolve() or 'result.json' not in record['files']:
        raise ValueError('Invalid result manifest')
    for name, expected in record['files'].items():
        file = output/name
        if not file.resolve().is_relative_to(output.resolve()) or _digest(file) != expected:
            raise ValueError('Incomplete or altered output: '+str(file))
    return _read(output/'result.json')


def _delta(current, base):
    return dict(absolute=current-base, percent=None if not base else (current-base)/abs(base)*100)


def _report(run, results, failures):
    columns = ('seconds','kips','peak_rss_mib','peak_private_mib','peak_vram_mib')
    print('phase | seconds | KIPS | RSS MiB | private MiB | VRAM MiB | records/fills | balance')
    summary = dict(failed_phases=list(failures))
    for phase in (p for p in PHASES[1:] if p in results):
        row = results[phase]
        trades = row['trades']
        values = {key:row[key] for key in columns}
        values['trades'] = trades['records'] if isinstance(trades,dict) else trades
        values['balance'] = row['balance'] if phase.startswith('search') else row['ending_balance']
        print(phase, *(f'{v:.4f}' for v in values.values()), sep=' | ', flush=True)
        summary[phase] = dict(values=values, reference_reused=row.get('reference_reused'),
            buffer_diagnostics=row.get('buffer_diagnostics'),
            inference_calls=row.get('inference_calls',sum(count for name,count in row.get('calls',{}).items()
                if name.startswith('nna.forward.'))))
        if phase.startswith('search'):
            summary[phase].update(best_index=row['best_index'], rank_comparison=row['comparisons'].get('ranks'),
                no_trade_percent=100*row['no_trade_candidate_fraction'])
        else:
            summary[phase].update(round_trips=trades['completed_round_trips'],
                verified=trades['round_trip_reconstruction_verified'], symbols=trades['symbols_with_completed_round_trips'])
            if phase.startswith('gpu'):
                report = row['analysis']
                summary[phase].update(first_exact_difference=report['first_exact'],
                    mismatch_percent=100*report['exact_mismatches']/report['checked_cells'],
                    outside_tolerance=report['outside_tolerance'], saved_result_exact=row['result_comparison']['exact'])
    for a,b in (('gpu1','cpu'),('gpu7','cpu'),('gpu1','gpu7'),('search1','search7')):
        if a not in summary or b not in summary:
            continue
        summary[a+'_vs_'+b] = {key:_delta(value,summary[b]['values'][key])
            for key,value in summary[a]['values'].items()}
    baseline = ROOT/'baseline.json'
    if baseline.exists():
        original = _read(baseline)
        for phase in PHASES[2:]:
            if phase not in summary or phase not in original:
                continue
            summary[phase]['vs_first_run'] = {key:_delta(value,original[phase]['values'][key])
                for key,value in summary[phase]['values'].items()}
    _write(run/(_now()+'_comparison_failed.json' if failures else 'summary.json'),summary)


def _run(test):
    import fcntl
    with DEFAULT_ARCHIVE.open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        resume = os.environ.get('ATM_GPU_REGRESSION_RESUME')
        run = _directory(resume or _now())
        print('RUN', run, flush=True)
        conditions = _inventory()
        if resume:
            test.assertEqual(_read(run/'conditions.json'),conditions,'Run conditions changed')
            test.assertFalse((run/'summary.json').exists(),'Completed run. Start a new comparison.')
        else:
            run.mkdir(parents=True)
            _write(run/'conditions.json',conditions)
        env = dict(os.environ, ATM_GPU_REGRESSION_RUN=run.name, PYTHONHASHSEED='0')
        results, failures = {}, {}
        phases = _phases()
        for phase in phases:
            folder = run/phase
            folder.mkdir(exist_ok=True)
            started = time.perf_counter()
            if (folder/'complete.json').exists():
                results[phase] = _read_result(folder)
                print(phase,'verified existing result',flush=True)
                continue
            print(phase,'starting',flush=True)
            try:
                if phase == 'checks':
                    _checks(run,env)
                else:
                    _execute(['test_gpu_regression'],folder/(_now()+'.log'),
                             dict(env,ATM_GPU_REGRESSION_WORKER=phase))
                results[phase] = _read_result(folder)
                print(phase,'complete',round(time.perf_counter()-started,2),'s',flush=True)
            except Exception as error:
                _write(folder/(_now()+'_failure.json'),dict(phase=phase,error=str(error)))
                if phase in ('checks','cpu'):
                    raise
                print(phase,'failed',str(error)[-600:],flush=True)
                failures[phase] = str(error)
                # Preserve complete measurements even when exact parity fails.
                # Never mark these phases complete or skip them on resume.
                if phase.startswith('gpu'):
                    latest = max(p for p in folder.iterdir() if p.is_dir())
                    if (latest/'measurement.json').exists():
                        record = _read(latest/'measurement.json')
                        if ('result_comparison' in record and record.get('analysis',{}).get('checked_cells')
                                == conditions['bars']*len(conditions['symbols'])*74):
                            results[phase] = record
                if phase.startswith('search'):
                    latest = max((p for p in folder.iterdir() if p.is_dir()), default=None)
                    if latest is not None:
                        path = latest/('search_'+phase[-1]+'d.json')
                        if path.exists():
                            results[phase] = _read(path)
        test.assertEqual(conditions,_inventory(),'Inputs or sources changed during replay')
        if set(results) == set(phases):
            _report(run,results,failures)
        test.assertFalse(failures, 'Incomplete comparison: '+', '.join(failures))


class GPURegressionTests(unittest.TestCase):
    def _buffer_timing_calibration(self):
        from gpu_regression_simulation import BufferTimingCalibration
        cases = (
            'test_simulation_paths.GPUSimulationBufferTests.test_mixed_symbols_two_buffers_match_single_with_one_minute_residual',
            'test_parameter_optimizer.CudaParameterOptimizerTests.test_streamed_objective_bounds_before_iteration_and_keeps_group_winner_metrics',
        )
        output = ROOT/'calibrations'/(_now()+'.json')
        output.parent.mkdir(parents=True,exist_ok=True)
        records = []
        for case in cases:
            result = unittest.TestResult()
            calibration = BufferTimingCalibration(profile=os.environ.get('ATM_GPU_KERNEL_PROFILE')=='confirm')
            context_error = None
            try:
                with calibration:
                    unittest.defaultTestLoader.loadTestsFromName(case).run(result)
            except Exception as error:
                context_error = type(error).__name__+': '+str(error)
            finally:
                records.append(dict(case=case,tests_run=result.testsRun,
                    failures=[dict(test=str(test),trace=trace) for test,trace in result.failures],
                    errors=[dict(test=str(test),trace=trace) for test,trace in result.errors],
                    skipped=[dict(test=str(test),reason=reason) for test,reason in result.skipped],
                    context_error=context_error,timing=getattr(calibration,'report',None)))
            if context_error:
                break
        _write(output,dict(calibration_only=True,primary_measurement_comparable=False,cases=records))
        print('BUFFER_TIMING_CALIBRATION',output,flush=True)
        for record in records:
            print(json.dumps(record,allow_nan=False),flush=True)
            self.assertEqual(record['tests_run'],1)
            self.assertFalse(record['failures'] or record['errors'] or record['skipped'] or record['context_error'],record)

    def _real_transition_kernel_calibration(self):
        from gpu_regression_simulation import (RealTransitionKernelCalibration,
            RealTransitionSampleComplete,RealTransitionUnavailable)
        from unittest import mock
        phase = os.environ.get('ATM_GPU_REAL_TRANSITION_WORKER')
        if phase is None:
            phases = tuple(os.environ.get('ATM_GPU_REAL_TRANSITION_PHASES','gpu1,search1').split(','))
            self.assertTrue(phases)
            self.assertEqual(len(set(phases)),len(phases))
            self.assertTrue(all(item in ('gpu1','search1') for item in phases))
            run = ROOT/'calibrations'/_now()
            run.mkdir(parents=True)
            records = {}
            for item in phases:
                output = run/item
                output.mkdir()
                error = None
                try:
                    _execute(['test_gpu_regression'],output/'worker.log',dict(os.environ,
                        ATM_GPU_REAL_TRANSITION_WORKER=item,ATM_GPU_REAL_TRANSITION_RUN=run.name))
                except Exception as failure:
                    error = str(failure)
                path = output/'transition.json'
                records[item] = dict(worker_error=error,sample=_read(path) if path.exists() else None)
            _write(run/'summary.json',dict(calibration_only=True,performance_claim=False,samples=records))
            print('REAL_TRANSITION_CALIBRATION',run/'summary.json',flush=True)
            self.assertFalse(any(record['worker_error'] for record in records.values()),records)
            return
        self.assertIn(phase,('gpu1','search1'))
        run_name = os.environ['ATM_GPU_REAL_TRANSITION_RUN']
        _directory(run_name)  # Validate the identifier without using primary run directories.
        output = ROOT/'calibrations'/run_name/phase
        self.assertTrue(output.is_dir())
        calibration = RealTransitionKernelCalibration(phase,
            cpu_scopes=os.environ.get('ATM_GPU_REAL_CUPTI_CPU_SCOPES')=='confirm')
        error = None
        stopped = False
        try:
            with mock.patch.dict(os.environ,{'ATM_GPU_BUFFER_COUNT':'2'}),calibration:
                _worker(self,phase,output)
        except RealTransitionSampleComplete:
            stopped = True
        except RealTransitionUnavailable as failure:
            error = 'Unavailable: '+str(failure)
        except Exception as failure:
            error = type(failure).__name__+': '+str(failure)
        sample = dict(calibration_only=True,performance_claim=False,phase=phase,
            intentionally_stopped=stopped,error=error,
            observation=getattr(calibration,'report',None),
            warning='Partial calibration artifacts are deliberately incomplete and are never published as benchmark results')
        _write(output/'transition.json',sample)
        print(json.dumps(sample,allow_nan=False),flush=True)
        self.assertIsNone(error,sample)
        self.assertTrue(stopped and calibration.completed,sample)
        self.assertTrue(sample['observation']['kernel_overlap']['available'],sample)

    def test_regression(self):
        short = os.environ.get('ATM_GPU_BUFFER_TIMING_CALIBRATION')=='confirm'
        real = os.environ.get('ATM_GPU_REAL_TRANSITION_CALIBRATION')=='confirm'
        self.assertFalse(short and real,'Select exactly one calibration mode')
        if short:
            return self._buffer_timing_calibration()
        if real:
            return self._real_transition_kernel_calibration()
        phase = os.environ.get('ATM_GPU_REGRESSION_WORKER')
        if not phase:
            return _run(self)
        self.assertIn(phase, PHASES[1:])
        run = _directory(os.environ['ATM_GPU_REGRESSION_RUN'])
        output = run/phase/_now()
        output.mkdir(parents=True)
        print('OUTPUT', output, flush=True)
        if phase!='cpu' and os.environ.get('ATM_GPU_BUFFER_TIMINGS')=='confirm':
            from gpu_regression_simulation import BufferTimingCalibration
            timing = BufferTimingCalibration(calibration=False)
            try:
                with timing:
                    result = _worker(self, phase, output)
            finally:
                _write(output/'buffer_timings.json',getattr(timing,'report',dict(error='Timing setup failed')))
            result['buffer_timings'] = str(output/'buffer_timings.json')
        else:
            result = _worker(self, phase, output)
        _publish(output, result)
