"""Opt-in Research replay. Run with tests/run_tests.py test_gpu_regression.

Use ATM_GPU_REGRESSION_RESUME=<run directory name> only after interruption.
All files under result_gpu_regression are local measurements and are retained.
"""
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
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


def _directory(name):
    if not re.fullmatch(r'[0-9]{8}T[0-9]{12}Z', name):
        raise ValueError('Invalid run identifier')
    return ROOT/'runs'/name


def _worker(test, phase, output):
    with Market(DEFAULT_ARCHIVE) as market:
        if phase.startswith('search'):
            from test_optimizer_scale import run_regression_search
            reference = ROOT/'search'
            reference.mkdir(exist_ok=True)
            return run_regression_search(test, market, output, reference, int(phase[-1]))
        from gpu_regression_simulation import run_regression_simulation
        refs = ROOT/'references'
        refs.mkdir(exist_ok=True)
        bundles = list(refs.glob('*/simulation_reference.json'))
        if len(bundles) > 1:
            raise ValueError('More than one published CPU baseline')
        if bundles:
            reference = bundles[0].parent
        else:
            test.assertEqual(phase, 'cpu', 'Missing CPU baseline')
            reference = refs/_now()
            reference.mkdir()
        mode, days = ('CPU', 30) if phase == 'cpu' else ('GPU64', int(phase[-1]))
        return run_regression_simulation(test, market, output, reference, mode, days)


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
            candidates=52000, repeats=1, warmup_runs=0, phases=list(PHASES))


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
    for phase in PHASES[1:]:
        row = results[phase]
        trades = row['trades']
        values = {key:row[key] for key in columns}
        values['trades'] = trades['records'] if isinstance(trades,dict) else trades
        values['balance'] = row['balance'] if phase.startswith('search') else row['ending_balance']
        print(phase, *(f'{v:.4f}' for v in values.values()), sep=' | ', flush=True)
        summary[phase] = dict(values=values, reference_reused=row.get('reference_reused'),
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
        summary[a+'_vs_'+b] = {key:_delta(value,summary[b]['values'][key])
            for key,value in summary[a]['values'].items()}
    baseline = ROOT/'baseline.json'
    if baseline.exists():
        original = _read(baseline)
        for phase in PHASES[2:]:
            summary[phase]['vs_first_run'] = {key:_delta(value,original[phase]['values'][key])
                for key,value in summary[phase]['values'].items()}
    else:
        _write(baseline,dict(summary,run_id=run.name))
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
        for phase in PHASES:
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
                if phase == 'search7':
                    break
        test.assertEqual(conditions,_inventory(),'Inputs or sources changed during replay')
        if set(results) == set(PHASES):
            _report(run,results,failures)
        test.assertFalse(failures, 'Incomplete comparison: '+', '.join(failures))


class GPURegressionTests(unittest.TestCase):
    def test_regression(self):
        phase = os.environ.get('ATM_GPU_REGRESSION_WORKER')
        if not phase:
            return _run(self)
        self.assertIn(phase, PHASES[1:])
        run = _directory(os.environ['ATM_GPU_REGRESSION_RUN'])
        output = run/phase/_now()
        output.mkdir(parents=True)
        print('OUTPUT', output, flush=True)
        result = _worker(self, phase, output)
        _publish(output, result)
