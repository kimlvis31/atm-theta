"""Permanent, opt-in archived tick-change evidence. Never fetch or trade.

Run through tests/run_tests.py test_gpu_tick_comparison with exactly one of
ATM_TICKS_BASE=<safe-id> or ATM_TICKS_COMPARE=<baseline-id>. Files are created
exclusively under result_gpu_regression and never replaced. CPU uses original
generate calls on every minute; GPU uses unchanged StreamingAnalysis.prepare.
"""
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import statistics
import threading
import time
import traceback
import unittest

import numpy as np
import psutil
import torch

from gpu_regression_market import DEFAULT_ARCHIVE
from research.core.simulation.gpu.plugins import get_plugin
from research.core.simulation.gpu.strategy_registry import FeatureSpec
from research.core.simulation.gpu.streaming import StreamingAnalysis
from test_gpu_error_indicators import _comparison
from test_gpu_indicator_profile import settings
from test_optimizer_scale import _ARCHIVE, _START


CODES = ('MFI', 'DMIxADX', 'STS')
BARS = 10080


class _Memory:
    def __enter__(self):
        self.process = psutil.Process()
        self.start = self.peak = self.process.memory_info().rss
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()
        return self

    def sample(self):
        while not self.stop.wait(.01):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)


def _digest(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def _revision():
    """Read revision files only: the evidence runner never invokes git."""
    root = Path(__file__).resolve().parents[2]
    directory = root / '.git'
    if directory.is_file():
        content = directory.read_text().strip()
        if not content.startswith('gitdir: '):
            return dict(head=None)
        directory = (root / content[8:]).resolve()
    headfile = directory / 'HEAD'
    if not headfile.is_file():
        return dict(head=None)
    head = headfile.read_text().strip()
    commit = head
    if head.startswith('ref: '):
        ref = head[5:]
        commit = None
        candidates = [directory]
        common = directory / 'commondir'
        if common.is_file():
            candidates.append((directory / common.read_text().strip()).resolve())
        for candidate in candidates:
            loose = candidate / ref
            if loose.is_file():
                commit = loose.read_text().strip()
                break
            packed = candidate / 'packed-refs'
            if packed.is_file():
                for line in packed.read_text().splitlines():
                    if line.endswith(' ' + ref):
                        commit = line.split()[0]
    return dict(head=head, commit=commit, worktree_clean='not assessed',
                sources={code: {name: _digest(get_plugin(code).PATH/name)
                    for name in ('analysis.py', 'analysis.cu', 'simulation_parallel.cu', 'gpu.py')
                    if (get_plugin(code).PATH/name).is_file()} for code in CODES})


def _emit(event, **values):
    print(json.dumps(dict(event=event, **values), allow_nan=False), flush=True)


def _resident(test, code, parameters, symbols, raw, precisions, bits, reference):
    """Time the unchanged group dispatch on resident input, without history commits."""
    from research.core.simulation.gpu.analysis import _TABLE_COLUMNS
    from research.core.simulation.gpu.indicator_batch import advance_many
    from research.core.simulation.gpu.streaming import IndicatorContinuation
    requests = []
    for symbol in symbols:
        engine = IndicatorContinuation(code, parameters, precisions[symbol], precision=bits,
            device='cuda', max_bytes=512*1024**2, first_batch_bars=BARS)
        tables = {name: torch.as_tensor(np.asarray([row[:_TABLE_COLUMNS[name]]
            for row in raw[symbol][name].values()], dtype=np.float64), device='cuda')
            for name in engine.required}
        requests.append((engine, tables, False))
    samples = []
    for iteration in range(6):
        torch.cuda.synchronize()
        begin = time.perf_counter()
        outputs = advance_many(requests)
        torch.cuda.synchronize()
        if iteration:
            samples.append(time.perf_counter()-begin)
        if iteration in (0, 5):
            for i, result in enumerate(outputs):
                actual = torch.stack([result[f] for f in get_plugin(code).FIELDS], dim=1)
                test.assertTrue(np.array_equal(actual.cpu().numpy(),reference[i],equal_nan=True),
                                'Resident output differs from complete path: '+code+' '+symbols[i])
    median = statistics.median(samples)
    return dict(samples=samples, median_seconds=median, kips=len(symbols)*BARS/median/1000)


@unittest.skipUnless(os.environ.get('ATM_TICKS_BASE') or os.environ.get('ATM_TICKS_COMPARE'),
                     'Explicit archived tick baseline/comparison opt-in required')
class TickComparisonTests(unittest.TestCase):
    def test_archived_cpu_gpu_before_after(self):
        from test_optimizer_scale import PublicMarketReplayTests as _MarketCases
        base, compare = os.environ.get('ATM_TICKS_BASE'), os.environ.get('ATM_TICKS_COMPARE')
        self.assertNotEqual(bool(base), bool(compare), 'Choose exactly one baseline or comparison mode')
        identifier = base or compare
        self.assertRegex(identifier, r'^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$')
        self.assertTrue(torch.cuda.is_available(), 'CUDA required; no fallback')
        root = DEFAULT_ARCHIVE.parent
        self.assertTrue(root.is_dir(), 'Existing permanent result_gpu_regression directory required')
        baseline = root / ('ticks_' + identifier)
        stem = baseline if base else root / ('ticks_' + identifier + '_after_' +
            datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
        report_path, arrays_path = stem.with_suffix('.json'), stem.with_suffix('.npz')
        self.assertFalse(report_path.exists(), 'Refusing to overwrite report')
        self.assertFalse(arrays_path.exists(), 'Refusing to overwrite arrays')
        previous_report = previous = None
        if compare:
            previous_report = json.loads(baseline.with_suffix('.json').read_text(encoding='utf-8'))
            self.assertEqual(previous_report.get('status'), 'complete', 'Baseline must be complete')
            self.assertEqual(_digest(baseline.with_suffix('.npz')), previous_report['arrays_sha256'],
                             'Baseline array archive digest differs from its saved report')
            with np.load(baseline.with_suffix('.npz'), allow_pickle=False) as archive:
                previous = {key: archive[key] for key in ('cpu64', 'gpu64', 'gpu32')}
        arrays, record = {}, dict(status='running', baseline_id=identifier,
            mode='baseline' if base else 'candidate', created_utc=datetime.now(timezone.utc).isoformat(),
            timings={}, comparisons={}, limitations=[
                'CPU is one pass; GPU is warmed with 128 rows then measured three times.',
                'GPU prepare includes host preparation, upload, allocation and launches; it is not pure kernel time.',
                'Output download, archive load and report writing are excluded from prepare timing.',
                'Module runs are independent; total is their sum, not a packed all-module benchmark.',
                'Memory peaks are sampled RSS and PyTorch allocator VRAM; external driver allocations are excluded.',
                'No strategy, order, balance, ranking or trading engine is evaluated.'])
        started = time.perf_counter()
        failure = None
        try:
            tick = time.perf_counter()
            symbols, raw, precisions = _MarketCases()._markets()
            all_settings = settings()
            cases = {code: all_settings[code] for code in CODES}
            specs = tuple(FeatureSpec(code+'_'+field, 0, 'indicator', field, code,
                tuple(cases[code].items()), closed=True) for code in CODES for field in get_plugin(code).FIELDS)
            expected = tuple(range(_START, _START+BARS*60, 60))
            for tables in raw.values():
                for table in tables.values():
                    self.assertEqual(tuple(table), expected)
            fixture = dict(archive_sha256=_digest(_ARCHIVE), symbols=list(symbols), bars=BARS,
                start=_START, interval_seconds=60, precisions=precisions, settings=cases,
                fields=[spec.name for spec in specs])
            # Normalize tuples to JSON lists before comparing persisted metadata.
            fixture = json.loads(json.dumps(fixture))
            record.update(fixture=fixture, revision=_revision(), torch=str(torch.__version__),
                gpu=torch.cuda.get_device_name(), arrays_file=arrays_path.name,
                archive_load_seconds=time.perf_counter()-tick,
                input_sha256=hashlib.sha256(repr(raw).encode()).hexdigest())
            if compare:
                self.assertEqual(previous_report['fixture'], fixture, 'Baseline fixture/settings differ')
                self.assertEqual(previous_report['input_sha256'], record['input_sha256'])
            shape = (len(symbols), BARS, len(specs))
            arrays['cpu64'] = np.full(shape, np.nan)
            for code in CODES:
                module = importlib.import_module('data.common.market-analysis.'+get_plugin(code).PACKAGE+'.analysis')
                columns = [i for i, spec in enumerate(specs) if spec.analysis == code]
                fields = [specs[i].field for i in columns]
                generate_seconds = 0.
                tick = time.perf_counter()
                with _Memory() as memory:
                    for si, symbol in enumerate(symbols):
                        records = {}
                        tables = raw[symbol]
                        for bar, stamp in enumerate(expected):
                            begin = time.perf_counter()
                            keep = module.generate(intervalID=0, precisions=precisions[symbol], timestamp=stamp,
                                klines=tables['kline'], depths=tables['depth'], aggTrades=tables['aggTrade'],
                                metrics=tables['metric'], analysisResults=records, **cases[code])
                            generate_seconds += time.perf_counter()-begin
                            values = records[stamp]
                            arrays['cpu64'][si, bar, columns] = [np.nan if values[field] is None else values[field]
                                                               for field in fields]
                            if not isinstance(keep, (tuple, list)) or type(keep[0]) is not int or keep[0] < 1:
                                raise ValueError('Invalid CPU analysis-history retention contract: '+code)
                            while len(records) > keep[0]+1:
                                del records[next(iter(records))]
                        _emit('TICKS_CPU_PROGRESS', module=code, symbol=symbol)
                timing = dict(generate_seconds=generate_seconds, wall_seconds=time.perf_counter()-tick,
                    kips=len(symbols)*BARS/generate_seconds/1000,
                    rss_start_bytes=memory.start, sampled_peak_rss_bytes=memory.peak)
                record['timings']['cpu64_'+code] = timing
                _emit('TICKS_TIMING', device='cpu64', module=code, **timing)
            for bits in (64, 32):
                name = 'gpu'+str(bits)
                arrays[name] = np.full(shape, np.nan)
                for code in CODES:
                    columns = [i for i, spec in enumerate(specs) if spec.analysis == code]
                    selected = tuple(specs[i] for i in columns)
                    warm = {s: {target: {stamp: table[stamp] for stamp in expected[:128]}
                        for target, table in raw[s].items()} for s in symbols}
                    trials = []
                    for trial in range(4):
                        stream = StreamingAnalysis(precisions, dict.fromkeys(symbols, selected),
                            precision=bits, engine_precision=bits)
                        try:
                            torch.cuda.synchronize()
                            torch.cuda.reset_peak_memory_stats()
                            vram_start = torch.cuda.memory_allocated()
                            with _Memory() as memory:
                                begin = time.perf_counter()
                                result = stream.prepare(warm if trial == 0 else raw)
                                torch.cuda.synchronize()
                                seconds = time.perf_counter()-begin
                            self.assertEqual(stream.precision, bits)
                            if trial:
                                begin = time.perf_counter()
                                output = result.features.cpu().numpy().astype(np.float64)
                                download = time.perf_counter()-begin
                                self.assertEqual(output.shape, (len(symbols), BARS, len(columns)))
                                if trial == 1:
                                    arrays[name][:, :, columns] = output
                                else:
                                    self.assertTrue(np.array_equal(arrays[name][:, :, columns], output, equal_nan=True),
                                                    'Repeated GPU output changed: '+name+' '+code)
                                trials.append(dict(prepare_seconds=seconds, output_download_seconds=download,
                                    sampled_peak_rss_bytes=memory.peak, rss_start_bytes=memory.start,
                                    peak_vram_bytes=torch.cuda.max_memory_allocated(),
                                    additional_peak_vram_bytes=torch.cuda.max_memory_allocated()-vram_start,
                                    peak_reserved_vram_bytes=torch.cuda.max_memory_reserved()))
                            del result
                        finally:
                            stream.clear()
                    median = statistics.median(item['prepare_seconds'] for item in trials)
                    timing = dict(trials=trials, median_prepare_seconds=median,
                                  kips=len(symbols)*BARS/median/1000)
                    timing['resident'] = _resident(self,code,cases[code],symbols,raw,precisions,
                                                   bits,arrays[name][:,:,columns])
                    record['timings'][name+'_'+code] = timing
                    _emit('TICKS_TIMING', device=name, module=code, **timing)
            for name in ('gpu64', 'gpu32'):
                record['comparisons']['cpu64_vs_'+name] = _comparison(arrays['cpu64'], arrays[name], symbols, specs, _START)
            record['comparisons']['gpu64_vs_gpu32'] = _comparison(arrays['gpu64'], arrays['gpu32'], symbols, specs, _START)
            if previous is not None:
                for name in arrays:
                    record['comparisons']['before_after_'+name] = _comparison(previous[name], arrays[name], symbols, specs, _START)
                record['baseline_comparisons'] = previous_report['comparisons']
                record['baseline_timings'] = previous_report['timings']
                record['baseline_revision'] = previous_report['revision']
            for device in ('cpu64', 'gpu64', 'gpu32'):
                key = 'generate_seconds' if device == 'cpu64' else 'median_prepare_seconds'
                seconds = sum(record['timings'][device+'_'+code][key] for code in CODES)
                record['timings'][device+'_total'] = dict(seconds=seconds,
                    symbol_bars=len(symbols)*BARS, module_symbol_bars=len(CODES)*len(symbols)*BARS,
                    complete_indicator_set_kips=len(symbols)*BARS/seconds/1000,
                    module_kips=len(CODES)*len(symbols)*BARS/seconds/1000)
            self.assertTrue(np.array_equal(arrays['cpu64'], arrays['gpu64'], equal_nan=True),
                            'CPU64 and GPU64 differ; field comparisons are retained in the report')
            record['status'] = 'complete'
        except BaseException as error:
            record['status'] = 'failed'
            record['error'] = dict(type=type(error).__name__, message=str(error), traceback=traceback.format_exc())
            failure = error
        finally:
            record['total_wall_seconds_before_report'] = time.perf_counter()-started
            with arrays_path.open('xb') as output:
                np.savez_compressed(output, **arrays)
            record['arrays_sha256'] = _digest(arrays_path)
            with report_path.open('x', encoding='utf-8') as output:
                json.dump(record, output, ensure_ascii=False, allow_nan=False, indent=2)
            _emit('TICKS_REPORT', path=str(report_path), arrays=str(arrays_path), status=record['status'])
        if failure is not None:
            raise failure


@unittest.skipUnless(os.environ.get('ATM_TICKS_REVIEW') == 'confirm', 'Saved tick comparison only')
class TickSavedComparisonTests(unittest.TestCase):
    def test_saved_directions(self):
        root = DEFAULT_ARCHIVE.parent
        results = []
        for name in ('ATM_TICKS_REVIEW_BEFORE','ATM_TICKS_REVIEW_AFTER'):
            path = os.environ[name]
            self.assertRegex(path, r'^ticks_[A-Za-z0-9_-]{1,110}\.json$')
            report = json.loads((root/path).read_text(encoding='utf-8'))
            self.assertEqual(report['status'],'complete')
            arrays = (root/path).with_suffix('.npz')
            self.assertEqual(_digest(arrays), report['arrays_sha256'])
            with np.load(arrays, allow_pickle=False) as data:
                self.assertTrue(np.array_equal(data['cpu64'],data['gpu64'],equal_nan=True))
                results.append((report['fixture'],data['cpu64'],data['gpu32']))
        self.assertEqual(results[0][0],results[1][0])
        (_,cpu0,gpu0),(fixture,cpu1,gpu1) = results
        for field,origin in (('MFI_MFI',.5),('DMIxADX_DMIxADX',0.),('STS_S',0.)):
            col = fixture['fields'].index(field)
            for key,left,right in (('original',cpu0,gpu0),('candidate',cpu1,gpu1),
                                   ('cpu_change',cpu0,cpu1),('gpu32_change',gpu0,gpu1)):
                a,b = left[:,:,col],right[:,:,col]
                self.assertTrue(np.array_equal(np.isnan(a),np.isnan(b)))
                valid = np.isfinite(a)&np.isfinite(b)
                changed = valid & (np.sign(a-origin)!=np.sign(b-origin))
                _emit('SAVED_DIRECTION',field=field,pair=key,valid=int(valid.sum()),
                      changed=int(changed.sum()),neutral=int((changed & (b==origin)).sum()),
                      percent=100*float(changed.sum()/valid.sum()))


@unittest.skipUnless(os.environ.get('ATM_TICKS_EDGE') == 'confirm',
                     'Explicit synthetic high-price tick edge opt-in required')
class TickInputEdgeTests(unittest.TestCase):
    def test_fp64_source_ticks_survive_engine32_and_streaming_splits(self):
        """Public fixture only; compare real CPU generators and real CUDA paths."""
        from test_gpu_analysis import marketRows

        self.assertTrue(torch.cuda.is_available(), 'CUDA required; no fallback')
        bars, symbol = 160, 'TICKEDGE'
        precision = dict(price=2, quantity=4, quote=5)
        raw = marketRows(bars=bars, missing=True)
        centers = (0, 1, 0, -1, -2, -1, 0, 0, 0, 1, 2, 1)
        for index, row in enumerate(raw['kline'].values()):
            center = 26214400+centers[index % len(centers)]
            width = 10+index % 3
            for column, ticks in ((2, center), (3, center+width),
                                  (4, center-width), (5, center)):
                if row[column] is not None:
                    row[column] = ticks/100
        stamps = tuple(raw['kline'])
        # Demonstrate loss, rather than merely assuming this price is large.
        rows = list(raw['kline'].values())
        loss = sum(round(float(np.float32(row[column]))*100) != round(row[column]*100)
                   for row in rows for column in (3, 4, 5) if row[column] is not None)
        self.assertGreater(loss, 0, 'Fixture must contain cents unrecoverable after FP32 conversion')
        ties = 0
        collapsed = 0
        for previous, current in zip(rows, rows[1:]):
            if any(row[column] is None for row in (previous, current) for column in (3, 4)):
                continue
            up = round(current[3]*100)-round(previous[3]*100)
            down = round(previous[4]*100)-round(current[4]*100)
            ties += int(up == down and up > 0)
            collapsed += int(up != 0 and np.float32(current[3]) == np.float32(previous[3]))
        self.assertGreater(ties, 0, 'Fixture must exercise positive tied directional moves')
        self.assertGreater(collapsed, 0, 'Fixture must exercise a real move hidden by FP32 HLC')
        self.assertTrue(any(row[3] is None or row[4] is None or row[5] is None for row in rows))
        cases = {code: settings()[code] for code in CODES}
        specs = tuple(FeatureSpec(code+'_'+field, 0, 'indicator', field, code,
            tuple(cases[code].items()), closed=True) for code in CODES for field in get_plugin(code).FIELDS)
        cpu = np.full((1, bars, len(specs)), np.nan)
        for code in CODES:
            module = importlib.import_module('data.common.market-analysis.'+get_plugin(code).PACKAGE+'.analysis')
            columns = [i for i, spec in enumerate(specs) if spec.analysis == code]
            records = {}
            for bar, stamp in enumerate(stamps):
                keep = module.generate(intervalID=0, precisions=precision, timestamp=stamp,
                    klines=raw['kline'], depths=raw['depth'], aggTrades=raw['aggTrade'],
                    metrics=raw['metric'], analysisResults=records, **cases[code])
                cpu[0, bar, columns] = [np.nan if records[stamp][specs[i].field] is None
                                        else records[stamp][specs[i].field] for i in columns]
                while len(records) > keep[0]+1:
                    del records[next(iter(records))]

        def run(bits, stops, selected=specs, engine_bits=None):
            engine_bits = bits if engine_bits is None else engine_bits
            stream = StreamingAnalysis({symbol: precision}, {symbol: selected},
                                       precision=bits, engine_precision=engine_bits)
            pieces, begin = [], 0
            try:
                for stop in stops:
                    block = {target: {stamp: table[stamp] for stamp in stamps[begin:stop]}
                             for target, table in raw.items()}
                    result = stream.prepare({symbol: block})
                    self.assertEqual(result.prices.dtype, torch.float64 if engine_bits == 64 else torch.float32)
                    self.assertEqual(result.features.dtype, torch.float64 if bits == 64 else torch.float32)
                    pieces.append(result.features.cpu().numpy().astype(np.float64))
                    begin = stop
                return np.concatenate(pieces, axis=1)
            finally:
                stream.clear()

        outputs = {}
        for bits in (64, 32):
            whole = run(bits, (bars,))
            split = run(bits, (1, 5, 14, 19, 20, 21, 23, 24, 25, 83, 84, 85, 159, bars))
            self.assertTrue(np.array_equal(whole, split, equal_nan=True),
                            'Whole/split differs at analysis precision '+str(bits))
            outputs[bits] = whole
        self.assertTrue(np.array_equal(cpu, outputs[64], equal_nan=True),
                        'High-price CPU/GPU64 differs with engine64')
        # Also exercise independent engine32 routing at analysis64. Depth is
        # intentionally engine-rounded, so STS W/S are not CPU64 oracles here.
        engine32_whole = run(64, (bars,), engine_bits=32)
        engine32_split = run(64, (1, 5, 14, 23, 24, 25, 83, 84, 85, 159, bars), engine_bits=32)
        self.assertTrue(np.array_equal(engine32_whole, engine32_split, equal_nan=True),
                        'Analysis64 engine32 whole/split differs')
        hlc_columns = [i for i, spec in enumerate(specs) if spec.analysis != 'STS'
                       or spec.field in ('M', 'F', 'D', 'DMI_DX')]
        self.assertTrue(np.array_equal(cpu[:, :, hlc_columns], engine32_whole[:, :, hlc_columns], equal_nan=True),
                        'Original FP64 HLC was lost through analysis64 engine32 routing')
        index = {spec.name: i for i, spec in enumerate(specs)}
        directions = {}
        for field, origin in (('MFI_MFI', .5), ('DMIxADX_DMIxADX', 0.),
                              ('STS_M', 0.), ('STS_F', 0.), ('STS_D', 0.), ('STS_S', 0.)):
            left, right = cpu[0, :, index[field]], outputs[32][0, :, index[field]]
            self.assertTrue(np.array_equal(np.isnan(left), np.isnan(right)), field+' NaN positions')
            valid = np.isfinite(left) & np.isfinite(right)
            a, b = left[valid]-origin, right[valid]-origin
            # Require real up/down decisions so all-NaN/zero output cannot pass.
            self.assertTrue((a > 0).any(), field+' needs positive CPU direction')
            self.assertTrue((a < 0).any(), field+' needs negative CPU direction')
            changed = np.flatnonzero(np.sign(a) != np.sign(b))
            rounded = left[valid].astype(np.float32).astype(np.float64)-origin
            rounded_neutral = (a != 0) & (rounded == 0)
            direction_changed = np.sign(a) != np.sign(b)
            directions[field] = dict(checked=int(valid.sum()), positive=int((a > 0).sum()),
                                    negative=int((a < 0).sum()), zero=int((a == 0).sum()),
                                    changed=int(len(changed)),
                                    cpu_final_fp32_rounding_neutral=int(rounded_neutral.sum()),
                                    changed_explained_by_final_rounding=int((direction_changed & rounded_neutral & (np.sign(b)==np.sign(rounded))).sum()))
            _emit('EDGE_SIGNS',field=field, **directions[field],
                  first=[(int(np.flatnonzero(valid)[i]),float(a[i]),float(b[i])) for i in changed[:3]])
        from common import constants
        from research.core.simulation.gpu.pipeline import build_analysis
        mixed = specs + tuple(FeatureSpec('five_minute_'+code+'_'+field,
            constants.KLINE_INTERVAL_ID_5m, 'indicator', field, code,
            tuple(cases[code].items()), closed=code != 'STS')
            for code in CODES for field in get_plugin(code).FIELDS)
        for bits in (64, 32):
            expected = build_analysis({symbol: raw}, {symbol: precision}, mixed,
                                      precision=bits, engine_precision=bits)
            reference = expected.features.cpu().numpy().astype(np.float64)
            for stops in ((bars,), (1, 4, 5, 6, 19, 20, 21, 24, 25, 26, 83, 84, 85, 159, bars)):
                actual = run(bits, stops, mixed)
                self.assertTrue(np.array_equal(reference, actual, equal_nan=True),
                                'Mixed 5-minute forming/closed pipeline differs at '+str(bits))
            for column in range(len(specs), len(mixed)):
                self.assertTrue(np.isfinite(reference[:, :, column]).any(),
                                mixed[column].name+' must produce a finite value')
        _emit('TICKS_EDGE', source_precision=64, engine_precisions=[64, 32],
              irrecoverable_hlc_ticks=loss, tied_directional_moves=ties,
              fp32_hidden_high_moves=collapsed, directions=directions,
              cpu_gpu64_exact_with_nan=True, whole_split_exact_with_nan=True,
              mixed_five_minute_pipeline_exact_with_nan=True)
        self.assertFalse(any(row['changed'] for row in directions.values()), 'GPU32 direction differs')
