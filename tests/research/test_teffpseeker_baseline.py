"""Offline reference measurements against a local, unmodified TEFFPSeeker checkout.

Use the Seeker interpreter with -B tests/run_tests.py test_teffpseeker_baseline.
ATM_SEEKER_ROOT is the absolute checkout path. Select one mode and one precision
per process with ATM_SEEKER_MODE (TEST/SEEK) and ATM_SEEKER_BITS (32/64).
"""
import hashlib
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
        count = int(os.environ.get('ATM_SEEKER_SAMPLES', '5' if seek else '10'))
        self.assertGreater(count, 0)
        started = time.perf_counter_ns()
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
