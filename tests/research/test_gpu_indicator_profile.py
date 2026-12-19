"""Opt-in fixed-data benchmarks. No DB, account or model files are used."""
import hashlib
import os
import statistics
import time
import unittest

import psutil
import torch

from research.core.simulation.gpu.analysis import _PACKAGES
from research.core.simulation.gpu.ivp import StreamingIVP
from research.core.simulation.gpu.strategy_registry import FeatureSpec
from research.core.simulation.gpu.streaming import IndicatorContinuation, StreamingAnalysis
from test_gpu_analysis import PRECISIONS, STS_PARAMS, cudaTables, marketRows


def settings():
    result = {code: {'nSamples': 14} for code in ('SMA', 'EMA', 'WMA', 'MST', 'NES', 'WOI', 'MFI', 'DMIxADX')}
    result.update(VOL = dict(nSamples = 14, MAType = 'EMA'),
                  BOL = dict(nSamples = 14, MAType = 'SMA', bandWidth = 2.),
                  STS = STS_PARAMS, PSAR = dict(start = .02, acceleration = .005, maximum = .2),
                  SWING = dict(swingRange = .02), TPD = dict(viewLength = 4, nSamples = 14, nSamplesMA = 5),
                  MMACD = dict(signal_nSamples = 4, activatedMAs = [3, 5, 8], maxMANSamples = 8,
                               activatedMAPairs = [(3, 5), (3, 8), (5, 8)]),
                  IVP = dict(nSamples = 5, gammaFactor = .1, deltaFactor = 1., prominence = .01, distance = 2, height = 0.),
                  NNA = dict(nnCode = 'profile'))
    return result


class ProfileModel:
    def __init__(self):
        with torch.random.fork_rng(devices = []):
            torch.random.default_generator.manual_seed(419)
            self.model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(16, 32),
                torch.nn.ReLU(), torch.nn.Linear(32, 1), torch.nn.Sigmoid()).eval().cuda()

    def getInputs(self):
        return [dict(source = 'raw', target = 'metric', field = 'OPENINTEREST', normalization = 'minmax')]

    def getNKlines(self):
        return 16

    def getDevice(self):
        return 'cuda'

    def forward(self, inputData):
        with torch.no_grad():
            return self.model(inputData.float())


@unittest.skipUnless(os.environ.get('ATM_PROFILE_INDICATORS') == 'confirm' and torch.cuda.is_available(),
                     'Opt-in offline CUDA indicator profile')
class IndicatorProfile(unittest.TestCase):
    def measure(self, name, precision, bars, execute):
        process = psutil.Process()
        times, peaks, rss = [], [], []
        reference = None
        for run in range(4):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            used = torch.cuda.memory_allocated()
            start = time.perf_counter()
            output = execute()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if run:
                times.append(elapsed)
                peaks.append(torch.cuda.max_memory_allocated() - used)
                rss.append(process.memory_info().rss)
            digest = hashlib.sha256()
            for key, vector in sorted(output.items()):
                self.assertEqual(vector.size(0), bars)
                digest.update(key.encode())
                digest.update(vector.contiguous().cpu().numpy().tobytes())
            if reference is None:
                reference = digest.hexdigest()
            self.assertEqual(reference, digest.hexdigest(), name)
            del output
        seconds = statistics.median(times)
        print('PROFILE', name, precision, bars, round(seconds * 1000, 4), round(bars / seconds / 1000, 3),
              max(peaks), max(rss), reference, flush = True)

    def test_profiles(self):
        if os.environ.get('ATM_PROFILE_LONG') == 'confirm':
            return self.long_profiles()
        if os.environ.get('ATM_PROFILE_PAIRED') in ('confirm', 'ivp'):
            return self.paired_profiles()
        cases = settings()
        self.assertEqual(set(cases), set(_PACKAGES) | {'NNA'})
        count = int(os.environ.get('ATM_PROFILE_BARS', 43200))
        self.assertIn(count, (1440, 4320, 43200))
        rows = marketRows(count)
        model = ProfileModel()
        for precision in (32, 64):
            tables = cudaTables(rows, precision)
            for code, params in cases.items():
                if code == 'IVP' and precision != 64:
                    continue
                with self.subTest(code = code, precision = precision):
                    if code == 'NNA':
                        self.multi('NNA', precision, {'NNA': params}, rows, model)
                        continue
                    def run():
                        options = dict(precision = precision, device = 'cuda', max_bytes = 128 * 1024 * 1024)
                        engine = (StreamingIVP(params, PRECISIONS, **options) if code == 'IVP' else
                                  IndicatorContinuation(code, params, PRECISIONS, **options))
                        return engine.advance(tables)
                    self.measure(code, precision, count, run)
            self.multi('ALL', precision, {k: v for k, v in cases.items() if precision == 64 or k != 'IVP'}, rows, model)

    def paired_profiles(self):
        """Alternate the prior dispatcher and current one on identical resident inputs."""
        import subprocess
        import types
        from pathlib import Path
        from research.core.simulation.gpu import streaming
        root = Path(__file__).resolve().parents[2]
        ivp_only = os.environ.get('ATM_PROFILE_PAIRED') == 'ivp'
        if ivp_only:
            from research.core.simulation.gpu import ivp as streaming
        filename = Path(streaming.__file__)
        revision = 'c08cb394947e8f5e22cbd26325f21d00dcdfc26a'
        source = subprocess.check_output(['git', 'show', revision + ':' + filename.relative_to(root).as_posix()],
                                         cwd = root)
        prior = types.ModuleType(streaming.__name__ + '_prior')
        prior.__package__, prior.__file__ = streaming.__package__, str(filename)
        exec(compile(source, prior.__file__, 'exec'), vars(prior))
        cases = settings()
        rows = marketRows(43200)
        for bits in ((64,) if ivp_only else (32, 64)):
            tables = cudaTables(rows, bits)
            for code in (('IVP',) if ivp_only else ('SMA', 'EMA', 'WMA', 'MST', 'VOL', 'PSAR', 'SWING', 'TPD')):
                timings = {prior: [], streaming: []}
                for trial in range(5):
                    results = {}
                    for module in ((prior, streaming) if trial % 2 else (streaming, prior)):
                        torch.cuda.synchronize()
                        start = time.perf_counter()
                        options = dict(precision = bits, device = 'cuda', max_bytes = 128 * 1024 * 1024)
                        engine = (module.StreamingIVP(cases[code], PRECISIONS, **options) if ivp_only else
                                  module.IndicatorContinuation(code, cases[code], PRECISIONS, **options))
                        results[module] = engine.advance(tables)
                        torch.cuda.synchronize()
                        if trial:
                            timings[module].append((time.perf_counter() - start) * 1000)
                    torch.testing.assert_close(results[prior], results[streaming], rtol = 0, atol = 0, equal_nan = True)
                print('PAIRED', code, bits, *(round(statistics.median(values), 4) for values in timings.values()), flush = True)

    def long_profiles(self):
        """Run two whole 30-day groups plus one bar using the production streaming API."""
        cases = settings()
        model = ProfileModel()
        specs = tuple(FeatureSpec(code, 0, 'indicator', 'NNA' if code == 'NNA' else _PACKAGES[code][1][-1],
                                  code, tuple(params.items()), closed = code != 'NNA') for code, params in cases.items())
        specs += (FeatureSpec('closed60', 5, 'indicator', 'MST', 'MST', (('nSamples', 5),)),
                  FeatureSpec('forming60', 5, 'indicator', 'EMA', 'EMA', (('nSamples', 7),), closed = False),
                  FeatureSpec('forming60b', 5, 'indicator', 'SMA', 'SMA', (('nSamples', 13),), closed = False))
        days = 30 * 1440
        count = days * 2 + 1
        rows = marketRows(count, missing = True)
        symbols = ('BTCUSDT', 'ETHUSDT', 'XRPUSDT')
        reference = []
        for width in (1, 3):
            selected = symbols[:width]
            stream = StreamingAnalysis(dict.fromkeys(selected, PRECISIONS), dict.fromkeys(selected, specs),
                                       precision = 64, models = {'profile': model})
            elapsed, begin = 0., 0
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            try:
                for index, end in enumerate((days, days * 2, count)):
                    chunk = {name: {stamp: records[stamp] for stamp in range(begin * 60, end * 60, 60)}
                             for name, records in rows.items()}
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    result = stream.prepare(dict.fromkeys(selected, chunk))
                    torch.cuda.synchronize()
                    elapsed += time.perf_counter() - start
                    self.assertEqual(result.features.shape, (width, end - begin, len(specs)))
                    if width == 1:
                        reference.append(result.features[0].cpu())
                    for output in result.features:
                        torch.testing.assert_close(output.cpu(), reference[index], rtol = 0, atol = 0, equal_nan = True)
                    print('LONG_CHUNK', width, end, elapsed, flush = True)
                    del result, chunk
                    begin = end
                print('LONG_PROFILE', width, count, round(elapsed, 4), round(count / elapsed / 1000, 3),
                      torch.cuda.max_memory_allocated() - base, psutil.Process().memory_info().rss, flush = True)
            finally:
                stream.clear()

    def multi(self, name, precision, cases, rows, model):
        specs = tuple(FeatureSpec(code, 0, 'indicator', 'NNA' if code == 'NNA' else _PACKAGES[code][1][-1],
                                  code, tuple(params.items()), closed = code != 'NNA') for code, params in cases.items())
        def run():
            stream = StreamingAnalysis({'BTCUSDT': PRECISIONS}, {'BTCUSDT': specs},
                precision = precision, models = {'profile': model})
            result = stream.prepare({'BTCUSDT': rows})
            return {name: result.features[0]}
        self.measure(name, precision, len(rows['kline']), run)
