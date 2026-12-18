"""Opt-in dedicated NNA memory probe. No account, market connection or DB."""
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import statistics
import sys
import time
import unittest

import psutil


ROOT = Path(__file__).resolve().parents[2]


def _memory(pid):
    process = psutil.Process(pid)
    samples = []
    for _ in range(5):
        info = process.memory_full_info()
        samples.append((info.rss, getattr(info, 'private', None), info.uss))
        time.sleep(0.05)
    sizes = {key: statistics.median(values) for key, values in zip(('rss', 'private', 'uss'), zip(*samples))
             if None not in values}
    if sys.platform == 'win32':
        sizes['libraries'] = sorted({Path(mapping.path).name.lower() for mapping in process.memory_maps()
                                    if Path(mapping.path).name.lower().startswith(('torch', 'cudart', 'cublas', 'cudnn', 'nvcuda'))})
    return sizes


def _analyzer(endpoint, index, code, results, stop):
    from live.core.market_analysis import analyzer_pool
    analyzer_pool.prepareCPUInference()
    from live.core.market_analysis.analyzer import Analyzer
    from common.market_analysis import analyzers
    from common.neural_networks.inference_service import InferenceClient
    from common.constants import KLINDEX_CLOSEPRICE

    client = InferenceClient(endpoint)
    try:
        model, version = client.load(code, 'MEMORY_' + str(index))
        if version != 2 or model.getAnalysisScope() != 'interval':
            raise ValueError('Expected an interval fixture')
        ticks = 1797292800
        candles = {ticks - offset * 60: [100.0 + index + field - offset for field in range(16)]
                   for offset in range(model.getNKlines())}
        cache, history = {}, {}
        scores, durations = [], []
        for step in range(24):
            row = list(candles[ticks])
            row[KLINDEX_CLOSEPRICE] = 105.0 + index + step / 7
            candles[ticks] = row
            started = time.perf_counter_ns()
            analyzers.analysisGenerator(analysisType = 'NNA', intervalID = 0, timestamp = ticks,
                                        klines = candles, rawTimestamp = ticks, dataRaw = {'kline': candles},
                                        neuralNetworks = {code: model}, nnCode = code, alpha = 0.5, beta = 2,
                                        neuralNetworkInputCaches = cache, analysisCode = 'NNA_0', analysisResults = history)
            durations.append((time.perf_counter_ns() - started) / 1e6)
            scores.append(float(history[ticks]['NNA']))
        results.put((index, os.getpid(), 'torch' in sys.modules, scores, durations[4:]))
        stop.wait(120)
    finally:
        client.close()


class DedicatedMemoryTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('ATM_DEDICATED_MEMORY') == 'confirm', 'Opt-in with installed paper fixtures')
    def testDedicatedMemory(self):
        self.assertNotIn('torch', sys.modules, 'Run this module alone')
        from live.core.trading.trade_manager import TradeManager
        from live.core.market_analysis.analyzer_pool import AnalyzerPool
        context = multiprocessing.get_context('spawn')
        count = int(os.environ.get('ATM_DEDICATED_CLIENTS', '10'))
        self.assertIn(count, (1, 10))
        device = os.environ.get('ATM_DEDICATED_DEVICE', 'CPU')
        self.assertIn(device, ('CPU', 'CUDA'))
        code = 'ATM_PAPER_100M_MLP_INTERVAL_' + device
        self.assertTrue((ROOT / 'sys/data/common/neural-networks' / (code + '.safetensors')).is_file())
        pool = AnalyzerPool({}, {}, path_project = ROOT, nnaBatchMode = 'IMMEDIATE')
        service = pool.inferenceService
        results, stop = context.Queue(), context.Event()
        workers = []
        try:
            service.start()
            for index in range(count):
                worker = context.Process(target = _analyzer, args = (service.endpoint(index), index, code, results, stop))
                worker.start()
                workers.append(worker)
                time.sleep(0.35)
            reports = sorted(results.get(timeout = 60) for _ in workers)
            self.assertEqual([entry[0] for entry in reports], list(range(count)))
            stats = service.stats()
            self.assertEqual(stats['forwarded_samples'], count * 24)
            scores = [entry[3] for entry in reports]
            times = [value for entry in reports for value in entry[4]]
            memory = {'manager': _memory(os.getpid()), 'inference': _memory(stats['pid']),
                      'analyzers': [_memory(entry[1]) for entry in reports]}
            print('DEDICATED ' + json.dumps(dict(code = code, memory = memory, times = len(times),
                  mean_ms = statistics.mean(times), median_ms = statistics.median(times),
                  scores = hashlib.sha256(json.dumps(scores).encode()).hexdigest(),
                  torch = ['torch' in sys.modules] + [entry[2] for entry in reports])), flush = True)
            self.assertNotIn('torch', sys.modules)
            self.assertFalse(any(entry[2] for entry in reports))
            for item in [memory['manager'], *memory['analyzers']]:
                self.assertFalse(item.get('libraries'))
        finally:
            stop.set()
            for worker in workers:
                worker.join(10)
            service.close()
            results.close()
            results.join_thread()
        self.assertEqual([worker.exitcode for worker in workers], [0] * count)
