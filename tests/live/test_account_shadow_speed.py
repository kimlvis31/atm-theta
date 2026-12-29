"""Replay identical inputs against unmodified pre-stream and working-tree paper servers."""
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import mean, median
import subprocess
from time import perf_counter_ns
import types
import unittest

from common import diagnostics
from live.core.trading.paper import account_virtual_server as current
from paper_accounts import ACCOUNT_IDS
from test_diagnostics import _channel


def baseline():
    path = 'src/live/core/trading/paper/account_virtual_server.py'
    source = subprocess.check_output(['git', 'show', '014689e:' + path],
                                     cwd=Path(__file__).resolve().parents[2])
    module = types.ModuleType('paper_before')
    exec(compile(source, '014689e:' + path, 'exec'), module.__dict__)
    return module


def create(module, symbols):
    currencies = {symbol: {'quoteAsset': 'USDT', 'contractType': 'PERPETUAL',
                           'precisions': {'price': 2, 'quantity': 3, 'quote': 8},
                           'info_server': {'status': 'TRADING'}} for symbol in symbols}
    assets = {'USDT': {'crossWalletBalance': 100000.0}}
    positions = {symbol: dict(currencies[symbol], quantity=(-1.0 if i % 2 else 1.0),
                              entryPrice=100.0, leverage=10, isolated=False, isolatedWalletBalance=0)
                 for i, symbol in enumerate(symbols[:50])}
    return [module.VirtualAccount(defaultdict(bool), currencies, name, assets, positions)
            for name in ACCOUNT_IDS]


class PaperSpeed(unittest.TestCase):
    def test_paired_replay(self):
        self.assertIsNone(diagnostics.channel(), 'Run this benchmark with no attached collector')
        # Existing memory transport acknowledges final packets without files or
        # IPC. The real producer, worker, aggregation and diagnostic APIs run.
        channel = _channel()
        diagnostics.attach(channel, 'TRADEMANAGER')
        self.addCleanup(lambda: self.assertTrue(diagnostics.detach()))
        self.assertTrue(diagnostics.enabled())
        symbols = ['T%04dUSDT' % i for i in range(963)]
        pairs = [create(module, symbols) for module in (baseline(), current)]
        bridges = [account._VirtualAccount__shadow for account in pairs[1]]
        self.assertTrue(all(bridges))
        samples = [[], []]
        state = random.getstate()
        self.addCleanup(random.setstate, state)
        for i in range(-10, 600):
            # 100 ms server cycles, one comparison every 5 s in accelerated replay.
            due = i >= 0 and i % 50 == 49
            if due:
                for bridge in bridges:
                    bridge.nextCompare = 0
            kline = [100.0] * 16
            kline[current.KLINDEX_CLOSEPRICE] = 100.0 + (i % 11) / 100
            snapshots = []
            for index in ((0, 1) if i % 2 else (1, 0)):
                accounts = pairs[index]
                random.seed(20261217 + i)
                start = perf_counter_ns()
                for account in accounts:
                    for symbol in symbols[:50]:
                        account.onKlineStreamReceival(symbol, kline)
                    if i % 10 == 0:
                        account.transferBalance('USDT', 1.0)
                process = perf_counter_ns()
                replies = [account.process() for account in accounts]
                end = perf_counter_ns()
                snapshot = [(account.getAssets(), account.getPositions()) for account in accounts]
                finish = perf_counter_ns()
                snapshots.append((snapshot, replies, random.getstate()))
                if i >= 0:
                    samples[index].append(((end-process)/1e6, (finish-start)/1e6))
            self.assertEqual(snapshots[0], snapshots[1])
            if due:
                for bridge in bridges:
                    self.assertFalse(bridge.failed)
                    report = bridge.lastResult
                    self.assertGreaterEqual(report['compared'], (963 if i == 599 else 50) * 8)
                    self.assertFalse(report['mismatches'] or report['missing'] or report['seeded'], report)
        for field, name in enumerate(('process', 'input_to_snapshot')):
            before, after = [[row[field] for row in batch] for batch in samples]
            print(json.dumps(dict(path=name, pairs=len(before), before_ms=mean(before),
                                  after_ms=mean(after), change_pct=100*(mean(after)/mean(before)-1),
                                  median_ms=[median(before), median(after)],
                                  p95_ms=[sorted(v)[569] for v in (before, after)],
                                  compare_cycles_ms=[after[i] for i in range(49, 600, 50)])))
