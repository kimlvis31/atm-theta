"""Opt-in offline PATHFINDER check using the original Seeker data and Theta strategy."""
import ast
import ctypes
import importlib
import json
import os
from pathlib import Path
import statistics
import time
import unittest


_PROJECT = Path(__file__).resolve().parents[2]
_KEYS = ('CLOSED_5', 'CLOSED_0', 'KLINE_CLOSEPRICE', '5_MST_0_MST', '0_STS_S')
_PRICES = ('KLINE_OPENPRICE', 'KLINE_HIGHPRICE', 'KLINE_LOWPRICE', 'KLINE_CLOSEPRICE')


@unittest.skipUnless(os.environ.get('ATM_SEEKER_ROOT'), 'Local Seeker reference data required')
class GPUReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        from research.core.simulation.gpu.strategies import pathfinder_strategy
        root = Path(os.environ['ATM_SEEKER_ROOT'])
        config = ast.parse((root / 'config.py').read_text(encoding = 'utf-8-sig'))
        cls.settings = next(ast.literal_eval(node.value) for node in config.body
                            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                            and node.targets[0].id == 'PARAMETERTEST')
        if cls.settings['exitFunctionType'] != 'PATHFINDER':
            raise ValueError('Reference data requires PATHFINDER')
        path = root / 'analysisData' / cls.settings['analysisData'].replace('\\', '/')
        cls.meta = json.loads(Path(str(path) + '_descriptor.json').read_text(encoding = 'utf-8'))
        table = json.loads((root / 'binance_futures_leverage_margin_table.json').read_text(encoding = 'utf-8'))
        cls.tiers = tuple((lo, hi, rate, amount) for _, lo, hi, _, rate, amount in table['table'][cls.meta['positionSymbol']])
        data = np.load(str(path) + '_data.npy', mmap_mode = 'r', allow_pickle = False)
        indices = cls.meta['indexIdentifier']
        cls.prices = np.ascontiguousarray(data[:, [indices[k] for k in _PRICES]])
        cls.times = data[:, indices['OPENTIME']].astype('int64')
        cls.analysis = np.ascontiguousarray(data[:, [indices[k] for k in _KEYS]])
        cls.strategy = pathfinder_strategy(_PROJECT)
        cls.params = cls.settings['modelParams']

    def testDecisionParity(self):
        import numpy as np
        import torch
        from research.core.simulation.gpu.runtime import compile_kernel
        model = importlib.import_module('data.common.trading_strategies.tef.functions.teff_PATHFINDER')
        count = min(int(os.environ.get('ATM_DECISION_ROWS', '10080')), len(self.analysis))
        self.assertGreater(count, 1)
        bits = int(os.environ.get('ATM_PARITY_BITS', '64'))
        dtype = {32:torch.float32,64:torch.float64}[bits]
        data = torch.as_tensor(self.analysis[:count], dtype = dtype, device = 'cuda')
        prices = torch.as_tensor(self.prices[:count], dtype = dtype, device = 'cuda')
        params = torch.tensor(self.params, dtype = dtype, device = 'cuda')
        state = torch.zeros(self.strategy.state_size, dtype = dtype, device = 'cuda')
        output = torch.empty((count,2), dtype = dtype, device = 'cuda')
        # Single candidate signal trace for comparison only. Do not replace the strategy.
        source = ('typedef double real;\n' if bits==64 else
                  'typedef float real;\n') + self.strategy.source + '''
extern "C" __global__ void trace_signals(const real* prices, const real* inputs,
        const real* params, real* state, real* out, int n) {
    real d=0, target=0;
    for (int t=0;t<n;t++) {
        strategy_step(prices,inputs,params,state,0,t,n,5,&d,&target);
        out[t*2]=d; out[t*2+1]=fabs(target);
    }
}
'''
        compile_kernel(source, 'trace_signals', device = data.device)(
            1, 1, (prices, data, params, state, output, ctypes.c_int(count)))
        actual = output.cpu().numpy()
        expected = np.empty(actual.shape,dtype=np.float64)
        tracker = {}
        first_divergence = None
        for i, row in enumerate(self.analysis[:count]):
            values = dict(zip(_KEYS, (None if np.isnan(v) else float(v) for v in row)))
            direction, value = model.getTEF(self.params, values, tracker)
            expected[i] = (1 if direction == 'LONG' else -1, abs(value))
            if first_divergence is None and (expected[i,0]!=actual[i,0] or
                    (expected[i,1]!=actual[i,1] if bits==64 else abs(expected[i,1]-actual[i,1]) > 1e-7)):
                first_divergence = i,tracker.copy()
        self.assertTrue((expected[:,1] > 0).any(), 'Reference segment has no exposure')
        unequal = (np.flatnonzero((expected!=actual).any(axis=1)) if bits==64 else
                   np.flatnonzero(~np.isclose(expected, actual, atol = 1e-7, rtol = 0).all(axis = 1)))
        print('PATHFINDER decision bits',bits,'rows', count, 'mismatches', len(unequal), flush = True)
        if len(unequal):
            i = unequal[0]
            if first_divergence is not None and os.environ.get('ATM_PARITY_DETAILS')=='confirm':
                state.zero_()
                compile_kernel(source, 'trace_signals', device = data.device)(
                    1, 1, (prices, data, params, state, output, ctypes.c_int(int(i)+1)))
                keys = ('CYC_PEAK','CYC_BASE','CYC_MAX','NBUY','NSELL','AVGENTRY')
                print('THETA_SIGNAL_STATE', int(i), 'CPU', [first_divergence[1].get(k) for k in keys],
                      'GPU', state[9:15].cpu().tolist(), 'inputs', self.analysis[i].tolist(), flush=True)
            self.fail(f'First different decision at row {i}, CPU {expected[i]}, GPU {actual[i]}')
        if bits==64:
            self.assertTrue(np.array_equal(expected, actual), 'FP64 decision directions and values must match exactly')

    @unittest.skipUnless(os.environ.get('ATM_ACCOUNT_ROWS'), 'Opt-in CPU/GPU account replay')
    def testThetaAccount(self):
        """Feed the same exported analysis to the CPU and GPU execution layers."""
        import numpy as np
        import torch
        import test_simulation_paths as fixture
        from common.trade_core import fees, margin
        from research.core.simulation.simulation import Simulation
        from research.core.simulation.gpu.engine import GPUSimulator, SymbolConfig
        count = min(len(self.prices), int(os.environ['ATM_ACCOUNT_ROWS']))
        self.assertGreater(count, 1)
        symbol = self.meta['positionSymbol']
        first, last = int(self.times[0]), int(self.times[count-1])
        self.assertTrue((np.diff(self.times[:count]) == 60).all())
        s = self.settings
        params = fixture._configuration(ticks = 120)
        params['simulationRange'] = (first, last)
        asset = params['assets']['USDT']
        asset.update(initialWalletBalance = s['balance_initial'], allocationRatio = 1,
                     _positionSymbols = [symbol], _positionSymbols_isolated = [symbol],
                     _positionSymbols_crossed = [], weightedAssumedRatio = 1)
        position = params['positions'].pop(fixture._SYMBOL)
        params['positions'][symbol] = position
        precision = {k: self.meta[k+'Precision'] for k in ('price', 'quantity', 'quote')}
        position.update(precisions = precision, leverage = 1, assumedRatio = 1, weightedAssumedRatio = 1)
        position['dataRanges']['kline'] = [(first, last)]
        position['firstOpenTSs']['kline'] = first
        tc = params['tradeConfigurations'][position['tradeConfigurationCode']]
        tc.update(orderType = s['orderType'], orderOffset = s['orderOffset'], leverage = 1,
                  fullStopLossImmediate = s['tradeParams'][0], fullStopLossClose = s['tradeParams'][1],
                  postStopLossReentry = s['pslReentry'], teff_functionType = 'PATHFINDER',
                  teff_functionParams = self.params)
        sim = Simulation(path_project = str(_PROJECT), simulatorIndex = 0, creationTime = first,
                         ipcA = fixture._MemoryIPC({}), **params)
        sim.start()
        self.assertEqual(sim.getStatus(), 'PROCESSING')
        klines = sim._Simulation__data_raw[symbol]['kline']
        pos = sim._Simulation__positions[symbol]
        account = sim._Simulation__assets['USDT']
        expected_path = np.empty((count,3), dtype=np.float64)
        for i in range(count):
            ts = int(self.times[i])
            klines[ts] = (ts, ts+59, *self.prices[i].tolist(), 0, 0., 0., 0., 0., True, 0)
            sim._Simulation__handleKlines(ts)
            update = True
            while True:
                sim._Simulation__processTradeHandlers(symbol, ts)
                if not sim._Simulation__processTrades(symbol, ts):
                    break
                sim._Simulation__updateAccount(ts)
                update = False
            if update:
                sim._Simulation__updateAccount(ts)
            ocr = pos['_orderCreationRequest']
            if ocr is not None and ocr['result'] is None and ocr.get('strategyID') in (None, 'tef'):
                sim._Simulation__removeOrder(ocr['orderCode'])
                pos['_orderCreationRequest'] = None
            pos['_tradeHandlers'].clear()
            values = dict(zip(_KEYS, (None if np.isnan(v) else float(v) for v in self.analysis[i])))
            sim._Simulation__handleAnalysisResults(ts, {symbol: values})
            expected_path[i] = (len(sim._Simulation__tradeLogs), pos['quantity'], account['walletBalance'])
            klines.pop(ts-60, None)
        tiers = tuple((lo, hi, rate, amount) for _, lo, hi, _, rate, amount in margin._LEVERAGEMARGINTABLE[symbol])
        rates = fees.TRADINGFEE[position['contractType']]
        config = SymbolConfig(price_precision = precision['price'], quantity_precision = precision['quantity'],
                              quote_precision = precision['quote'], order_type = tc['orderType'],
                              order_offset = tc['orderOffset'], fsl_immediate = tc['fullStopLossImmediate'],
                              fsl_close = tc['fullStopLossClose'], post_stop_loss_reentry = tc['postStopLossReentry'],
                              maintenance_tiers = tiers, market_fee = rates['MARKET']['USDT'], limit_fee = rates['LIMIT']['USDT'])
        bits = int(os.environ.get('ATM_PARITY_BITS', '64'))
        prices = torch.as_tensor(self.prices[:count], device = 'cuda', dtype = {32:torch.float32,64:torch.float64}[bits])[None]
        trace = torch.empty((count,3),device='cuda',dtype=torch.float64)
        result = GPUSimulator().evaluate(prices, self.analysis[None,:count], [self.params], [config],
                                         initial_balance = s['balance_initial'], strategy = self.strategy,
                                         precision = bits, trace = trace)
        expected = (len(sim._Simulation__tradeLogs), account['walletBalance'], pos['quantity'])
        actual = (int(result.field('trade_count').item()), result.field('wallet_balance').item(),
                  result.positions[0,0,0].item())
        print('THETA_ACCOUNT', bits, count, 'CPU', expected, 'GPU', actual, flush = True)
        observed = trace.cpu().numpy()
        for column,key in enumerate(('trades','quantity','wallet')):
            if bits==64:
                diff = np.flatnonzero(expected_path[:,column]!=observed[:,column])
                maximum = float(np.max(np.abs(expected_path[:,column]-observed[:,column])))
                row = int(diff[0]) if len(diff) else None
                print('THETA_PATH', bits, key, len(diff), 'max_abs', maximum, 'first', row,
                      'first_ts', int(self.times[row]) if row is not None else None, flush=True)
            else:
                threshold = [0, .5*10**-precision['quantity'], .5*10**-precision['quote']][column]
                diff = np.flatnonzero(~np.isclose(expected_path[:,column],observed[:,column],atol=threshold,rtol=0))
                print('THETA_PATH', bits, key, len(diff), 'first', int(diff[0]) if len(diff) else None, flush=True)
            if len(diff):
                row = int(diff[0])
                print('THETA_FIRST',key,int(self.times[row]),expected_path[max(row-1,0):row+1].tolist(),
                      observed[max(row-1,0):row+1].tolist(),self.prices[row].tolist(),flush=True)
        np.testing.assert_array_equal(expected_path[:,0],observed[:,0])
        if bits==64:
            np.testing.assert_array_equal(expected_path[:,1:],observed[:,1:])
            # A diagnostic write must never make the result differ from a normal job.
            plain = GPUSimulator().evaluate(prices, self.analysis[None,:count], [self.params], [config],
                                           initial_balance=s['balance_initial'], strategy=self.strategy, precision=64)
            self.assertTrue(torch.equal(plain.stats,result.stats))
            self.assertTrue(torch.equal(plain.positions,result.positions))
        self.assertGreater(expected[0], 0)
        self.assertEqual(expected[0], actual[0])
        if bits==64:
            self.assertAlmostEqual(expected[2], actual[2], places = precision['quantity'])
            self.assertAlmostEqual(expected[1], actual[1], places = precision['quote'])

    @unittest.skipUnless(os.environ.get('ATM_GPU_TIMING') == 'confirm', 'Opt-in full TEST')
    def testSingleCandidate(self):
        import torch
        from research.core.simulation.gpu.engine import GPUSimulator, SymbolConfig
        s = self.settings
        config = SymbolConfig(leverage = s['leverage'], isolated = s['isolated'],
                              max_allocation = s['balance_allocation_max'] or 1e30,
                              price_precision = self.meta['pricePrecision'],
                              quantity_precision = self.meta['quantityPrecision'],
                              quote_precision = self.meta['quotePrecision'],
                              market_fee = s['tradingFee_market'], limit_fee = s['tradingFee_limit'],
                              order_type = s['orderType'], order_offset = s['orderOffset'],
                              fsl_immediate = s['tradeParams'][0], fsl_close = s['tradeParams'][1],
                              post_stop_loss_reentry = s['pslReentry'], maintenance_tiers = self.tiers)
        bits = int(os.environ.get('ATM_SEEKER_BITS', '32'))
        dtype = {32: torch.float32, 64: torch.float64}[bits]
        torch.cuda.reset_peak_memory_stats()
        prices, analysis, params = (torch.as_tensor(x, dtype = dtype, device = 'cuda').unsqueeze(0)
                                    for x in (self.prices, self.analysis, self.params))
        engine = GPUSimulator()
        times = []
        for i in range(1 + int(os.environ.get('ATM_SEEKER_SAMPLES', '10'))):
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            result = engine.evaluate(prices, analysis, params, [config], strategy = self.strategy,
                                     initial_balance = s['balance_initial'], precision = bits)
            torch.cuda.synchronize()
            times.append((time.perf_counter_ns()-start)/1e6)
            self.assertTrue(torch.isfinite(result.stats).all().item())
            if not i:
                first = result.stats.cpu()
            else:
                self.assertTrue(torch.equal(first, result.stats.cpu()))
        print('THETA_GPU_TEST', json.dumps(dict(bits = bits, rows = prices.shape[1], first_ms = times[0],
              samples_ms = times[1:], mean_ms = statistics.mean(times[1:]), median_ms = statistics.median(times[1:]),
              trades = result.field('trade_count').item(), wallet = result.field('wallet_balance').item(),
              peak_bytes = torch.cuda.max_memory_allocated())), flush = True)
