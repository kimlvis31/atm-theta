"""Read-only inspection of the common historical window before GPU tests."""
import os
import unittest

@unittest.skipUnless(os.getenv('ATM_PORTFOLIO_TEST') == 'confirm', 'Opt-in local history')
class PortfolioInputs(unittest.TestCase):
    def testWindow(self):
        from contextlib import closing
        from test_live_multisymbol_recheck import connect
        from gpu_portfolio_data import SYMBOLS
        with closing(connect()) as connection, connection.cursor() as cur:
            cur.execute("SHOW transaction_read_only")
            self.assertEqual(cur.fetchone()[0], 'on')
            cur.execute("""SELECT symbol,contracttype,precisions,klines_availableranges,
                            depths_availableranges,aggtrades_availableranges,metrics_availableranges
                            FROM descriptors WHERE symbol = ANY(%s)""", (list(SYMBOLS),))
            rows = cur.fetchall()
            self.assertEqual(len(rows),len(SYMBOLS))
            for symbol,contract,precision,*ranges in rows:
                print(symbol,contract,precision,[sorted(r or [],key=lambda x:x[1]-x[0],reverse=True)[:3] for r in ranges])
                self.assertTrue(all(ranges))

    def testPathfinderDecisions(self):
        """Compare signals before the order and shared wallet calculations."""
        import ctypes
        import importlib
        from pathlib import Path
        import numpy as np
        import torch
        from gpu_portfolio_data import inputs, load_portfolio
        from research.core.simulation.gpu.strategies import pathfinder_strategy
        from research.core.simulation.gpu.runtime import compile_kernel
        if not torch.cuda.is_available():
            self.skipTest('CUDA required')
        bars = int(os.environ.get('ATM_PORTFOLIO_PATH_BARS','10080'))
        symbols,times,prices,_ = load_portfolio(bars)
        values,params = inputs('pathfinder',symbols,times,prices)
        strategy = pathfinder_strategy(Path(__file__).resolve().parents[2])
        model = importlib.import_module('data.common.trading_strategies.tef.functions.teff_PATHFINDER')
        keys = ('CLOSED_5','CLOSED_0','KLINE_CLOSEPRICE','5_MST_0_MST','0_STS_S')
        source = 'typedef double real;\n'+strategy.source+'''
extern "C" __global__ void portfolio_signals(const real* prices, const real* features,
    const real* params, real* state, real* output, int bars, int stride, int nparams) {
    int s=threadIdx.x;
    real d=0,target=0;
    for(int t=0;t<bars;t++) {
        strategy_step(prices,features,params+s*nparams,state+s*stride,s,t,bars,5,&d,&target);
        output[2*(s*bars+t)]=d;
        output[2*(s*bars+t)+1]=fabs(target);
    }
}'''
        data = [torch.as_tensor(v,dtype=torch.float64,device='cuda').contiguous()
                for v in (prices,values,params)]
        state = torch.zeros((len(symbols),strategy.state_size),dtype=torch.float64,device='cuda')
        result = torch.empty((len(symbols),bars,2),dtype=torch.float64,device='cuda')
        compile_kernel(source,'portfolio_signals',device=result.device)(
            1,len(symbols),(*data,state,result,ctypes.c_int(bars),
                            ctypes.c_int(strategy.state_size),ctypes.c_int(strategy.parameter_count)))
        actual = result.cpu().numpy()
        for s,symbol in enumerate(symbols):
            with self.subTest(symbol=symbol):
                tracker = {}
                expected = np.empty((bars,2),dtype=np.float64)
                for t,row in enumerate(values[s]):
                    analysis = dict(zip(keys,(None if np.isnan(x) else float(x) for x in row)))
                    direction,value = model.getTEF(tuple(params[s].tolist()),analysis,tracker)
                    expected[t] = (1 if direction=='LONG' else -1,abs(value))
                different = np.flatnonzero((expected!=actual[s]).any(axis=1))
                print('PORTFOLIO_SIGNAL',symbol,bars,len(different),
                      int(times[different[0]]) if len(different) else None,flush=True)
                self.assertTrue((expected[:,1]>0).any())
                np.testing.assert_array_equal(actual[s],expected)
