"""Opt-in, read-only FP64 portfolio replay against the actual CPU order path.

Run through tests/run_tests.py with ATM_PORTFOLIO_TEST=confirm. Market inputs
come only from gpu_portfolio_data; transport is in memory. No Simulation
method, sizing rule, fee, margin calculation or strategy is replaced.
"""
import copy
from collections import deque
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import traceback
import unittest


_PROJECT = Path(__file__).resolve().parents[2]
INITIAL_BALANCE = 100000.0


def create_cpu(symbols, times, configs, *, strategy_type = 'tef', strategy_params = None,
               tef_function = None, tef_params = None):
    """Create an unchanged CPU Simulation with one shared USDT wallet.

    Optional parameter lists follow symbols' order. Reusable by other offline
    parity modules; callers feed bars with advance_cpu and then decisions with
    evaluate_cpu. This function never runs Simulation.process or save/export.
    """
    import test_simulation_paths as fixture
    from common.trade_core import fees
    from research.core.simulation.simulation import Simulation

    if len(symbols)!=len(configs) or not symbols or len(times)<2:
        raise ValueError('Aligned symbols/configs and at least two timestamps are required')
    first,last=int(times[0]),int(times[-1])
    params=fixture._configuration(ticks=8)
    params.update(simulationCode='offline_gpu_portfolio',simulationRange=(first,last),
                  considerSlippage=False,analysisExport=False)
    asset=params['assets']['USDT']
    asset.update(initialWalletBalance=INITIAL_BALANCE,allocationRatio=1,
                 assumedRatio=1,weightedAssumedRatio=len(symbols),
                 _positionSymbols=list(symbols),_positionSymbols_isolated=list(symbols),
                 _positionSymbols_crossed=[])
    template=copy.deepcopy(params['positions'][fixture._SYMBOL])
    tc_template=copy.deepcopy(params['tradeConfigurations'][template['tradeConfigurationCode']])
    positions,trade_configs={},{}
    for index,(symbol,config) in enumerate(zip(symbols,configs)):
        if not config.isolated or config.leverage!=1 or config.order_type!='MARKET':
            raise ValueError('Portfolio parity requires isolated 1x MARKET settings')
        if config.fsl_immediate is not None or config.fsl_close is not None:
            raise ValueError('Portfolio parity input must have stop losses disabled')
        definition=copy.deepcopy(template)
        code='PORTFOLIO_'+str(index)
        definition.update(isolated=True,leverage=1,assumedRatio=config.allocation_ratio,
            weightedAssumedRatio=1,maxAllocatedBalance=config.max_allocation,
            tradeConfigurationCode=code,
            precisions={'price':config.price_precision,'quantity':config.quantity_precision,
                        'quote':config.quote_precision})
        definition['dataRanges']={'kline':[(first,last)],'depth':None,'aggTrade':None,'metric':None}
        definition['firstOpenTSs']={'kline':first,'depth':None,'aggTrade':None,'metric':None}
        rates=fees.TRADINGFEE[definition['contractType']]
        if config.market_fee!=rates['MARKET']['USDT'] or config.limit_fee!=rates['LIMIT']['USDT']:
            raise ValueError('GPU configuration fees must equal unchanged CPU fees')
        tc=copy.deepcopy(tc_template)
        tc.update(isolated=True,leverage=1,orderType='MARKET',orderOffset=None,
                  direction='BOTH',fullStopLossImmediate=None,fullStopLossClose=None,
                  postStopLossReentry=config.post_stop_loss_reentry,strategyType=strategy_type)
        if strategy_params is not None:
            tc['strategyParams']=copy.deepcopy(strategy_params[index])
        if tef_function is not None:
            tc['teff_functionType']=tef_function
        if tef_params is not None:
            tc['teff_functionParams']=tuple(float(value) for value in tef_params[index])
        positions[symbol]=definition;trade_configs[code]=tc
    params['positions']=positions;params['tradeConfigurations']=trade_configs
    simulation=Simulation(path_project=str(_PROJECT),simulatorIndex=0,creationTime=first,
                          ipcA=fixture._MemoryIPC({}),**params)
    simulation.start()
    if simulation.getStatus()!='PROCESSING':
        raise AssertionError('CPU Simulation startup failed; status='+str(simulation.getStatus()))
    return simulation


def advance_cpu(simulation, symbols, timestamp, prices_for_bar):
    """Feed one real OHLC bar and run the original production fill/account loop."""
    timestamp=int(timestamp)
    for symbol,ohlc in zip(symbols,prices_for_bar):
        values=tuple(float(value) for value in ohlc)
        data=simulation._Simulation__data_raw[symbol]['kline']
        data[timestamp]=(timestamp,timestamp+59,*values,0,0.,0.,0.,0.,True,0)
        data.pop(timestamp-120,None)
    simulation._Simulation__handleKlines(timestamp)
    update=True
    for symbol in symbols:
        while True:
            simulation._Simulation__processTradeHandlers(symbol,timestamp)
            if not simulation._Simulation__processTrades(symbol,timestamp):
                break
            simulation._Simulation__updateAccount(timestamp)
            update=False
    if update:
        simulation._Simulation__updateAccount(timestamp)
    # These are the existing minute cleanup rules. Generic persistent orders
    # stay pending; MARKET examples normally have no pending request here.
    for symbol in symbols:
        position=simulation._Simulation__positions[symbol]
        request=position['_orderCreationRequest']
        if (request is not None and request['result'] is None and
                request.get('strategyID') in (None,'tef')):
            simulation._Simulation__removeOrder(request['orderCode'])
            position['_orderCreationRequest']=None
        position['_tradeHandlers'].clear()


def evaluate_cpu(simulation, timestamp, analyses):
    """Use actual Python strategy loading, decisions and handler conversion."""
    simulation._Simulation__handleAnalysisResults(int(timestamp),analyses)


def snapshot_cpu(simulation, symbols):
    """Return [cumulative trades, shared wallet, quantity per symbol]."""
    import numpy as np
    return np.asarray([len(simulation._Simulation__tradeLogs),
        simulation._Simulation__assets['USDT']['walletBalance'],
        *(simulation._Simulation__positions[symbol]['quantity'] for symbol in symbols)],dtype=np.float64)


def compare_trace(test,engine,tensors,configs,strategy,expected,sim,symbols):
    """Include minutes between the uninstrumented prefix checkpoints."""
    import numpy as np
    import torch
    trace=torch.empty(expected.shape,device='cuda',dtype=torch.float64)
    out=engine.evaluate(*tensors,configs,strategy=strategy,precision=64,
                        initial_balance=INITIAL_BALANCE,trace=trace)
    observed=trace.cpu().numpy()[:,[0,-1,*range(1,len(symbols)+1)]]
    different=np.flatnonzero((observed!=expected).any(axis=1))
    print('FP64_TRACE',strategy.name,symbols,len(expected),'different',len(different),flush=True)
    if len(different):
        row=int(different[0])
        print('TRACE_FIRST',row+1,expected[row].tolist(),observed[row].tolist(),flush=True)
    np.testing.assert_array_equal(expected,observed)
    test.assertEqual(out.field('margin_balance').item(),sim._Simulation__assets['USDT']['marginBalance'])
    for i,symbol in enumerate(symbols):
        for j,key in enumerate(('quantity','entryPrice','isolatedWalletBalance','allocatedBalance')):
            test.assertEqual(out.positions[0,i,j].item(),sim._Simulation__positions[symbol][key] or 0.,
                             symbol+' '+key)


def _positions_cpu(simulation, symbols):
    fields=('quantity','entryPrice','allocatedBalance','isolatedWalletBalance')
    return {symbol:{key:simulation._Simulation__positions[symbol][key] for key in fields}
            for symbol in symbols}


def _queued_cpu(simulation, symbols):
    fields=('type','side','orderType','sizeType','sizeValue','tefVal','price','timestamp','strategyID')
    return {symbol:[{key:handler.get(key) for key in fields}
                    for handler in simulation._Simulation__positions[symbol]['_tradeHandlers']]
            for symbol in symbols}


def _snapshot_gpu(result, symbols):
    values=result.positions[0].cpu().tolist()
    return {'core':[result.field('trade_count').item(),result.field('wallet_balance').item(),
                    *(row[0] for row in values)],
            'positions':{symbol:{'quantity':row[0],'entryPrice':row[1],
                                 'allocatedBalance':row[3],'isolatedWalletBalance':row[2]}
                         for symbol,row in zip(symbols,values)}}


def _structural_match(cpu, gpu):
    """Wallet remains strictly checked separately; refine fills and quantities."""
    return cpu[0]==gpu[0] and all(left==right for left,right in zip(cpu[2:],gpu[2:]))


def _refine_first_difference(name, symbols, times, prices, analysis, parameters,
                             recent, previous_match, stop, run_prefix):
    """Replay at most 60 transitions, retaining only the CPU's last 61 states."""
    records={record['bar']:record for record in recent}
    start=max(previous_match,stop-60)
    if start:
        prior_gpu=_snapshot_gpu(run_prefix(start),symbols)
        prior_source='evaluated_prefix'
    else:
        prior_gpu={'core':[0.,INITIAL_BALANCE,*([0.]*len(symbols))],
                   'positions':{symbol:{'quantity':0.,'entryPrice':0.,'allocatedBalance':0.,
                                        'isolatedWalletBalance':0.} for symbol in symbols}}
        prior_source='initial_state_contract'
    checked=0;report=None
    for bar in range(start+1,stop+1):
        record=records[bar]
        current_gpu=_snapshot_gpu(run_prefix(bar),symbols)
        checked+=1
        if not _structural_match(record['core'],current_gpu['core']):
            decision_bar=bar-1
            report={'strategy':name,'symbols':list(symbols),'previous_trade_quantity_match_bar':previous_match,
                'window_start':start,'window_end':stop,'checked_prefixes':checked,
                'first_bar':bar,'timestamp':int(times[bar]),'previous_timestamp':int(times[bar-1]),
                'cpu_before':{'core':records[bar-1]['core'],'positions':record['before']},
                'cpu_after':{'core':record['core'],'positions':record['after']},
                'gpu_before':prior_gpu,'gpu_before_source':prior_source,'gpu_after':current_gpu,
                'decision_bar':decision_bar,'decision_timestamp':int(times[decision_bar]),
                'queued_cpu_handlers':record['queued_handlers'],
                'decision_analysis':analysis[:,decision_bar].tolist(),
                'strategy_parameters':parameters.tolist(),
                'decision_ohlc':prices[:,decision_bar].tolist(),'execution_ohlc':prices[:,bar].tolist()}
            break
        prior_gpu=current_gpu;prior_source='evaluated_prefix'
    if report is None:
        report={'strategy':name,'symbols':list(symbols),'window_start':start,'window_end':stop,
                'checked_prefixes':checked,'first_bar':None,'reason':'checkpoint difference not reproduced'}
    print('GPU_PORTFOLIO_FIRST_TRANSITION '+json.dumps(_json_safe(report),allow_nan=False),flush=True)
    return report


def checkpoints(bars):
    """Every eligible prefix through 128 bars, then each 60 bars and the end."""
    if bars<2:
        raise ValueError('At least two bars are required')
    lengths=set(range(2,min(128,bars)+1))
    lengths.update(range(180,bars+1,60))
    lengths.add(bars)
    return tuple(length-1 for length in sorted(lengths))


def _json_safe(value):
    if isinstance(value,dict):return {str(key):_json_safe(item) for key,item in value.items()}
    if isinstance(value,(list,tuple)):return [_json_safe(item) for item in value]
    if isinstance(value,float) and not math.isfinite(value):return str(value)
    return value


def compare_paths(name, symbols, times, indices, expected, actual, errors = ()):
    """Print all-column exact diagnostics after the complete replay; return report."""
    import numpy as np
    expected=np.asarray(expected,dtype=np.float64)
    actual=np.asarray(actual,dtype=np.float64)
    names=('trades','wallet',*('quantity:'+symbol for symbol in symbols))
    unequal=expected!=actual
    differences=np.abs(expected-actual)
    differences=np.where(np.isfinite(differences),differences,np.inf)
    columns={}
    for column,key in enumerate(names):
        rows=np.flatnonzero(unequal[:,column])
        first=int(rows[0]) if len(rows) else None
        columns[key]={'mismatch_count':len(rows),'max_abs_error':float(differences[:,column].max()),
            'first_bar':int(indices[first]) if first is not None else None,
            'first_timestamp':int(times[indices[first]]) if first is not None else None,
            'first_cpu':float(expected[first,column]) if first is not None else None,
            'first_gpu':float(actual[first,column]) if first is not None else None,
            'final_cpu':float(expected[-1,column]),'final_gpu':float(actual[-1,column])}
    differing_rows=np.flatnonzero(unequal.any(axis=1))
    first=int(differing_rows[0]) if len(differing_rows) else None
    report={'strategy':name,'symbols':list(symbols),'bits':64,'bars':len(times),
        'initial_wallet':INITIAL_BALANCE,'checkpoints':len(indices),
        'mismatched_checkpoints':len(differing_rows),'mismatched_values':int(unequal.sum()),
        'columns':columns,'first_difference':None if first is None else {
            'bar':int(indices[first]),'timestamp':int(times[indices[first]]),
            'fields':list(names),'cpu':expected[first].tolist(),'gpu':actual[first].tolist()},
        'errors':list(errors)}
    print('GPU_PORTFOLIO_PARITY '+json.dumps(_json_safe(report),allow_nan=False),flush=True)
    return report


def _queue_target(simulation, symbols, timestamp, analysis, parameters):
    """Feed the common exposure signal to the unchanged TEF handler queue."""
    for index,symbol in enumerate(symbols):
        direction=float(analysis[index,0])
        target=min(1.,max(0.,float(analysis[index,1])*float(parameters[index,0])))
        if direction!=1:
            raise ValueError('The portfolio target fixture must be LONG-only')
        position=simulation._Simulation__positions[symbol]
        for action,side in (('EXIT','SELL'),('ENTRY','BUY')):
            position['_tradeHandlers'].append(dict(type=action,side=side,orderType='MARKET',
                tefVal=target,price=position['currentPrice'],strategyID='tef',timestamp=int(timestamp)))


@unittest.skipUnless(os.environ.get('ATM_PORTFOLIO_TEST')=='confirm','Opt-in offline portfolio parity')
class GPUPortfolioParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        import torch
        from gpu_portfolio_data import load_portfolio
        if not torch.cuda.is_available():
            raise unittest.SkipTest('CUDA is required; there is no CPU fallback')
        bars=int(os.environ.get('ATM_PORTFOLIO_PARITY_BARS','10080'))
        if bars<2:raise ValueError('ATM_PORTFOLIO_PARITY_BARS must be at least 2')
        cls.symbols,cls.times,cls.prices,cls.configs=load_portfolio(bars)
        if len(cls.symbols)<3 or len(cls.times)!=bars or cls.prices.shape!=(len(cls.symbols),bars,4):
            raise ValueError('Portfolio fixture must provide three symbols and the requested aligned bars')
        if cls.prices.dtype!=np.float64 or cls.times.dtype!=np.int64:
            raise ValueError('Portfolio fixture requires original float64 OHLC and int64 timestamps')
        if not np.all(np.diff(cls.times)==60):
            raise ValueError('Portfolio fixture must contain aligned contiguous one-minute bars')

    def _case(self, name, count):
        import numpy as np
        import torch
        from gpu_portfolio_data import inputs
        from research.core.simulation.gpu.engine import GPUSimulator
        from research.core.simulation.gpu.strategies import target_strategy,momentum_strategy

        symbols=tuple(self.symbols[:count]);prices=self.prices[:count]
        configs=[replace(config,allocation_ratio=1/count) for config in self.configs[:count]]
        analysis,parameters=inputs(name,symbols,self.times,prices)
        if analysis.dtype!=np.float64 or parameters.dtype!=np.float64 or parameters.shape[0]!=count:
            raise ValueError('Strategy fixture must supply float64 analysis and per-symbol parameters')
        if name=='momentum':
            options=[{'threshold':float(row[0]),'quantity':float(row[1])} for row in parameters]
            simulation=create_cpu(symbols,self.times,configs,strategy_type='example_momentum',strategy_params=options)
            strategy=momentum_strategy()
        else:
            simulation=create_cpu(symbols,self.times,configs)
            strategy=target_strategy()
        device_prices=torch.as_tensor(prices,device='cuda',dtype=torch.float64)
        device_analysis=torch.as_tensor(analysis,device='cuda',dtype=torch.float64)
        device_parameters=torch.as_tensor(parameters[None],device='cuda',dtype=torch.float64)
        engine=GPUSimulator();selected=checkpoints(len(self.times));selected_set=set(selected)
        expected,actual,errors=[],[],[]
        path=np.empty((len(self.times),count+2),dtype=np.float64)
        recent=deque(maxlen=61);previous_match=0;refined=False
        def run_prefix(bar):
            return engine.evaluate(device_prices[:,:bar+1],device_analysis[:,:bar+1],
                device_parameters,configs,strategy=strategy,precision=64,initial_balance=INITIAL_BALANCE)
        for index,stamp in enumerate(self.times):
            before=_positions_cpu(simulation,symbols)
            queued=_queued_cpu(simulation,symbols)
            advance_cpu(simulation,symbols,stamp,prices[:,index])
            recent.append({'bar':index,'core':snapshot_cpu(simulation,symbols).tolist(),
                           'before':before,'after':_positions_cpu(simulation,symbols),
                           'queued_handlers':queued})
            path[index]=recent[-1]['core']
            if index in selected_set:
                expected.append(recent[-1]['core'])
                try:
                    result=run_prefix(index)
                    actual.append([result.field('trade_count').item(),result.field('wallet_balance').item(),
                                   *result.positions[0,:,0].cpu().tolist()])
                except Exception as error:
                    errors.append({'bar':index,'timestamp':int(stamp),'type':type(error).__name__,
                                   'message':str(error),'traceback':traceback.format_exc() if not errors else None})
                    actual.append([float('nan')]*(2+count))
                else:
                    if _structural_match(expected[-1],actual[-1]):
                        previous_match=index
                    elif not refined:
                        refined=True
                        try:
                            _refine_first_difference(name,symbols,self.times,prices,analysis,parameters,
                                                     recent,previous_match,index,run_prefix)
                        except Exception as error:
                            detail={'strategy':name,'symbols':list(symbols),'window_end':index,
                                    'type':type(error).__name__,'message':str(error),
                                    'traceback':traceback.format_exc()}
                            print('GPU_PORTFOLIO_REFINEMENT_ERROR '+json.dumps(_json_safe(detail),allow_nan=False),flush=True)
            if name=='momentum':
                evaluate_cpu(simulation,stamp,{symbol:{'KLINE_CLOSEPRICE':float(prices[n,index,3])}
                                             for n,symbol in enumerate(symbols)})
            else:
                _queue_target(simulation,symbols,stamp,analysis[:,index],parameters)
        report=compare_paths(name,symbols,self.times,selected,expected,actual,errors)
        compare_trace(self,engine,(device_prices,device_analysis,device_parameters),
                      configs,strategy,path,simulation,symbols)
        self.assertFalse(errors,'GPU prefix errors; see GPU_PORTFOLIO_PARITY diagnostics')
        self.assertEqual(report['mismatched_values'],0,'Exact FP64 portfolio mismatch; see complete diagnostics')
        self.assertGreater(len(simulation._Simulation__tradeLogs),0,'Fixture did not exercise actual fills')

    def test_target(self):
        for count in (1,2,3):
            with self.subTest(symbol_count=count):self._case('target',count)

    def test_momentum(self):
        for count in (1,2,3):
            with self.subTest(symbol_count=count):self._case('momentum',count)
