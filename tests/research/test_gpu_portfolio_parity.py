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
               tef_function = None, tef_params = None, initial_balance=INITIAL_BALANCE):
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
                  considerSlippage=False)
    asset=params['assets']['USDT']
    asset.update(initialWalletBalance=initial_balance,allocationRatio=1,
                 assumedRatio=1,weightedAssumedRatio=len(symbols),
                 _positionSymbols=list(symbols),_positionSymbols_isolated=list(symbols),
                 _positionSymbols_crossed=[])
    template=copy.deepcopy(params['positions'][fixture._SYMBOL])
    tc_template=copy.deepcopy(params['tradeConfigurations'][template['tradeConfigurationCode']])
    positions,trade_configs={},{}
    for index,(symbol,config) in enumerate(zip(symbols,configs)):
        if not config.isolated or config.order_type!='MARKET':
            raise ValueError('Portfolio parity requires isolated MARKET settings')
        definition=copy.deepcopy(template)
        code='PORTFOLIO_'+str(index)
        definition.update(isolated=True,leverage=config.leverage,assumedRatio=config.allocation_ratio,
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
        tc.update(isolated=True,leverage=config.leverage,orderType='MARKET',orderOffset=None,
                  direction='BOTH',fullStopLossImmediate=config.fsl_immediate,fullStopLossClose=config.fsl_close,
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


def _nna_consumption_fixture():
    """A test-only strategy/model supplied at loader boundaries, never installed."""
    import torch
    from common.neural_networks.inference import createModel
    from common.trade_strat.strategy import TradingStrategy, TradeHandler
    from research.core.simulation.gpu.strategies import CUDAStrategy
    from research.core.simulation.gpu.strategy_registry import FeatureSpec, StrategySpec
    name = 'offline_nna_consumer'
    class Consumer(TradingStrategy):
        contextScope = 'SYMBOL'
        def evaluate(self, context, configuration, state):
            parameters = configuration.strategyParams
            score = context.analysis.get('1_NNA_0_NNA')
            signal = 0 if score is None else (1 if score >= parameters['threshold'] else
                                              -1 if score <= -parameters['threshold'] else 0)
            state.update(score=score, signal=signal, timestamp=float(context.timestamp))
            if context.orders.get(context.symbol) is not None:
                return ()
            quantity = context.position['quantity']
            if quantity:
                if signal and (quantity > 0) != (signal > 0):
                    return (TradeHandler('CLEAR', 'SELL' if quantity > 0 else 'BUY', 'QUANTITY',
                                         abs(quantity), reduceOnly=True),)
                return ()
            return () if not signal else (TradeHandler('ENTRY', 'BUY' if signal > 0 else 'SELL',
                                                       'QUANTITY', parameters['quantity']),)
    source = '''
__device__ void strategy_intent(const real* prices,const real* analysis,const real* p,
 real* state,int symbol,int t,int bars,int features,const AccountSnapshot* account,OrderIntent* order){
 const real* a=analysis+((long long)symbol*bars+t)*features;
 real score=a[0];int signal=isnan(score)?0:(score>=p[0]?1:(score<=-p[0]?-1:0));
 state[0]=score;state[1]=signal;state[2]=a[1]+p[2];
 if(account->pending_action!=0)return;
 if(account->quantity!=0){
  if(signal!=0&&((account->quantity>0)!=(signal>0))){order->action=2;
   order->direction=account->quantity>0?-1:1;order->quantity=fabs(account->quantity);}
 }else if(signal!=0){order->action=1;order->direction=signal;order->quantity=p[1];}
}'''
    strategy = CUDAStrategy(name, source, 3, 2, 3, contract='intent')
    spec = StrategySpec(name, lambda project: strategy, ('threshold', 'quantity', 'origin'),
        (FeatureSpec('1_NNA_0_NNA', 1, 'indicator', 'NNA', 'NNA', (('analysisCode', 'NNA_0'),),
                     closed=False, linearized=True),
         FeatureSpec('timestamp', 0, 'timestamp', 0, closed=False)))
    metadata = dict(formatVersion=2, neuralNetworkType='MLP', analysisScope='interval', nKlines=8,
        hiddenSize=8, device='cpu', revision='offline-nna-consumption-419', neuralNetworkCode='offline_nna_fixture',
        inputs=[dict(source='raw', target='kline', field='CLOSEPRICE', normalization='minmax'),
                dict(source='analysis', target='EMA_0', field='EMA', intervalID=1, normalization='minmax'),
                dict(source='analysis', target='PSAR_0', field='DCC', intervalID=1, normalization='maxabs')])
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(419)
        metadata['stateDict'] = createModel(metadata).state_dict()
    def decoder(state, metadata, timestamp):
        return {'strategyState': {name: {'score': None if math.isnan(state[0]) else state[0],
                                        'signal': int(state[1]), 'timestamp': state[2]}}}
    return Consumer, spec, metadata, decoder


def _field_iteration_strategy(width):
    """Test the existing callback ABI's declared field count and row stride."""
    from research.core.simulation.gpu.strategies import CUDAStrategy
    source = '''
__device__ void strategy_step(const real* prices,const real* analysis,const real* p,
 real* state,int symbol,int t,int bars,int features,real* direction,real* target){
 const real* row=analysis+((long long)symbol*bars+t)*features;real total=0;
 for(int k=0;k<features;k++)total+=row[k];
 state[0]=total;*direction=1;*target=fmin((real)1,fmax((real)0,total*p[0]));
}'''
    return CUDAStrategy('field_iteration_' + str(width), source, 1, width, 1,
                        strategy_parameter_indices=(0,))


class MixedStrategyLayoutTests(unittest.TestCase):
    def test_repeated_callbacks_share_only_identical_wrappers_and_preserve_source_factory_calls(self):
        from research.core.simulation.gpu.engine import SymbolConfig
        from research.core.simulation.gpu.mixed_strategies import mixed_strategy
        from data.common.trading_strategies.example_momentum.gpu import momentum_strategy
        from research.core.simulation.gpu.strategy_precision import require_strategy_precision
        narrow = _field_iteration_strategy(2)
        wide = replace(narrow,feature_count=3,state_size=2)
        repeated = mixed_strategy((narrow,wide)*25,(SymbolConfig(),)*50)
        for bits in (32,64):
            self.assertEqual(require_strategy_precision(repeated,bits).count('::strategy_step('),2)
        momentum = mixed_strategy((momentum_strategy(),)*4,
            (SymbolConfig(order_type='MARKET'),SymbolConfig(order_type='LIMIT'))*2)
        self.assertEqual(momentum.source.count('::strategy_intent_tracked('),2)
        self.assertIn('intent.order_type=0;',momentum.source)
        self.assertIn('intent.order_type=1;',momentum.source)
        calls = []
        def mutable_factory(original):
            calls.append(original)
            return narrow.source+'\n// source revision '+str(len(calls))
        dynamic = replace(narrow,fp16_source=mutable_factory)
        selected = mixed_strategy((dynamic,)*4,(SymbolConfig(),)*4)
        self.assertEqual(calls,[])
        for bits in (32,64):
            self.assertEqual(require_strategy_precision(selected,bits).count('::strategy_step('),1)
            self.assertEqual(calls,[])

    def test_target_tracker_callback_dispatch_does_not_depend_on_registered_name(self):
        from research.core.simulation.gpu.engine import SymbolConfig
        from research.core.simulation.gpu.mixed_strategies import mixed_strategy
        original = _field_iteration_strategy(2)
        tracked = replace(original, name='custom_tracked_target',target_tracker_callback='record_target',
            source=original.source + """
__device__ void record_target(const real* prices,const real* analysis,const real* p,
 real* state,int symbol,int t,int bars,int features,real* direction,real* target,real* tracker){
 strategy_step(prices,analysis,p,state,symbol,t,bars,features,direction,target);
 tracker[0]=state[0];tracker[1]=*direction;tracker[2]=*target;
}
""")
        for name in ('custom_tracked_target','renamed_target','PATHFINDER'):
            descriptor = replace(tracked,name=name)
            mixed = mixed_strategy((descriptor,original),(SymbolConfig(),)*2)
            self.assertIn('::record_target(',mixed.source)
            self.assertNotIn('state[3]+parameters[1]',mixed.source)
            self.assertEqual(mixed.symbol_strategies[0].state_size,1)

    def test_mixed_layout_preserves_component_dimensions_and_keeps_adjusted_pointers_in_bounds(self):
        from research.core.simulation.gpu.engine import SymbolConfig
        from research.core.simulation.gpu.mixed_strategies import analysis_layout, mixed_strategy
        from data.common.trading_strategies.example_momentum.gpu import momentum_strategy
        for widths in ((1, 3, 2), (4, 1, 1), (1, 1, 5), (2, 2, 2)):
            components = tuple(_field_iteration_strategy(width) for width in widths)
            head, offsets, capacity = analysis_layout(components)
            for index, (width, offset) in enumerate(zip(widths, offsets)):
                self.assertGreaterEqual(head + offset - index * width, 0)
                self.assertLessEqual(head + offset + width, capacity)
            self.assertLessEqual(capacity, len(widths) * max(widths))
            mixed = mixed_strategy(components, (SymbolConfig(),) * len(components))
            self.assertEqual(mixed.contract, 'target')
            self.assertEqual(mixed.feature_count, max(widths))
            self.assertEqual(mixed.symbol_strategies, components)
        mixed = mixed_strategy((_field_iteration_strategy(2), momentum_strategy()), (SymbolConfig(),) * 2)
        self.assertEqual(mixed.contract, 'orders')
        self.assertEqual(mixed.parameter_count, 2)
        self.assertEqual(mixed.max_handlers, 1)


class MixedStrategyCUDARegressionTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('ATM_RESEARCH_DISPATCH_AB')=='confirm','Opt-in CUDA compilation comparison')
    def test_installed_50_symbol_dispatch_compilation(self):
        """Separate fresh CUDA source compilation from warm account processing."""
        import subprocess
        import sys
        import time
        import types
        import torch
        from common.trade_strat.teffunctions import TEFFUNCTIONS_DESCRIPTORS
        from research.core.simulation.gpu import mixed_strategies, runtime
        from research.core.simulation.gpu.strategy_registry import load_registry
        from research.core.simulation.gpu.engine import GPUSimulator, SymbolConfig
        from test_gpu_analysis import marketRows
        previous = types.ModuleType(mixed_strategies.__package__ + '.historical_dispatch')
        previous.__package__ = mixed_strategies.__package__
        content = subprocess.check_output(['git','show','3d97aee:src/research/core/simulation/gpu/mixed_strategies.py'],
            cwd=_PROJECT).decode('utf-8-sig')
        exec(compile(content,'3d97aee/mixed_strategies.py','exec'),previous.__dict__)
        registry = load_registry(_PROJECT)
        names = tuple(sorted(set(TEFFUNCTIONS_DESCRIPTORS).intersection(registry.names()))) + ('example_momentum',)
        self.assertIn('PATHFINDER',names)
        models = {name:registry.resolve(name).build(_PROJECT) for name in names}
        symbols, bars = 50, 240
        rows = marketRows(bars)['kline']
        prices = torch.tensor([[row[2:6] for row in rows.values()]]*symbols,device='cuda',dtype=torch.float64)
        stamps = torch.tensor(tuple(rows),device='cuda',dtype=torch.int64)
        configs = tuple(SymbolConfig(allocation_ratio=1/symbols,quantity_precision=4,isolated=i%2==0)
                        for i in range(symbols))
        assigned = [names[i%len(names)] for i in range(symbols)]
        components = [models[name] for name in assigned]
        width = max(s.feature_count for s in components)
        analysis = torch.full((symbols,bars,width),.125,device='cuda',dtype=torch.float64)
        params = torch.zeros((1,symbols,max(s.parameter_count for s in components)),device='cuda',dtype=torch.float64)
        for i,name in enumerate(assigned):
            values = ([.001,.1] if name=='example_momentum' else
                      [field['defaultValue'] for field in TEFFUNCTIONS_DESCRIPTORS[name]])
            params[0,i,:len(values)] = torch.tensor(values,device='cuda',dtype=torch.float64)
            if name=='example_momentum':
                analysis[i,:,0] = stamps
        reference = None
        for label,module in (('3d97aee',previous),('current',mixed_strategies)):
            strategy = module.mixed_strategy(components,configs)
            spans = []
            def trace(frame,event,arg):
                if event=='call' and frame.f_code is runtime._Runtime._compile_ptx.__code__:
                    tick = time.perf_counter()
                    frame.f_trace_lines = False
                    def end(frame,event,arg):
                        if event=='return':
                            spans.append((frame.f_locals['name'],time.perf_counter()-tick))
                        return end
                    return end
            elapsed = []
            for iteration in range(3):
                torch.cuda.synchronize()
                tick = time.perf_counter()
                old = sys.gettrace()
                if not iteration:
                    sys.settrace(trace)
                try:
                    result = GPUSimulator().evaluate(prices,analysis,params,configs,strategy=strategy,
                        precision=64,record_events=True,timestamps=stamps,initial_balance=INITIAL_BALANCE)
                    torch.cuda.synchronize()
                finally:
                    sys.settrace(old)
                elapsed.append(time.perf_counter()-tick)
                actual = [result.stats,result.positions,result.account_history,result.event_states,
                          result.events[result.events[...,0]!=0]]
                if reference is None:
                    reference = actual
                else:
                    torch.testing.assert_close(actual,reference,rtol=0,atol=0,equal_nan=True)
            print('MIXED_DISPATCH_AB',json.dumps(dict(version=label,strategies=names,bars=bars,symbols=symbols,
                wrapper_bytes=len(strategy.source.encode()),seconds=elapsed,compile=spans,
                trade_count=len(result.fill_events()))),flush=True)

    def setUp(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('Actual CUDA is required')

    def test_grouped_target_intent_orders_match_unshared_callbacks_in_all_precisions_and_record_modes(self):
        import torch
        from research.core.simulation.gpu.engine import GPUSimulator, SymbolConfig
        from research.core.simulation.gpu.mixed_strategies import mixed_strategy
        from data.common.trading_strategies.example_momentum.gpu import momentum_strategy
        from research.core.simulation.gpu.strategies import CUDAStrategy
        from research.core.simulation.gpu.strategy_precision import require_strategy_precision
        from test_gpu_analysis import marketRows
        source = '''
__device__ void strategy_orders(const real* prices,const real* analysis,const real* parameters,
 real* state,int symbol,int t,int bars,int features,const AccountSnapshot* account,OrderIntent* handlers,int* count){
 *count=0;state[0]+=1;
 OrderIntent intent={};intent.direction=1;intent.order_type=1;intent.price=account->current_price;
 if(state[0]==1){intent.action=1;intent.quantity=parameters[0];}
 else if(t==bars-1&&account->quantity!=0){intent.action=2;intent.quantity=fabs(account->quantity);intent.reduce_only=1;intent.order_type=0;}
 else return;
 handlers[0]=intent;*count=1;
}'''
        orders = CUDAStrategy('compilation_orders_fixture',source,1,1,1,contract='orders',max_handlers=2)
        narrow = _field_iteration_strategy(2)
        wide = replace(narrow,feature_count=3)
        components = (narrow,wide)*2+(momentum_strategy(),)*2+(orders,)*2
        configs = tuple(SymbolConfig(allocation_ratio=1/8,market_fee=0,limit_fee=0,quantity_precision=4,
                                     order_type='LIMIT' if index in (4,5) else 'MARKET') for index in range(8))
        grouped = mixed_strategy(components,configs)
        # Distinct comments prevent namespace/wrapper sharing while preserving
        # every original callback expression, ABI and reporting metadata.
        unshared = mixed_strategy(tuple(replace(value,source=value.source+'\n// symbol '+str(index))
            for index,value in enumerate(components)),configs)
        self.assertEqual(grouped.source.count('::strategy_step('),2)
        self.assertEqual(unshared.source.count('::strategy_step('),4)
        self.assertEqual(grouped.source.count('::strategy_orders('),1)
        self.assertEqual(unshared.source.count('::strategy_orders('),2)
        bars = 9
        rows = marketRows(bars)['kline']
        for bits in (16,32,64):
            dtype = torch.float64 if bits==64 else torch.float32
            prices = torch.tensor([[row[2:6] for row in rows.values()]]*8,dtype=dtype,device='cuda')
            analysis = torch.full((8,bars,3),.125,dtype=dtype,device='cuda')
            analysis[4:6,:,0] = torch.arange(bars,dtype=dtype,device='cuda')*60
            parameters = torch.tensor([[[.125,0.]]*4+[[.001,.05]]*2+[[.125,0.]]*2],dtype=dtype,device='cuda')
            timestamps = torch.arange(bars,dtype=torch.int64,device='cuda')*60+1704067200
            liquidity = torch.tensor([[[2.,1.,0.]]*bars]*8,dtype=torch.float64,device='cuda')
            for recorded in (False,True):
                with self.subTest(engine_precision=(32 if bits==16 else bits),analysis_precision=bits,strategy_parameter_precision=bits,recorded=recorded):
                    def evaluate(strategy):
                        return GPUSimulator().evaluate(prices,analysis,parameters,configs,strategy=strategy,
                            engine_precision=(32 if bits==16 else bits),analysis_precision=bits,strategy_parameter_precision=bits,record_events=recorded,timestamps=timestamps,
                            partial_limit_fills=True,liquidity=liquidity)
                    expected,actual = evaluate(unshared),evaluate(grouped)
                    self.assertGreater(actual.field('trade_count').item(),0)
                    for field in ('stats','positions'):
                        torch.testing.assert_close(getattr(actual,field),getattr(expected,field),rtol=0,atol=0,equal_nan=True)
                    if recorded:
                        for field in ('events','account_history'):
                            torch.testing.assert_close(getattr(actual,field),getattr(expected,field),rtol=0,atol=0,equal_nan=True)
                        active = (actual.events[...,0]!=0).any(dim=-1)
                        for field in ('event_states','event_tracker'):
                            torch.testing.assert_close(getattr(actual,field)[active],getattr(expected,field)[active],rtol=0,atol=0,equal_nan=True)

    def test_mixed_callbacks_iterate_only_their_declared_fields_all_precisions(self):
        import torch
        from research.core.simulation.gpu.engine import GPUSimulator, SymbolConfig
        from research.core.simulation.gpu.mixed_strategies import mixed_strategy
        components = tuple(_field_iteration_strategy(width) for width in (1, 3, 2))
        configs = tuple(SymbolConfig(allocation_ratio=1/3, market_fee=0, limit_fee=0, quantity_precision=4)
                        for _ in components)
        strategy = mixed_strategy(components, configs)
        for precision in (16, 32, 64):
            with self.subTest(engine_precision=(32 if precision==16 else precision),analysis_precision=precision,strategy_parameter_precision=precision):
                dtype = torch.float64 if precision == 64 else torch.float32
                prices = torch.full((3, 6, 4), 100., dtype=dtype, device='cuda')
                analysis = torch.full((3, 6, 3), 1000., dtype=dtype, device='cuda')
                for index, component in enumerate(components):
                    analysis[index, :, :component.feature_count] = .125
                candidates = torch.full((1, 3, 1), .125, dtype=dtype, device='cuda')
                result = GPUSimulator().evaluate(prices, analysis, candidates, configs,
                    strategy=strategy, engine_precision=(32 if precision==16 else precision),analysis_precision=precision,strategy_parameter_precision=precision, record_events=True)
                self.assertGreater(result.field('trade_count').item(), 0)
                self.assertEqual(result.event_states[1, :, 0].cpu().tolist(), [.125, .375, .25])
                self.assertTrue(bool(torch.isfinite(result.stats).all()))

    def test_mixed_target_intent_continuation_matches_whole_execution_all_precisions(self):
        import torch
        from research.core.simulation.gpu.engine import GPUSimulator, SymbolConfig
        from research.core.simulation.gpu.mixed_strategies import mixed_strategy
        from data.common.trading_strategies.example_momentum.gpu import momentum_strategy
        from test_gpu_analysis import marketRows
        components = (_field_iteration_strategy(2), momentum_strategy())
        configs = tuple(SymbolConfig(allocation_ratio=.5, market_fee=0, limit_fee=0,
                                     price_precision=5, quantity_precision=4) for _ in components)
        strategy = mixed_strategy(components, configs)
        market = marketRows(17)['kline']
        for precision in (16, 32, 64):
            with self.subTest(engine_precision=(32 if precision==16 else precision),analysis_precision=precision,strategy_parameter_precision=precision):
                dtype = torch.float64 if precision == 64 else torch.float32
                prices = torch.tensor([[row[2:6] for row in market.values()]] * 2, dtype=dtype, device='cuda')
                analysis = torch.full((2, 17, 2), .25, dtype=dtype, device='cuda')
                analysis[1, :, 0] = torch.arange(17, device='cuda', dtype=dtype) * 60
                analysis[1, :, 1] = 1000.
                parameters = torch.tensor([[[.5, 0.], [.001, .05]]], dtype=dtype, device='cuda')
                times = torch.arange(17, device='cuda', dtype=torch.int64) * 60 + 1704067200
                simulator = GPUSimulator()
                whole = simulator.evaluate(prices, analysis, parameters, configs, strategy=strategy,
                    engine_precision=(32 if precision==16 else precision),analysis_precision=precision,strategy_parameter_precision=precision, record_events=True, timestamps=times)
                previous, begin, events, histories, states, trackers = None, 0, [], [], [], []
                for end in (2, 6, 11, 17):
                    result = simulator.evaluate(prices[:, begin:end], analysis[:, begin:end], parameters, configs,
                        strategy=strategy, engine_precision=(32 if precision==16 else precision),analysis_precision=precision,strategy_parameter_precision=precision, record_events=True, timestamps=times[begin:end],
                        continuation=previous, return_continuation=end != 17)
                    overlap = int(begin != 0)
                    event = result.events[overlap:].clone()
                    active = event[..., 0] != 0
                    event[..., 1][active] += begin
                    events.append(event)
                    histories.append(result.account_history[overlap:])
                    states.append(result.event_states[overlap:])
                    trackers.append(result.event_tracker[overlap:])
                    previous, begin = result.continuation, end - 1
                torch.testing.assert_close(result.stats, whole.stats, rtol=0, atol=0, equal_nan=True)
                torch.testing.assert_close(result.positions, whole.positions, rtol=0, atol=0, equal_nan=True)
                torch.testing.assert_close(torch.cat(histories), whole.account_history, rtol=0, atol=0, equal_nan=True)
                observed = torch.cat(events)
                torch.testing.assert_close(observed, whole.events, rtol=0, atol=0, equal_nan=True)
                filled = (whole.events[..., 0] != 0).any(dim=-1)
                torch.testing.assert_close(torch.cat(states)[filled], whole.event_states[filled], rtol=0, atol=0, equal_nan=True)
                torch.testing.assert_close(torch.cat(trackers)[filled], whole.event_tracker[filled], rtol=0, atol=0, equal_nan=True)

    def test_mixed_fp16_parameter_validation_uses_each_component_columns(self):
        import torch
        from research.core.simulation.gpu.engine import GPUSimulator, SymbolConfig
        from research.core.simulation.gpu.mixed_strategies import mixed_strategy
        from data.common.trading_strategies.example_momentum.gpu import momentum_strategy
        configs = (SymbolConfig(allocation_ratio=.5),) * 2
        strategy = mixed_strategy((_field_iteration_strategy(2), momentum_strategy()), configs)
        prices = torch.full((2, 3, 4), 100., dtype=torch.float32, device='cuda')
        analysis = torch.full((2, 3, 2), .125, dtype=torch.float32, device='cuda')
        analysis[1, :, 0] = torch.arange(3, dtype=torch.float32, device='cuda') * 60
        # Padding is finite but outside half range; the other component does not
        # consume this column. Momentum's quantity also remains protected FP32.
        parameters = torch.tensor([[[.125, 1.e9], [.001, 1.e9]]], dtype=torch.float32, device='cuda')
        GPUSimulator().evaluate(prices, analysis, parameters, configs, strategy=strategy, engine_precision=32,analysis_precision=16,strategy_parameter_precision=16)
        invalid = parameters.clone()
        invalid[0, 1, 0] = 0
        with self.assertRaisesRegex(ValueError, 'positive'):
            GPUSimulator().evaluate(prices, analysis, invalid, configs, strategy=strategy, engine_precision=32,analysis_precision=16,strategy_parameter_precision=16)
        invalid[0, 1, 0] = 1.e-9
        with self.assertRaisesRegex(ValueError, 'underflows'):
            GPUSimulator().evaluate(prices, analysis, invalid, configs, strategy=strategy, engine_precision=32,analysis_precision=16,strategy_parameter_precision=16)
        invalid = parameters.clone()
        invalid[0, 0, 0] = 1.e9
        with self.assertRaisesRegex(ValueError, 'overflows'):
            GPUSimulator().evaluate(prices, analysis, invalid, configs, strategy=strategy, engine_precision=32,analysis_precision=16,strategy_parameter_precision=16)


class ResearchLegacyNNAStreamingTests(unittest.TestCase):
    def test_original_v1_six_column_cpu_generators_match_gpu_streaming_exact_all_networks(self):
        import importlib
        import torch
        from common import auxiliaries, constants
        from common.market_data import aggregators
        from common.neural_networks.inference import createModel
        from research.core.simulation.nna_inference import create_research_inference_model
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from research.core.simulation.gpu.streaming import StreamingAnalysis, supports_streaming
        from test_gpu_analysis import PRECISIONS, marketRows
        if not torch.cuda.is_available():
            self.skipTest('Actual CUDA is required')
        original = importlib.import_module('data.common.market-analysis.neural_network_analysis.analysis')
        intervals = (0, 1, 2)
        for network in ('MLP', 'CNN', 'RNN'):
            metadata = dict(formatVersion=1, neuralNetworkType=network, nKlines=4, hiddenSize=5, device='cuda')
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(7149)
                metadata['stateDict'] = createModel(metadata).state_dict()
            cpu = create_research_inference_model(metadata, device='cpu', precision=32)
            gpu = create_research_inference_model(metadata, device='cuda', precision=32)
            self.assertEqual(cpu.getDevice(), 'cpu')
            self.assertEqual(torch.device(gpu.getDevice()).type, 'cuda')
            self.assertIsNone(cpu.getInputs())
            self.assertIsNone(gpu.getInputs())
            for edge_cases in (False, True):
                with self.subTest(network=network, edge_cases=edge_cases):
                    raw = marketRows(145)
                    if edge_cases:
                        for index in (0, 19, 20, 83):
                            row = raw['kline'][index * 60]
                            row[2:11] = [None] * 9
                            row[12] = constants.FORMATTEDDATATYPE_DUMMY
                        for index in range(35, 45):
                            raw['kline'][index * 60][7] = raw['kline'][index * 60][9] = 0.
                        for index in range(45, 66):
                            raw['kline'][index * 60][2:6] = [100.] * 4
                        # Exercise an initial partial higher candle, without
                        # filling a missing minute or modifying a generator.
                        raw = {target: {stamp + 60: [row[0] + 60, row[1] + 60, *row[2:]]
                                        for stamp, row in table.items()} for target, table in raw.items()}
                    features = tuple(FeatureSpec('legacy_' + str(interval), interval, 'indicator', 'NNA', 'NNA',
                        (('nnCode', 'legacy'), ('alpha', .5), ('beta', 2)), closed=False) for interval in intervals)
                    specs = {'TEST': features}
                    self.assertTrue(supports_streaming(specs, models={'legacy': gpu}, precision=64))
                    aggregated = {interval: {} for interval in intervals}
                    completed = {interval: {} for interval in intervals}
                    records = {interval: {} for interval in intervals}
                    expected = []
                    for timestamp in raw['kline']:
                        values = []
                        for interval in intervals:
                            opening = auxiliaries.getNextIntervalTickTimestamp(interval, timestamp, nTicks=0)
                            aggregators.aggregator_kline(raw['kline'], aggregated[interval], completed[interval],
                                timestamp, opening, interval, PRECISIONS)
                            original.generate(intervalID=interval, timestamp=opening, klines=aggregated[interval],
                                neuralNetworks={'legacy': cpu}, nnCode='legacy', alpha=.5, beta=2,
                                analysisResults=records[interval])
                            value = records[interval][opening]['NNA']
                            values.append(float('nan') if value is None else value)
                        expected.append(values)
                    reference = torch.tensor([expected], dtype=torch.float64)
                    self.assertTrue(bool(torch.isfinite(reference).any()))
                    self.assertTrue(bool(torch.isnan(reference[:, :3, 0]).all()))
                    if edge_cases:
                        self.assertTrue(bool((reference[:, :, 0] == 0).any()))
                    stream = StreamingAnalysis({'TEST': PRECISIONS}, specs, precision=64, models={'legacy': gpu})
                    whole = StreamingAnalysis({'TEST': PRECISIONS}, specs, precision=64, models={'legacy': gpu})
                    try:
                        actual = whole.prepare({'TEST': raw}).features
                        parts, begin = [], 0
                        times = tuple(raw['kline'])
                        for end in (1, 3, 7, 13, 20, 31, 64, 145):
                            chunk = {target: {stamp: table[stamp] for stamp in times[begin:end]}
                                     for target, table in raw.items()}
                            parts.append(stream.prepare({'TEST': chunk}).features)
                            begin = end
                        chunked=torch.cat(parts,dim=1)
                        torch.testing.assert_close(chunked,actual,rtol=0,atol=0,equal_nan=True)
                        observed=actual.cpu()
                        same=(observed==reference)|(observed.isnan()&reference.isnan())
                        finite=observed.isfinite()&reference.isfinite()
                        import json
                        print('RESEARCH_NNA_LEGACY_FP32 '+json.dumps(dict(network=network,edge_cases=edge_cases,
                            mismatches=int((~same).sum()),mismatch_ratio=float((~same).sum())/same.numel(),
                            maximum=float((observed[finite]-reference[finite]).abs().max()) if bool(finite.any()) else 0.,
                            original_gpu_chunks_equal=True)),flush=True)
                        torch.testing.assert_close(observed,reference,rtol=0,atol=0,equal_nan=True)
                    finally:
                        stream.clear()
                        whole.clear()


class _StrategyMarketObservation:
    """Read actual decisions and CUDA inputs/results through sys.monitoring."""
    def __init__(self, simulation, device, specs):
        self.simulation, self.device, self.specs = simulation, device, specs
        self.records, self.inputs, self.accounts, self.positions = {}, {}, {}, None
        self.closed_values = {}

    def _cpu_inputs(self, symbol, analysis):
        from common import constants
        spec = self.specs[symbol]
        definition = self.simulation._Simulation__positions_def[symbol]
        parameters = self.simulation._Simulation__analyzers[definition['currencyAnalysisConfigurationCode']]['analysisParams']
        selected, raw = {}, {}
        for feature in spec.features:
            if feature.source == 'timestamp':
                continue
            if feature.name in analysis:
                key = feature.name
            elif feature.source == 'closed':
                key = 'CLOSED_' + str(feature.interval)
            elif feature.source == 'kline' and feature.interval == constants.KLINTERVAL:
                matches = [name[len('KLINDEX_'):] for name, value in vars(constants).items()
                           if name.startswith('KLINDEX_') and value == feature.field]
                if len(matches) != 1:
                    raise AssertionError('CPU kline input is ambiguous: ' + feature.name)
                key = 'KLINE_' + matches[0]
            elif feature.source == 'indicator':
                requested = dict(feature.parameters).get('analysisCode')
                codes = [code for code in parameters.get(feature.interval, {})
                         if code.split('_')[0] == feature.analysis and (requested is None or code == requested)]
                if len(codes) != 1:
                    raise AssertionError('CPU analysis input is ambiguous: ' + feature.name)
                prefix = str(feature.interval) + '_' + codes[0] + '_'
                keys = [name for name in analysis if name.startswith(prefix) and
                        name[len(prefix):].replace('_', '') == str(feature.field).replace('_', '')]
                if len(keys) != 1:
                    raise AssertionError('CPU linearized input is missing or ambiguous: ' + feature.name)
                key = keys[0]
            else:
                raise AssertionError('No actual CPU input binding: ' + feature.name)
            raw[feature.name] = analysis[key]
            if feature.closed and feature.source in ('indicator', 'kline'):
                # Compare the declared completed-bar view, while separately
                # preserving the actual forming argument passed to the CPU TEF.
                held_key = symbol, feature.name
                if analysis['CLOSED_' + str(feature.interval)]:
                    self.closed_values[held_key] = raw[feature.name]
                selected[feature.name] = self.closed_values.get(held_key)
            else:
                selected[feature.name] = raw[feature.name]
        return selected, raw

    def _start(self, code, offset):
        from test_gpu_tef_parity import _TEFMarketObservation
        frame = _TEFMarketObservation._frame(code)
        values = frame.f_locals
        if self.device == 'CPU':
            symbol, timestamp = values['symbol'], int(values['timestamp'])
            asset = self.simulation._Simulation__assets['USDT']
            position = self.simulation._Simulation__positions[symbol]
            spec = self.specs[symbol]
            selected, raw = self._cpu_inputs(symbol, values['analysis'])
            self.pending = dict(symbol=symbol, timestamp=timestamp, analysis=selected, raw_analysis=raw,
                reset=not bool(values['tracker'].get('teff_model')),
                account=[asset[key] for key in ('walletBalance', 'marginBalance', 'commitmentRate', 'riskLevel')],
                quantity=position['quantity'])
        else:
            self.times = tuple(values['timestamps'].detach().cpu().tolist())
            self.overlap = int(values['continuation'] is not None)
            data = values['analysis'].detach().cpu().tolist()
            for symbol, rows in zip(self.specs, data):
                for timestamp, row in zip(self.times, rows):
                    self.inputs[(symbol, int(timestamp))] = row

    def _return(self, code, offset, result):
        from test_gpu_tef_parity import _TEFMarketObservation
        if self.device == 'CPU':
            if code is not self.code:
                self.pending['decision'] = result
                return
            tracker = _TEFMarketObservation._frame(code).f_locals['tracker']
            record = self.pending
            spec = self.specs[record['symbol']]
            record.update(handlers=tuple(result), state=copy.deepcopy(tracker.get('teff_model', {})
                if spec.tef_function_type is not None else tracker.get('strategyState', {}).get(spec.name, {})))
            self.records.setdefault(record['symbol'], []).append(record)
        else:
            for timestamp, row in zip(self.times[self.overlap:], result.account_history.detach().cpu().tolist()[self.overlap:]):
                self.accounts[int(timestamp)] = row
            self.positions = result.positions[0].detach().cpu().tolist()

    def __enter__(self):
        import sys
        from common.trade_strat.strategy import evaluateTradingDecision
        from common.trade_strat.teffunctions import TEFFUNCTIONS_GET_TEF
        from research.core.simulation.gpu.engine import GPUSimulator
        monitor = getattr(sys, 'monitoring', None)
        if monitor is None:
            raise RuntimeError('Actual strategy observation requires Python sys.monitoring')
        self.slot = next((slot for slot in range(5, -1, -1) if monitor.get_tool(slot) is None), None)
        if self.slot is None:
            raise RuntimeError('No free strategy observation slot')
        self.code = evaluateTradingDecision.__code__ if self.device == 'CPU' else GPUSimulator.evaluate.__code__
        self.extra_codes = tuple({TEFFUNCTIONS_GET_TEF[spec.tef_function_type].__code__
            for spec in self.specs.values() if self.device == 'CPU' and spec.tef_function_type is not None})
        monitor.use_tool_id(self.slot, 'Offline actual-strategy parity')
        try:
            monitor.register_callback(self.slot, monitor.events.PY_START, self._start)
            monitor.register_callback(self.slot, monitor.events.PY_RETURN, self._return)
            monitor.set_local_events(self.slot, self.code, monitor.events.PY_START | monitor.events.PY_RETURN)
            for code in self.extra_codes:
                monitor.set_local_events(self.slot, code, monitor.events.PY_RETURN)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *error):
        import sys
        monitor = sys.monitoring
        monitor.set_local_events(self.slot, self.code, 0)
        for code in self.extra_codes:
            monitor.set_local_events(self.slot, code, 0)
        monitor.register_callback(self.slot, monitor.events.PY_START, None)
        monitor.register_callback(self.slot, monitor.events.PY_RETURN, None)
        monitor.free_tool_id(self.slot)


class _NNAStageObservation:
    """Bounded read-only snapshots of actual inference, never a replacement."""
    def __init__(self, simulation, device, start, offset, count):
        self.simulation, self.device = simulation, device
        self.begin, self.end = start + offset * 60, start + (offset + count) * 60
        self.rows, self.predictions, self.active, self.weights = {}, {}, None, None

    @staticmethod
    def _array(value):
        import numpy as np
        return value.detach().cpu().numpy().copy() if hasattr(value, 'detach') else np.array(value, copy=True)

    def _weights(self, model):
        if self.weights is None:
            import hashlib
            digest = hashlib.sha256()
            for name, value in sorted(model._InferenceModel__model.state_dict().items()):
                digest.update(name.encode())
                digest.update(value.detach().cpu().numpy().tobytes())
            self.weights = digest.hexdigest()

    def _symbol(self, frame):
        while frame is not None:
            values = frame.f_locals
            if values.get('self') is self.simulation and 'symbol' in values:
                return values['symbol']
            frame = frame.f_back
        raise RuntimeError('Cannot identify the actual NNA simulation symbol')

    def _start(self, code, offset):
        if code is self.evaluate_code:
            from test_gpu_tef_parity import _TEFMarketObservation
            frame = _TEFMarketObservation._frame(code)
            values = frame.f_locals
            self.active = dict(symbol=self._symbol(frame), timestamp=values['timestamp'],
                model=values['model'], cache=values['inputCache'])

    def _return(self, code, offset, result):
        import numpy as np
        from test_gpu_tef_parity import _TEFMarketObservation
        frame = _TEFMarketObservation._frame(code)
        values = frame.f_locals
        if self.device == 'CPU':
            active = self.active
            if active is None:
                return
            key = (id(active['model']), id(active['cache']))
            if code in self.forward_codes:
                if values['self'] is active['model']:
                    self.predictions[key] = (float(result.reshape(-1)[0]), str(result.dtype).replace('torch.', ''))
                    self._weights(active['model'])
                return
            self.active = None
            timestamp = active['timestamp']
            if not self.begin <= timestamp < self.end:
                return
            if result is None:
                self.rows[(active['symbol'], timestamp)] = None
                return
            cache = active['cache']
            if cache is None or key not in self.predictions:
                raise RuntimeError('NNA diagnostic requires the actual interval input-cache/forward observation')
            raw = np.asarray([[float('nan') if column[position] is None else column[position]
                               for column in cache._values] for position in range(cache.nKlines)], dtype=np.float64)
            self.rows[(active['symbol'], timestamp)] = dict(raw=raw,
                normalized=self._array(values['_tensor']), prediction=self.predictions[key][0],
                prediction_dtype=self.predictions[key][1],
                score=result, alpha=values['alpha'], beta=values['beta'], batch=1)
            return
        # infer_windows is called from the actual chronological NNA producer.
        parent = frame.f_back
        while parent is not None:
            caller = parent.f_locals
            if all(name in caller for name in ('symbol', 'timestamps', 'start', 'stop')):
                symbol, times = caller['symbol'], caller['timestamps'][caller['start']:caller['stop']]
                break
            parent = parent.f_back
        else:
            raise RuntimeError('Cannot identify the actual streaming NNA inference batch')
        selected = [index for index, timestamp in enumerate(times) if self.begin <= timestamp < self.end]
        if not selected:
            return
        self._weights(values['model'])
        # Copy only the bounded diagnostic range, preserving the actual dtype.
        raw = self._array(values['windows'][selected])
        normalized = self._array(values['normalized'][selected])
        predictions = self._array(result[0][selected]).reshape(-1)
        valid = self._array(result[1][selected]).reshape(-1)
        for row, index in enumerate(selected):
            self.rows[(symbol, times[index])] = (dict(raw=raw[row], normalized=normalized[row],
                prediction=float(predictions[row]), prediction_dtype=str(predictions.dtype),
                batch=len(times)) if valid[row] else None)

    def __enter__(self):
        import sys
        from common.neural_networks.features import evaluateNNA
        from common.neural_networks.inference import _InferenceModel
        from research.core.simulation.nna_inference import ResearchInferenceModel
        from research.core.simulation.gpu.nna import infer_windows
        self.evaluate_code = evaluateNNA.__code__
        self.forward_codes = (_InferenceModel.forward.__code__, ResearchInferenceModel.forward.__code__)
        self.codes = ((self.evaluate_code, *self.forward_codes) if self.device == 'CPU' else (infer_windows.__code__,))
        monitor = sys.monitoring
        self.slot = next((slot for slot in range(5, -1, -1) if monitor.get_tool(slot) is None), None)
        if self.slot is None:
            raise RuntimeError('No free NNA stage observation slot')
        monitor.use_tool_id(self.slot, 'Bounded actual NNA inference stages')
        try:
            monitor.register_callback(self.slot, monitor.events.PY_START, self._start)
            monitor.register_callback(self.slot, monitor.events.PY_RETURN, self._return)
            for code in self.codes:
                events = monitor.events.PY_RETURN | (monitor.events.PY_START if code is self.evaluate_code else 0)
                monitor.set_local_events(self.slot, code, events)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *error):
        import sys
        monitor = sys.monitoring
        for code in self.codes:
            monitor.set_local_events(self.slot, code, 0)
        monitor.register_callback(self.slot, monitor.events.PY_START, None)
        monitor.register_callback(self.slot, monitor.events.PY_RETURN, None)
        monitor.free_tool_id(self.slot)

    @staticmethod
    def compare(cpu, gpu, actual_gpu, specs):
        import numpy as np
        stages = {name: dict(rows=0, exact_mismatched_rows=0, exact_mismatched_values=0,
                            maximum_absolute_error=0., first=None)
                  for name in ('raw_windows', 'normalized_inputs', 'raw_predictions', 'actual_scores',
                               'score_conversion_with_equal_prediction')}
        first_prediction, first_score, validity = None, None, 0
        keys = sorted(cpu.rows.keys() & gpu.rows.keys(), key=lambda key: (key[1], key[0]))
        def measure(stage, key, left, right, dtypes=None):
            a, b = np.asarray(left), np.asarray(right)
            unequal = (a != b) & ~(np.isnan(a) & np.isnan(b))
            count = int(unequal.sum())
            finite = np.isfinite(a) & np.isfinite(b)
            maximum = float(np.max(np.abs(a[finite] - b[finite]))) if finite.any() else 0.
            item = stages[stage]
            item['rows'] += 1
            item['exact_mismatched_rows'] += count != 0
            item['exact_mismatched_values'] += count
            item['maximum_absolute_error'] = max(item['maximum_absolute_error'], maximum)
            if count and item['first'] is None:
                flat = int(np.flatnonzero(unequal)[0])
                position = list(np.unravel_index(flat, a.shape)) if a.shape else []
                item['first'] = dict(symbol=key[0], timestamp=key[1], position=[int(value) for value in position],
                    cpu=float(a.reshape(-1)[flat]), gpu=float(b.reshape(-1)[flat]),
                    cpu_dtype=str(a.dtype) if dtypes is None else dtypes[0],
                    gpu_dtype=str(b.dtype) if dtypes is None else dtypes[1])
            return count == 0
        for key in keys:
            left, right = cpu.rows[key], gpu.rows[key]
            if left is None or right is None:
                validity += (left is None) != (right is None)
                continue
            raw_equal = measure('raw_windows', key, left['raw'], right['raw'])
            normalized_equal = measure('normalized_inputs', key, left['normalized'], right['normalized'])
            prediction_equal = measure('raw_predictions', key, left['prediction'], right['prediction'],
                                       (left['prediction_dtype'], right['prediction_dtype']))
            spec = specs[key[0]]
            score_column = next(index for index, feature in enumerate(spec.features)
                                if feature.source == 'indicator' and feature.analysis == 'NNA')
            gpu_score = actual_gpu.inputs[key][score_column]
            score_equal = measure('actual_scores', key, left['score'], gpu_score)
            if prediction_equal:
                # Both values were actually produced on their own device. No
                # prediction is sent to the other device or scored a second time.
                measure('score_conversion_with_equal_prediction', key, left['score'], gpu_score)
            if (not prediction_equal and first_prediction is None) or (not score_equal and first_score is None):
                detail = dict(symbol=key[0], timestamp=key[1], raw_windows_equal=raw_equal,
                    normalized_inputs_equal=normalized_equal, cpu_prediction=left['prediction'], gpu_prediction=right['prediction'],
                    cpu_prediction_hex=left['prediction'].hex(), gpu_prediction_hex=right['prediction'].hex(),
                    cpu_prediction_dtype=left['prediction_dtype'], gpu_prediction_dtype=right['prediction_dtype'],
                    cpu_batch=left['batch'], gpu_batch=right['batch'],
                    cpu_score=left['score'], gpu_score=gpu_score)
                if not prediction_equal and first_prediction is None:
                    first_prediction = detail
                if not score_equal and first_score is None:
                    first_score = detail
        for item in stages.values():
            item['exact_mismatch_ratio'] = item['exact_mismatched_rows'] / item['rows'] if item['rows'] else 0.
        return dict(begin=cpu.begin, end_exclusive=cpu.end, cpu_observed_rows=len(cpu.rows),
            gpu_observed_rows=len(gpu.rows), missing_observation_rows=len(cpu.rows.keys() ^ gpu.rows.keys()),
            validity_mismatched_rows=validity, cpu_actual_weights_sha256=cpu.weights, gpu_actual_weights_sha256=gpu.weights,
            stages=stages, first_prediction_difference=first_prediction,
            first_score_difference=first_score, reference_comparison_unchanged=True)


@unittest.skipUnless(os.environ.get('ATM_STRATEGY_MARKET_PARITY') == 'confirm',
                     'Opt-in actual-DB NNA and mixed registered-strategy simulation parity')
class ActualStrategyMarketParityTests(unittest.TestCase):
    def _run_case(self, names, analysis_period_offsets=None):
        import hashlib
        import time
        from contextlib import nullcontext
        from datetime import datetime, timezone
        from unittest import mock
        import torch
        from common.market_analysis import analyzers
        from common.neural_networks import model_store
        from common.trade_strat import strategy_loader
        from gpu_portfolio_data import SYMBOLS, _history
        from research.core.simulation import simulation as simulation_module
        from research.core.simulation.gpu import reports, strategy_registry
        from test_gpu_market_indicators import MemorySample
        from test_gpu_tef_parity import TEFRealMarketParityTests
        from test_simulation_paths import _MemoryIPC, _complete, _configuration, _SYMBOL
        if not torch.cuda.is_available():
            self.skipTest('Actual CUDA is required')
        self.assertEqual(os.environ.get('ATM_PORTFOLIO_TEST'), 'confirm')
        bars = int(os.environ.get('ATM_STRATEGY_MARKET_BARS', '1441'))
        self.assertTrue(2 <= bars <= 30 * 1440 + 1)
        self.assertTrue(1 <= len(names) <= len(SYMBOLS))
        analysis_period_offsets = analysis_period_offsets or (0,) * len(names)
        self.assertEqual(len(analysis_period_offsets), len(names))
        symbols = SYMBOLS[:len(names)]
        if 'offline_nna_consumer' in names:
            self.assertGreaterEqual(bars, 32, 'NNA consumption requires a window after its higher-interval warmup')
        start = int(datetime.strptime(os.environ.get('ATM_STRATEGY_MARKET_START', '2024-07-01'),
                                      '%Y-%m-%d').replace(tzinfo=timezone.utc).timestamp())
        stage_mode = os.environ.get('ATM_NNA_DIAGNOSTICS')
        self.assertIn(stage_mode, (None, 'confirm'))
        stage_offset = int(os.environ.get('ATM_NNA_DIAGNOSTIC_OFFSET', '0'))
        stage_count = int(os.environ.get('ATM_NNA_DIAGNOSTIC_BARS', '1441'))
        self.assertTrue(0 <= stage_offset < bars and 1 <= stage_count <= 2048)
        stage_count = min(stage_count, bars - stage_offset)
        consumer, nna_spec, metadata, decoder = _nna_consumption_fixture()
        registry = strategy_registry.load_registry(_PROJECT)
        local = strategy_registry.StrategyRegistry()
        for name in registry.names():
            local.register(registry.resolve(name))
        local.combined.update(registry.combined)
        local.register(nna_spec)
        specs = {symbol: local.resolve(name) for symbol, name in zip(symbols, names)}
        data = {symbol: _history(symbol, start, bars) for symbol in symbols}
        request = _configuration(ticks=bars, orderType='MARKET')
        request.update(simulationRange=(start, start + bars * 60), considerSlippage=False)
        definition_template = copy.deepcopy(request['positions'][_SYMBOL])
        trade_template = copy.deepcopy(request['tradeConfigurations']['PASSIVE'])
        request['positions'], request['tradeConfigurations'], request['currencyAnalysisConfigurations'] = {}, {}, {}
        defaults = {}
        for module in analyzers.ANALYSES.values():
            defaults.update(module['FN_PG_AUTOTRADE_GDAC']())
        for index, symbol in enumerate(symbols):
            spec = specs[symbol]
            code = 'OFFLINE_' + str(index)
            if spec.name == 'PATHFINDER':
                from common.trade_strat.teffunctions import TEFFUNCTIONS_DESCRIPTORS
                from test_gpu_analysis import STS_PARAMS
                definition, trade = copy.deepcopy(definition_template), copy.deepcopy(trade_template)
                trade.update(strategyType='tef', teff_functionType=spec.name,
                    teff_functionParams=tuple(entry['defaultValue'] for entry in TEFFUNCTIONS_DESCRIPTORS[spec.name]))
                minute, hour = copy.deepcopy(defaults), copy.deepcopy(defaults)
                minute.update(STS_Master=True, **{'STS_' + key: value for key, value in STS_PARAMS.items()})
                hour.update(MST_Master=True, MST_0_LineActive=True, MST_0_NSamples=5)
                analysis = {0: minute, 5: hour}
            elif spec.tef_function_type is not None:
                original = TEFRealMarketParityTests._configuration(spec, bars, start, data[symbol][2],
                                                                 'PERPETUAL', 'MARKET', False)
                definition = copy.deepcopy(original['positions'][_SYMBOL])
                trade = copy.deepcopy(original['tradeConfigurations']['PASSIVE'])
                analysis = copy.deepcopy(next(iter(original['currencyAnalysisConfigurations'].values())))
            else:
                definition, trade, analysis = copy.deepcopy(definition_template), copy.deepcopy(trade_template), {}
                trade.update(strategyType=spec.name)
                if spec.name == nna_spec.name:
                    trade['strategyParams'] = dict(threshold=.01, quantity=.001, origin=start)
                    higher = copy.deepcopy(defaults)
                    higher.update(EMA_Master=True, EMA_0_LineActive=True, EMA_0_NSamples=3,
                        PSAR_Master=True, PSAR_0_LineActive=True,
                        PSAR_0_AF0=.02, PSAR_0_AFMax=.2, NNA_Master=True, NNA_0_LineActive=True,
                        NNA_0_NeuralNetworkCode='offline_nna_fixture', NNA_0_Alpha=.5, NNA_0_Beta=2)
                    higher['PSAR_0_AF+'] = .005
                    analysis = {1: higher}
                elif spec.name == 'example_momentum':
                    trade['strategyParams'] = dict(threshold=.0005, quantity={'BTCUSDT': .01, 'ETHUSDT': .25, 'XRPUSDT': 1000.}[symbol])
                    passive = copy.deepcopy(defaults)
                    passive.update(SMA_Master=True, SMA_0_LineActive=True, SMA_0_NSamples=14)
                    analysis = {0: passive}
                else:
                    raise ValueError('Actual-market helper requires installed TEF, example_momentum or the test-only NNA consumer')
            definition.update(currencyAnalysisConfigurationCode=code, tradeConfigurationCode=code,
                isolated=True, leverage=1, assumedRatio=1 / len(symbols), weightedAssumedRatio=1,
                precisions=data[symbol][2], contractType='PERPETUAL',
                dataRanges={target: [(start, start + bars * 60 - 1)] for target in data[symbol][3]},
                firstOpenTSs=dict.fromkeys(data[symbol][3], start))
            trade.update(isolated=True, leverage=1, orderType='MARKET', orderOffset=None,
                         fullStopLossImmediate=None, fullStopLossClose=None, postStopLossReentry=False)
            if analysis_period_offsets[index]:
                # This declared fixture varies settings to exercise independent
                # per-symbol analysis, never market values or generator results.
                for configuration in analysis.values():
                    for key, value in tuple(configuration.items()):
                        if key.endswith('NSamples') and type(value) is int:
                            configuration[key] = value + analysis_period_offsets[index]
            request['positions'][symbol], request['tradeConfigurations'][code] = definition, trade
            request['currencyAnalysisConfigurations'][code] = analysis
        request['assets']['USDT'].update(initialWalletBalance=INITIAL_BALANCE, allocationRatio=1,
            assumedRatio=1, weightedAssumedRatio=1, _positionSymbols=list(symbols),
            _positionSymbols_isolated=list(symbols), _positionSymbols_crossed=[])
        class Transport(_MemoryIPC):
            def respond(self):
                pending, self.pending = self.pending, []
                for requestID, target, functionID, params, callback in pending:
                    if functionID in ('fetchMarketData', 'fetchMarketDataArrays'):
                        begin, end = params['fetchRange']
                        rows = [row for timestamp, row in data[params['symbol']][3][params['target']].items()
                                if begin <= timestamp <= end]
                        if functionID == 'fetchMarketDataArrays':
                            from research.core.simulation.gpu.market_input import array_payload
                            rows = array_payload(rows, params['target'])
                        result = dict(result='SDF', data=copy.deepcopy(rows), fetchRange=(begin, end))
                    elif functionID == 'saveSimulationData':
                        result = dict(simulationCode=params['simulationCode'], saveResult=True, errorMsg=None)
                    else:
                        raise AssertionError('Unexpected external callback: ' + functionID)
                    callback(responder=target, requestID=requestID, functionResult=result)
        original_loader = strategy_loader.getStrategy
        def load_strategy(name):
            return consumer() if name == nna_spec.name else original_loader(name)
        def load_model(project, code):
            if code != 'offline_nna_fixture':
                raise AssertionError('Unexpected model load: ' + code)
            return copy.deepcopy(metadata)
        observations, saved, measurements, simulations, resolved, nna_stages = {}, {}, {}, {}, {}, {}
        try:
            with mock.patch.object(strategy_registry, 'load_registry', return_value=local), \
                 mock.patch.object(strategy_loader, 'getStrategy', side_effect=load_strategy), \
                 mock.patch.object(simulation_module, 'loadInferenceData', side_effect=load_model), \
                 mock.patch.object(model_store, 'loadInferenceData', side_effect=load_model), \
                 mock.patch.dict(reports._TRACKER_DECODERS, {nna_spec.name: decoder}):
                for device in ('GPU', 'CPU'):
                    params = dict(copy.deepcopy(request), device=device,
                                  simulationCode='offline_actual_strategy_' + device)
                    if device == 'GPU':
                        params['precision'] = 64
                    transport = Transport({})
                    simulation = simulation_module.Simulation(str(_PROJECT), 0, transport, creationTime=start, **params)
                    simulations[device] = simulation
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    allocated = torch.cuda.memory_allocated()
                    began = time.perf_counter()
                    with MemorySample() as memory:
                        simulation.start()
                        self.assertEqual(simulation.getStatus(), 'PROCESSING', simulation._Simulation__errorMsg)
                        resolved[device] = copy.deepcopy({symbol: simulation._Simulation__analyzers[
                            definition['currencyAnalysisConfigurationCode']]['analysisParams']
                            for symbol, definition in request['positions'].items()})
                        stage_context = (_NNAStageObservation(simulation, device, start, stage_offset, stage_count)
                            if stage_mode == 'confirm' and nna_spec.name in names else nullcontext(None))
                        with _StrategyMarketObservation(simulation, device, specs) as observation, stage_context as stage:
                            _complete(simulation, transport)
                        if stage is not None:
                            nna_stages[device] = stage
                        torch.cuda.synchronize()
                    observations[device] = observation
                    saved[device] = next(payload for _, code, payload in transport.requests if code == 'saveSimulationData')
                    measurements[device] = dict(observed_seconds=time.perf_counter() - began,
                        rss_initial_bytes=memory.initial, rss_peak_bytes=memory.peak,
                        private_final_bytes=getattr(memory.process.memory_info(), 'private', None),
                        cuda_initial_bytes=allocated, cuda_peak_bytes=torch.cuda.max_memory_allocated(),
                        cuda_reserved_bytes=torch.cuda.memory_reserved())
                cpu, gpu = observations['CPU'], observations['GPU']
                differences = {field: TEFRealMarketParityTests._difference(saved['CPU'][field], saved['GPU'][field])
                               for field in ('tradeLogs', 'periodicReports', 'simulationSummary')}
                differences['analysis_settings'] = TEFRealMarketParityTests._difference(resolved['CPU'], resolved['GPU'])
                diagnostics, coverage = {}, {}
                for index, symbol in enumerate(symbols):
                    records = cpu.records[symbol]
                    self.assertEqual(len(records), bars)
                    self.assertEqual([record['timestamp'] for record in records], list(range(start, start + bars * 60, 60)))
                    mismatches = {'inputs': 0, 'account': 0}
                    first = {}
                    for record in records:
                        row = gpu.inputs[(symbol, record['timestamp'])]
                        expected = record['analysis']
                        actual = {feature.name: row[column] for column, feature in enumerate(specs[symbol].features)
                                  if feature.source != 'timestamp'}
                        for field, left, right in (('inputs', expected, actual),
                                                   ('account', record['account'], gpu.accounts[record['timestamp']])):
                            difference = TEFRealMarketParityTests._difference(left, right)
                            mismatches[field] += difference['errors']
                            if difference['errors'] and field not in first:
                                first[field] = dict(timestamp=record['timestamp'], **difference)
                    position = simulations['CPU']._Simulation__positions[symbol]
                    final = TEFRealMarketParityTests._difference([position[key] or 0. for key in
                        ('quantity', 'entryPrice', 'isolatedWalletBalance', 'allocatedBalance')], gpu.positions[index][:4])
                    diagnostics[symbol] = dict(strategy=specs[symbol].name, errors=mismatches, first=first, final_position=final)
                    coverage[symbol] = dict(decisions=len(records), emitted_handlers=sum(len(record['handlers']) for record in records),
                        finite_analysis_rows=sum(all(value is not None and math.isfinite(value) for value in record['analysis'].values())
                                                 for record in records),
                        cpu_trades=sum(log['positionSymbol'] == symbol for log in saved['CPU']['tradeLogs']),
                        gpu_trades=sum(log['positionSymbol'] == symbol for log in saved['GPU']['tradeLogs']))
                    coverage[symbol]['classification'] = ('traded' if coverage[symbol]['cpu_trades'] else
                        'no_trade_with_handlers' if coverage[symbol]['emitted_handlers'] else 'no_trade_no_handlers')
                    if specs[symbol].name == nna_spec.name:
                        coverage[symbol]['nna_nonzero_signals'] = sum(record['state']['signal'] != 0 for record in records)
                        coverage[symbol]['nna_distinct_finite_scores'] = len({record['state']['score'] for record in records
                            if record['state']['score'] is not None})
                        self._compare_nna_decisions(nna_spec, request['tradeConfigurations']['OFFLINE_' + str(index)]['strategyParams'],
                                                    records, gpu, data[symbol][0], diagnostics[symbol])
                        self.assertGreater(coverage[symbol]['nna_distinct_finite_scores'], 1,
                                           'NNA strategy must actually consume changing finite model outputs')
                    elif specs[symbol].tef_function_type is not None:
                        self._compare_tef_decisions(specs[symbol],
                            request['tradeConfigurations']['OFFLINE_' + str(index)]['teff_functionParams'],
                            records, gpu, diagnostics[symbol], prices=data[symbol][0])
                encoded = json.dumps(resolved['CPU'], sort_keys=True, separators=(',', ':'))
                weights = hashlib.sha256()
                for name, value in sorted(metadata['stateDict'].items()):
                    weights.update(name.encode())
                    weights.update(value.numpy().tobytes())
                report = dict(case=names, symbols=symbols, start=start, bars=bars, precision=64,
                    walletBalance_final={device: saved[device]['simulationSummary']['USDT']['walletBalance_final']
                                         for device in ('CPU', 'GPU')},
                    measurements=measurements, coverage=coverage, diagnostics=diagnostics,
                    differences=differences, analysis_settings=resolved['CPU'],
                    analysis_sha256=hashlib.sha256(encoded.encode()).hexdigest(),
                    nna_model_sha256=weights.hexdigest() if nna_spec.name in names else None,
                    observation_included=True)
                if nna_stages:
                    report['nna_stage_diagnostics'] = _NNAStageObservation.compare(nna_stages['CPU'],
                        nna_stages['GPU'], gpu, specs)
                print('ACTUAL_STRATEGY_MARKET ' + json.dumps(_json_safe(report), sort_keys=True, allow_nan=False), flush=True)
                self.assertEqual(sum(value['errors'] for value in differences.values()), 0)
                for symbol, value in diagnostics.items():
                    self.assertEqual(sum(value['errors'].values()) + value['final_position']['errors'], 0, symbol)
        finally:
            for simulation in simulations.values():
                simulation._Simulation__releaseGPUInputs()

    def _compare_nna_decisions(self, spec, parameters, records, gpu, prices, diagnostics):
        import ctypes
        import torch
        from research.core.simulation.gpu.runtime import compile_kernel
        from research.core.simulation.gpu.strategies import INTENT_CONTRACT
        from test_gpu_tef_parity import TEFRealMarketParityTests
        rows = [gpu.inputs[(record['symbol'], record['timestamp'])][:spec.build(_PROJECT).feature_count] for record in records]
        features = torch.tensor(rows, device='cuda', dtype=torch.float64)
        quantities = torch.tensor([record['quantity'] for record in records], device='cuda', dtype=torch.float64)
        device_prices = torch.tensor(prices, device='cuda', dtype=torch.float64)
        values = torch.tensor([parameters[name] for name in spec.parameter_names], device='cuda', dtype=torch.float64)
        output = torch.empty((len(records), 6), device='cuda', dtype=torch.float64)
        source = 'typedef double real;\n' + INTENT_CONTRACT + spec.build(_PROJECT).source + '''
extern "C" __global__ void nna_decisions(const real* prices,const real* analysis,const real* parameters,
 const real* quantities,real* output,int bars){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t>=bars)return;
 AccountSnapshot account={};account.quantity=quantities[t];account.current_price=prices[t*4+3];
 OrderIntent intent={};intent.order_type=-1;real state[3]={};
 strategy_intent(prices,analysis,parameters,state,0,t,bars,2,&account,&intent);
 real* row=output+t*6;row[0]=intent.action;row[1]=intent.direction;row[2]=intent.quantity;
 for(int k=0;k<3;k++)row[k+3]=state[k];
}'''
        compile_kernel(source, 'nna_decisions', device=output.device)((len(records)+127)//128, 128,
            (device_prices, features, values, quantities, output, ctypes.c_int(len(records))))
        errors, first = 0, None
        fields = {name: dict(eligible_rows=0, exact_mismatched_rows=0, maximum_absolute_error=0.)
                  for name in ('score', 'state_score', 'direction', 'handler', 'timestamp')}
        mismatched_rows, score_only_rows, maximum = 0, 0, 0.
        for record, row in zip(records, output.cpu().tolist()):
            handlers = record['handlers']
            expected = [0., 0., 0.] if not handlers else [1. if handlers[0].action == 'ENTRY' else 2.,
                1. if handlers[0].side == 'BUY' else -1., handlers[0].sizeValue]
            left = dict(intent=expected, state=record['state'])
            right = dict(intent=row[:3], state=dict(score=row[3], signal=row[4], timestamp=row[5]))
            difference = TEFRealMarketParityTests._difference(left, right)
            errors += difference['errors']
            maximum = max(maximum, difference['maximum'])
            mismatched_rows += difference['errors'] != 0
            compared = {}
            for field, cpu_value, gpu_value in (
                    ('score', record['analysis'][spec.features[0].name], row[3]),
                    ('state_score', record['state']['score'], row[3]),
                    ('direction', record['state']['signal'], row[4]),
                    ('handler', expected, row[:3]),
                    ('timestamp', record['state']['timestamp'], row[5])):
                measured = TEFRealMarketParityTests._difference(cpu_value, gpu_value)
                compared[field] = measured['errors'] != 0
                # Both missing scores are warmup, not a valid score comparison.
                eligible = (field not in ('score', 'state_score') or
                            cpu_value is not None and math.isfinite(cpu_value) or math.isfinite(gpu_value))
                fields[field]['eligible_rows'] += eligible
                fields[field]['exact_mismatched_rows'] += compared[field]
                fields[field]['maximum_absolute_error'] = max(fields[field]['maximum_absolute_error'], measured['maximum'])
            score_only_rows += ((compared['score'] or compared['state_score']) and
                                not any(compared[name] for name in ('direction', 'handler', 'timestamp')))
            if difference['errors'] and first is None:
                first = dict(timestamp=record['timestamp'], **difference)
        diagnostics['errors']['nna_decisions_and_state'] = errors
        for measured in fields.values():
            measured['exact_mismatch_ratio'] = (measured['exact_mismatched_rows'] / measured['eligible_rows']
                                                if measured['eligible_rows'] else 0.)
        diagnostics['nna_comparison'] = dict(rows=len(records), fields=fields,
            exact_mismatched_rows=mismatched_rows, exact_mismatch_ratio=mismatched_rows / len(records),
            maximum_absolute_error=maximum, score_only_mismatched_rows=score_only_rows,
            signal_changed_rows=fields['direction']['exact_mismatched_rows'])
        if first is not None:
            diagnostics['first']['nna_decisions_and_state'] = first

    def _compare_tef_decisions(self, spec, parameters, records, gpu, diagnostics, *, prices=None):
        from data.common.trading_strategies.tef.gpu import TEF_NAMES
        from research.core.simulation.gpu.tef import ScalarTEF
        from test_gpu_tef_parity import TEFCUDAParityTests, TEFRealMarketParityTests
        if spec.name == 'PATHFINDER':
            self._compare_pathfinder_decisions(spec, parameters, records, gpu, diagnostics, prices)
            return
        if spec.name not in TEF_NAMES:
            return
        model = ScalarTEF(_PROJECT / 'sys/data/common/trading_strategies/tef/functions' / ('teff_' + spec.name + '.py'))
        rows = [dict(zip(model.inputs, (None if math.isnan(value) else value for value in
                    gpu.inputs[(record['symbol'], record['timestamp'])][:len(model.inputs)]))) for record in records]
        actual = TEFCUDAParityTests._callback(self, model, rows, parameters, 64,
                                            resets=[record['reset'] for record in records])
        errors, first = 0, None
        for record, row in zip(records, actual):
            direction, value = record['decision']
            left = dict(decision=[0 if direction is None else 1 if direction == 'LONG' else -1, value], state=record['state'])
            right = dict(decision=row[:2], state=model.decode(row[2:], None, record['timestamp'])['teff_model'])
            difference = TEFRealMarketParityTests._difference(left, right)
            errors += difference['errors']
            if difference['errors'] and first is None:
                first = dict(timestamp=record['timestamp'], **difference)
        diagnostics['errors']['tef_decisions_and_state'] = errors
        if first is not None:
            diagnostics['first']['tef_decisions_and_state'] = first

    def _compare_pathfinder_decisions(self, spec, parameters, records, gpu, diagnostics, prices):
        import ctypes
        import torch
        from research.core.simulation.gpu.engine import SymbolConfig
        from research.core.simulation.gpu.mixed_strategies import mixed_strategy
        from research.core.simulation.gpu.reports import _tracker
        from research.core.simulation.gpu.runtime import compile_kernel
        from research.core.simulation.gpu.strategies import INTENT_CONTRACT
        from test_gpu_tef_parity import TEFRealMarketParityTests
        # The installed factory supplies its original callback and report hook;
        # this test never translates the private strategy through ScalarTEF.
        strategy = mixed_strategy((spec.build(_PROJECT),), (SymbolConfig(),))
        rows = [gpu.inputs[(record['symbol'], record['timestamp'])][:strategy.feature_count] for record in records]
        analysis = torch.tensor(rows, dtype=torch.float64, device='cuda')
        device_prices = torch.tensor(prices, dtype=torch.float64, device='cuda')
        values = torch.tensor(parameters, dtype=torch.float64, device='cuda')
        resets = torch.tensor([record['reset'] for record in records], dtype=torch.int32, device='cuda')
        width = strategy.state_size + 5
        output = torch.empty((len(records), width), dtype=torch.float64, device='cuda')
        source = 'typedef double real;\n' + INTENT_CONTRACT + strategy.source + '''
extern "C" __global__ void pathfinder_decisions(const real* prices,const real* analysis,const real* parameters,
 const int* resets,real* output,int bars){
 real state[STATE_SIZE]={},direction=0,target=0;
 for(int t=0;t<bars;t++){
  if(resets[t])for(int k=0;k<STATE_SIZE;k++)state[k]=0;
  strategy_step(prices,analysis,parameters,state,0,t,bars,FEATURES,&direction,&target);
  real* row=output+(long long)t*(STATE_SIZE+5);row[0]=direction;row[1]=target;
  for(int k=0;k<STATE_SIZE;k++)row[k+2]=state[k];
  strategy_tracker(state,0,row+STATE_SIZE+2);
 }
}'''.replace('STATE_SIZE', str(strategy.state_size)).replace('FEATURES', str(strategy.feature_count))
        compile_kernel(source, 'pathfinder_decisions', device=analysis.device)(1, 1,
            (device_prices, analysis, values, resets, output, ctypes.c_int(len(records))))
        errors, first = 0, None
        timestamps = tuple(record['timestamp'] for record in records)
        for index, (record, row) in enumerate(zip(records, output.cpu().tolist())):
            direction, value = record['decision']
            event = [0.] * 17
            event[1] = index + 1
            state = _tracker(event, row[2:2 + strategy.state_size], row[2 + strategy.state_size:], timestamps,
                dict(strategyType='tef', teff_functionType=spec.name))['teff_model']
            difference = TEFRealMarketParityTests._difference(
                dict(decision=[0 if direction is None else 1 if direction == 'LONG' else -1, value], state=record['state']),
                dict(decision=row[:2], state=state))
            errors += difference['errors']
            if difference['errors'] and first is None:
                first = dict(timestamp=record['timestamp'], **difference)
        diagnostics['errors']['tef_decisions_and_state'] = errors
        diagnostics['declared_closed_input_fields'] = [feature.name for feature in spec.features
                                                       if feature.closed and feature.source in ('indicator', 'kline')]
        if first is not None:
            diagnostics['first']['tef_decisions_and_state'] = first

    def test_nna_output_consumed_by_actual_simulation_decisions_fills_and_account_fp64(self):
        self._run_case(('offline_nna_consumer',))

    def test_distinct_registered_strategies_and_analysis_share_one_wallet_fp64(self):
        names = tuple(os.environ.get('ATM_STRATEGY_MARKET_STRATEGIES',
                                     'MMACDDEFAULT,SPDDEFAULT,example_momentum').split(','))
        self.assertGreater(len(set(names)), 1)
        self._run_case(names)

    def test_nna_and_registered_tef_and_momentum_share_one_wallet_fp64(self):
        self._run_case(('offline_nna_consumer', 'MMACDDEFAULT', 'example_momentum'))

    def test_same_registered_tef_distinct_analysis_parameters_share_one_wallet_fp64(self):
        self._run_case(('MMACDDEFAULT', 'MMACDDEFAULT', 'MMACDDEFAULT'), analysis_period_offsets=(0, 1, 2))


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
        from data.common.trading_strategies.example_momentum.gpu import momentum_strategy
        from research.core.simulation.gpu.strategies import target_strategy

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
