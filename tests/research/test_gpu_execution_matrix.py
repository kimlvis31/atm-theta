"""Bounded offline execution/precision matrix; run only through run_tests.py.

CPU decisions, handlers, fills and account updates use existing reference helpers.
No trading connection, temporary files, monkeypatch or production change is used.
Market reads require ATM_PORTFOLIO_TEST=confirm and use gpu_portfolio_data only.
"""
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import unittest

import numpy as np
import torch

from research.core.simulation.gpu.engine import GPUSimulator, SymbolConfig
from research.core.simulation.gpu.strategies import momentum_strategy, order_batch_strategy, target_strategy
from test_gpu_portfolio_parity import (advance_cpu, create_cpu, evaluate_cpu,
                                       snapshot_cpu, _queue_target)

_PROJECT = Path(__file__).resolve().parents[2]
_INITIAL = 100000.


def _emit(kind, **values):
    print(kind, json.dumps(values, sort_keys=True, allow_nan=False), flush=True)


def _partial_exits(logs):
    previous = {}
    count = 0
    for log in logs:
        symbol = log['positionSymbol']
        before = previous.get(symbol,0.)
        after = log['totalQuantity']
        if before*after>0 and abs(after)<abs(before):
            count += 1
        previous[symbol] = after
    return count


def _configs(symbols, leverage=3):
    from common.trade_core import margin
    return [SymbolConfig(leverage=leverage, isolated=index % 2 == 0,
        allocation_ratio=1 / len(symbols),
        maintenance_tiers=tuple((row[1],row[2],row[4],row[5])
            for row in margin._LEVERAGEMARGINTABLE[symbol])) for index,symbol in enumerate(symbols)]


def _cpu(symbols, times, prices, analysis, parameters, configs, name, initial, batches=None):
    options = {}
    if name in ('momentum', 'orders'):
        options = dict(strategy_type='example_momentum',
            strategy_params=[dict(threshold=float(row[0]),quantity=float(row[1]))
                for row in parameters] if name=='momentum' else [dict(threshold=.01,quantity=.1)]*len(symbols))
    elif name=='pathfinder':
        options = dict(tef_function='PATHFINDER',tef_params=parameters)
    simulation = create_cpu(symbols,times,[replace(config,isolated=True) for config in configs],
                            initial_balance=initial,**options)
    # create_cpu's fixture guard accepts isolated settings only. No bar has
    # executed: native initialization uses zero quantity/wallet/allocation for
    # either margin mode. Configure grouping before the first native update.
    assert not simulation._Simulation__tradeLogs
    assert all(simulation._Simulation__positions[symbol]['quantity']==0 and
               simulation._Simulation__positions[symbol]['isolatedWalletBalance']==0 and
               simulation._Simulation__positions[symbol]['allocatedBalance']==0 for symbol in symbols)
    asset = simulation._Simulation__assets_def['USDT']
    asset['_positionSymbols_crossed'] = [symbol for symbol,config in zip(symbols,configs) if not config.isolated]
    asset['_positionSymbols_isolated'] = [symbol for symbol,config in zip(symbols,configs) if config.isolated]
    for symbol,config in zip(symbols,configs):
        definition = simulation._Simulation__positions_def[symbol]
        definition['isolated'] = config.isolated
        simulation._Simulation__tradeConfigurations[definition['tradeConfigurationCode']]['isolated'] = config.isolated
    path, pending, accounts, transitions = [], [], [], []
    def positions():
        result = {}
        for symbol in symbols:
            position = simulation._Simulation__positions[symbol]
            request = position['_orderCreationRequest']
            result[symbol] = {field:position[field] for field in
                ('quantity','entryPrice','allocatedBalance','isolatedWalletBalance','commitmentRate','riskLevel')}
            result[symbol]['pending'] = None if request is None else dict(
                order_code=request['orderCode'],price=request['orderParams']['price'],
                quantity=request['orderParams']['quantity'],logic=request['logicSource'])
        return result
    actions = {1:'ENTRY',2:'CLEAR',3:'EXIT',4:'CANCEL'}
    sizes = {0:'QUANTITY',1:'AMOUNT',2:'POSITION_RATIO',3:'TARGET_EXPOSURE'}
    for index,timestamp in enumerate(times):
        before = positions()
        advance_cpu(simulation,symbols,int(timestamp),prices[:,index])
        transitions.append(dict(before=before,after=positions()))
        path.append(snapshot_cpu(simulation,symbols))
        account = simulation._Simulation__assets['USDT']
        accounts.append([float('nan') if account[field] is None else account[field]
                         for field in ('walletBalance','marginBalance','commitmentRate','riskLevel')])
        pending.append([None if simulation._Simulation__positions[symbol]['_orderCreationRequest'] is None else
            (simulation._Simulation__positions[symbol]['_orderCreationRequest']['orderCode'],
             simulation._Simulation__positions[symbol]['_orderCreationRequest']['orderParams']['price'])
            for symbol in symbols])
        if name=='orders':
            for symbol in symbols:
                position = simulation._Simulation__positions[symbol]
                for action,direction,size,kind,price,size_type,expiration,reduce_only in batches.get(index,()):
                    position['_tradeHandlers'].append(dict(type=actions[action],side='BUY' if direction>0 else 'SELL',
                        orderType='LIMIT' if kind==1 else 'MARKET',tefVal=size,sizeType=sizes[size_type],sizeValue=size,
                        price=price or prices[symbols.index(symbol),index,3],expiration=expiration or None,
                        reduceOnly=bool(reduce_only),strategyID='example_momentum',
                        tradeConfigurationCode=simulation._Simulation__positions_def[symbol]['tradeConfigurationCode'],timestamp=int(timestamp)))
        elif name=='target':
            _queue_target(simulation,symbols,int(timestamp),analysis[:,index],parameters)
        else:
            features = {}
            for n,symbol in enumerate(symbols):
                values = {'KLINE_CLOSEPRICE':float(prices[n,index,3])}
                if name=='pathfinder':
                    keys = ('CLOSED_5','CLOSED_0','KLINE_CLOSEPRICE','5_MST_0_MST','0_STS_S')
                    values = dict(zip(keys,(None if np.isnan(value) else float(value) for value in analysis[n,index])))
                features[symbol] = values
            evaluate_cpu(simulation,int(timestamp),features)
    return simulation,np.asarray(path),pending,np.asarray(accounts),transitions


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA required; no CPU fallback')
class GPUExecutionMatrix(unittest.TestCase):
    def test_partial_exit_counter_distinguishes_long_short_entries(self):
        logs = [dict(positionSymbol='TEST',totalQuantity=value)
                for value in (-.4,-.6,-.3,0.,.5,.2,0.)]
        self.assertEqual(_partial_exits(logs),2)

    def _matrix(self, dataset, name, symbols, times, prices, analysis, parameters, configs,
                *, initial=_INITIAL, batches=None):
        strategy = {'target':target_strategy,'momentum':momentum_strategy,'orders':order_batch_strategy}.get(name)
        if name=='pathfinder':
            from research.core.simulation.gpu.strategies import pathfinder_strategy
            strategy = lambda: pathfinder_strategy(_PROJECT)
        strategy = strategy()
        simulation,cpu_path,pending,cpu_accounts,transitions = _cpu(symbols,times,prices,analysis,parameters,configs,name,initial,batches)
        gpu_prices = torch.as_tensor(prices,device='cuda',dtype=torch.float64)
        gpu_analysis = torch.as_tensor(analysis,device='cuda',dtype=torch.float64)
        gpu_parameters = torch.as_tensor(parameters[None],device='cuda',dtype=torch.float64)
        device_times = torch.as_tensor(times,device='cuda',dtype=torch.int64)
        def evaluate(bits, length=None):
            length = len(times) if length is None else length
            trace = torch.empty((length,len(symbols)+2),device='cuda',dtype=torch.float64)
            result = GPUSimulator().evaluate(gpu_prices[:,:length],gpu_analysis[:,:length],gpu_parameters,configs,strategy=strategy,
                precision=bits,operation='simulation',initial_balance=initial,record_events=True,
                timestamps=device_times[:length],trace=trace)
            return result,trace.cpu().numpy()[:,[0,-1,*range(1,len(symbols)+1)]]
        reference,fp64_path = evaluate(64)
        np.testing.assert_array_equal(fp64_path,cpu_path)
        gpu_accounts = reference.account_history.cpu().numpy()
        same = (gpu_accounts==cpu_accounts) | (np.isnan(gpu_accounts)&np.isnan(cpu_accounts))
        account_exact = bool(np.all(same))
        differences = np.argwhere(~same)
        if len(differences):
            first,column = (int(value) for value in differences[0])
            # Diagnose only after a genuine full-run mismatch. Replaying this
            # exact prefix exposes the GPU allocation at the failing account
            # snapshot without changing either evaluator or its input logic.
            prefix,_ = evaluate(64,max(2,first+1))
            fields = ('walletBalance','marginBalance','commitmentRate','riskLevel')
            values = lambda row: [None if math.isnan(value) else float(value) for value in row]
            event_rows = reference.events[first]
            event_rows = event_rows[event_rows[...,0]!=0].cpu().tolist()
            _emit('ACCOUNT_FIRST_DIFFERENCE',dataset=dataset,strategy=name,bar=first,
                timestamp=int(times[first]),field=fields[column],cpu_account=values(cpu_accounts[first]),
                gpu_account=values(gpu_accounts[first]),gpu_prefix_bar=max(1,first),
                gpu_prefix_account=values(prefix.account_history[first].cpu().tolist()),
                preceding_accounts=[dict(bar=index,cpu=values(cpu_accounts[index]),gpu=values(gpu_accounts[index]),
                    cpu_transition=transitions[index])
                    for index in range(max(0,first-2),first)],
                cpu_transition=transitions[first],
                gpu_prefix_positions={symbol:dict(zip(('quantity','entryPrice','isolatedWalletBalance','allocatedBalance'),row[:4]))
                    for symbol,row in zip(symbols,prefix.positions[0].cpu().tolist())},
                gpu_events=[dict(zip(('index','symbol','price','quantity','remaining','wallet'),
                    (int(row[1]),symbols[int(row[2])],row[5],row[6],row[12],row[14]))) for row in event_rows],
                prior_handlers=batches.get(first-1,[]) if batches is not None else None)
        # Keep this exact failure in the unittest result while allowing the
        # independent fill/order, liquidation and lower-precision checks below
        # (including the caller's cancellation/expiry evidence) to complete.
        with self.subTest(dataset=dataset,strategy=name,check='fp64_cpu_account_history'):
            np.testing.assert_array_equal(gpu_accounts,cpu_accounts)
        self.assertEqual(reference.field('margin_balance').item(),simulation._Simulation__assets['USDT']['marginBalance'])
        cpu_logs = simulation._Simulation__tradeLogs
        events = reference.events[reference.events[...,0]!=0].cpu().tolist()
        self.assertEqual(len(events),len(cpu_logs))
        for event,log in zip(events,cpu_logs):
            self.assertEqual((int(times[int(event[1])]),symbols[int(event[2])],event[4]>0),
                             (log['timestamp'],log['positionSymbol'],log['side']=='BUY'))
            self.assertEqual(tuple(event[index] for index in (5,6,10,11,12,14)),
                tuple(log[field] for field in ('price','quantity','profit','tradingFee','totalQuantity','walletBalance')))
        for n,symbol in enumerate(symbols):
            for column,field in enumerate(('quantity','entryPrice','isolatedWalletBalance','allocatedBalance')):
                self.assertEqual(reference.positions[0,n,column].item(),simulation._Simulation__positions[symbol][field] or 0.)
        partial = _partial_exits(cpu_logs)
        liquidation = sum(log['logicSource']=='LIQUIDATION' for log in cpu_logs)
        active = [int(np.count_nonzero(cpu_path[:,2+index])) for index in range(len(symbols))]
        _emit('EXECUTION_MATRIX',cross_position_bars=sum(active[index] for index,config in enumerate(configs) if not config.isolated),
              isolated_position_bars=sum(active[index] for index,config in enumerate(configs) if config.isolated),dataset=dataset,strategy=name,bars=len(times),symbols=len(symbols),
              fp64_cpu_exact=account_exact,account_history_exact=account_exact,
              account_mismatched_values=int(np.count_nonzero(~same)),trades=len(events),partial_exit=partial,
              cpu_liquidations=liquidation,gpu_liquidations=sum(int(event[9])==5 for event in events),
              wallet=float(cpu_path[-1,1]))
        self.assertGreater(len(events),0,'Fixture must exercise actual fills')
        if dataset=='synthetic':
            self.assertTrue(all(count>0 for count in active),'Both margin modes must hold actual positions')
        if name=='orders':
            _emit('MATRIX_UNAVAILABLE',strategy=name,bits=16,reason='no_native_fp16_order_contract')
        for bits in ((32,) if name=='orders' else (16,32)):
            result,path = evaluate(bits)
            self.assertTrue(np.isfinite(path).all())
            differences = np.abs(path-fp64_path)
            changed = np.flatnonzero((path!=fp64_path).any(axis=1))
            actual_events = result.fill_events()
            reference_events = reference.fill_events()
            keys = lambda rows: [(row['index'],row['symbol_index'],row['side'],row['logic_source']) for row in rows]
            left,right = keys(actual_events),keys(reference_events)
            event_differences = sum(a!=b for a,b in zip(left,right))+abs(len(left)-len(right))
            _emit('PRECISION_MATRIX',dataset=dataset,strategy=name,bits=bits,bars=len(times),reference='FP64_GPU',
                trades_fp64=int(fp64_path[-1,0]),trades=int(path[-1,0]),
                wallet_final_abs=float(differences[-1,1]),wallet_path_max_abs=float(differences[:,1].max()),
                wallet_path_max_relative=float((differences[:,1]/np.maximum(np.abs(fp64_path[:,1]),1e-12)).max()),
                margin_path_max_abs=float(np.abs(result.account_history[:,1].cpu().numpy()-gpu_accounts[:,1]).max()),
                quantity_path_max_abs=float(differences[:,2:].max()),trade_count_path_max=int(differences[:,0].max()),
                first_trace_difference_bar=int(changed[0]) if len(changed) else None,event_key_differences=event_differences)
        return cpu_logs,pending,simulation

    def test_synthetic_mixed_margin_and_liquidation(self):
        symbols = ('BTCUSDT','ETHUSDT')
        times = np.arange(48,dtype=np.int64)*60+1767225600
        values = np.asarray([100+math.sin(index/2)*5 for index in range(48)])
        prices = np.asarray([[[v+20*n,v+20*n+2,v+20*n-2,v+20*n] for v in values] for n in range(2)])
        configs = _configs(symbols)
        exposure = (.1,.4,.7,.2,0.,.8,.3,0.)
        analysis = np.asarray([[[1.,exposure[(index+n)%8]] for index in range(48)] for n in range(2)])
        logs,_,_ = self._matrix('synthetic','target',symbols,times,prices,analysis,np.ones((2,1)),configs)
        self.assertGreater(_partial_exits(logs),0)
        momentum = np.broadcast_to((times-times[0])[None,:,None],(2,len(times),1)).astype(np.float64)
        self._matrix('synthetic','momentum',symbols,times,prices,momentum,
                     np.asarray([[.01,.15],[.01,.2]]),configs)
        crash = np.asarray([[[100.,101.,99.,100.],[100.,101.,99.,100.],
                             [100.,101.,40.,50.],[50.,55.,45.,50.],[50.,55.,45.,50.]]])
        for isolated in (True,False):
            configs = [replace(_configs(symbols[:1],20)[0],isolated=isolated)]
            logs,_,_ = self._matrix('liquidation_isolated' if isolated else 'liquidation_cross',
                'target',symbols[:1],times[:5],crash,np.asarray([[[1.,.9]]*5]),np.ones((1,1)),configs,initial=1000.)
            self.assertTrue(any(log['logicSource']=='LIQUIDATION' for log in logs),'Actual liquidation required')

    def test_persistent_order_cancel_replace_partial_exit_and_expiry(self):
        symbols = ('BTCUSDT',)
        times = np.arange(9,dtype=np.int64)*60+1767225600
        prices = np.asarray([[[100.,101.,99.,100.]]*9])
        prices[0,3,2] = 97.
        batches = {0:[[1,1,.2,1,95,0,0,0]],1:[[4,1,0,0,0,0,0,0],[1,1,.29,1,98,0,0,0]],
                   3:[[3,-1,.5,0,0,2,0,1]],4:[[1,1,.9,0,0,0,int(times[5]),0]],5:[[2,-1,0,0,0,0,0,1]],
                   7:[[1,1,.1,1,90,0,0,0]]}
        analysis = np.zeros((1,9,32))
        for index,records in batches.items():
            for slot,record in enumerate(records):
                values = list(record)
                if values[6]: values[6] -= int(times[index])
                analysis[0,index,slot*8:(slot+1)*8] = values
        configs = [replace(_configs(symbols,1)[0],quantity_precision=2)]
        logs,pending,simulation = self._matrix('persistent','orders',symbols,times,prices,analysis,np.ones((1,1)),configs,batches=batches)
        self.assertEqual([log['logicSource'] for log in logs],['ENTRY','EXIT','CLEAR'])
        self.assertEqual([log['quantity'] for log in logs],[.29,.14,.15])
        self.assertEqual(pending[1][0][1],95.)
        self.assertEqual(pending[2][0][1],98.)
        self.assertNotEqual(pending[1][0][0],pending[2][0][0])
        self.assertNotIn(pending[1][0][0],simulation._Simulation__orders)
        self.assertEqual(pending[-1][0][1],90.)
        self.assertEqual(simulation._Simulation__positions[symbols[0]]['allocatedBalance'],0.)
        self._assert_pending_order_boundaries(times,prices,analysis,configs)
        _emit('ORDER_EVIDENCE',cancelled_order_removed=pending[1][0][0] not in simulation._Simulation__orders,
              pending_prices=[pending[1][0][1],pending[2][0][1]],
              partial_exit=sum(log['quantity'] for log in logs if log['logicSource']=='EXIT'),
              expired_entry_fills=sum(log['logicSource']=='ENTRY' and log['timestamp']==int(times[5]) for log in logs),
              logic=[log['logicSource'] for log in logs])

    def _assert_pending_order_boundaries(self,times,prices,analysis,configs):
        """Pending/filled last rows and overlap checkpoints retain CPU timing."""
        gpu_prices = torch.as_tensor(prices,device='cuda',dtype=torch.float64)
        gpu_analysis = torch.as_tensor(analysis,device='cuda',dtype=torch.float64)
        gpu_times = torch.as_tensor(times,device='cuda',dtype=torch.int64)
        strategy = order_batch_strategy()
        for bits in (32,64):
            def evaluate(begin,end,continuation=None,nonfinal=False):
                return GPUSimulator().evaluate(gpu_prices[:,begin:end],gpu_analysis[:,begin:end],[[1.]],configs,
                    strategy=strategy,precision=bits,operation='simulation',initial_balance=_INITIAL,
                    record_events=True,timestamps=gpu_times[begin:end],continuation=continuation,
                    return_continuation=nonfinal)
            full = evaluate(0,len(times))
            for length in (2,3,4):
                with self.subTest(bits=bits,last_bar=length-1,check='pending_allocation_prefix'):
                    prefix = evaluate(0,length)
                    torch.testing.assert_close(prefix.account_history,full.account_history[:length],
                                               rtol=0,atol=0,equal_nan=True)
                    self.assertEqual(prefix.positions[0,0,3].item(),0.)
                    self.assertTrue(math.isnan(prefix.account_history[-1,2].item()))
            for split in (2,3,4,8):
                with self.subTest(bits=bits,split=split,check='pending_allocation_continuation'):
                    first = evaluate(0,split,nonfinal=True)
                    last = evaluate(split-1,len(times),first.continuation)
                    accounts = torch.cat((first.account_history,last.account_history[1:]))
                    torch.testing.assert_close(accounts,full.account_history,rtol=0,atol=0,equal_nan=True)
                    for field in ('stats','positions'):
                        torch.testing.assert_close(getattr(last,field),getattr(full,field),
                                                   rtol=0,atol=0,equal_nan=True)
                    events = last.events.clone()
                    active = events[...,0]!=0
                    events[...,1][active] += split-1
                    torch.testing.assert_close(torch.cat((first.events,events[1:])),full.events,
                                               rtol=0,atol=0,equal_nan=True)
            _emit('ORDER_BOUNDARY_EVIDENCE',bits=bits,prefixes=[2,3,4],splits=[2,3,4,8],
                  final_pending_price=90.,final_allocated=float(full.positions[0,0,3].item()))

    @unittest.skipUnless(os.environ.get('ATM_PORTFOLIO_TEST')=='confirm','Read-only market replay requires confirmation')
    def test_read_only_market_precision_from_initial_state(self):
        from gpu_portfolio_data import load_portfolio, inputs
        bars = int(os.environ.get('ATM_EXECUTION_MATRIX_BARS','720'))
        if not 360<=bars<=1440:
            raise ValueError('ATM_EXECUTION_MATRIX_BARS must be from 360 to 1440')
        symbols,times,prices,base_configs = load_portfolio(bars)
        symbols = tuple(symbols[:2]);prices = prices[:2]
        configs = [replace(config,allocation_ratio=.5,isolated=index==0) for index,config in enumerate(base_configs[:2])]
        names = ['target','momentum']
        private = _PROJECT/'sys/data/common/trading_strategies/tef/functions'
        if (private/'teff_PATHFINDER.py').is_file() and (private/'pathfinder_gpu.cuh').is_file():
            names.append('pathfinder')
        else:
            _emit('MATRIX_UNAVAILABLE',strategy='pathfinder',reason='private_port_not_installed')
        for name in names:
            with self.subTest(strategy=name):
                analysis,parameters = inputs(name,symbols,times,prices)
                self._matrix('market',name,symbols,times,prices,analysis,parameters,configs)
