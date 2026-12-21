"""Opt-in one-factor Research precision diagnostics on the saved public week."""
import hashlib
import json
import os
import time
import unittest

import numpy as np
import psutil
import torch

from common.neural_networks.inference import createModel
from gpu_regression_market import DEFAULT_ARCHIVE
from research.core.optimization.parameter_optimizer import score_results
from research.core.simulation.gpu.engine import GPUSimulator, SymbolConfig
from research.core.simulation.gpu.strategy_registry import FeatureSpec
from research.core.simulation.gpu.streaming import StreamingAnalysis
from research.core.simulation.nna_inference import create_research_inference_model
from test_gpu_indicator_profile import settings
import test_optimizer_scale as scale


def _compare(first, other):
    a, b = first.astype(np.float64), other.astype(np.float64)
    paired = np.isfinite(a) & np.isfinite(b)
    delta = b[paired]-a[paired]
    norm = np.linalg.norm(a[paired])
    different = ((a!=b)&paired) | (np.isfinite(a)!=np.isfinite(b))
    where = np.argwhere(different)
    return dict(pairs=int(paired.sum()),changed=int(different.sum()),
        relative_l2_percent=float(100*np.linalg.norm(delta)/norm) if norm else None,
        max_absolute=float(np.max(abs(delta))) if delta.size else None,
        zero_changed=int(((a==0)&different).sum()),missing=int((np.isnan(a)!=np.isnan(b)).sum()),
        sign_changes=int((np.sign(a[paired])!=np.sign(b[paired])).sum()),
        first=where[np.argmin(where[:,1])].tolist() if len(where) else None)


def _models(network, fields):
    params = {k+'_0':v for k,v in settings().items() if k not in ('IVP','NNA')}
    inputs = [dict(source='analysis',target=code+'_0',field=field,intervalID=0,normalization='minmax')
              for code,field in fields.items()]
    inputs.append(dict(source='raw',target='kline',field='CLOSEPRICE',normalization='minmax'))
    metadata = dict(formatVersion=2,analysisScope='combined',neuralNetworkType=network,
                    nKlines=16,hiddenSize=64,device='cpu',inputs=inputs,minInterval=60)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7149)
        metadata['stateDict'] = createModel(metadata).state_dict()
    models = {bits:create_research_inference_model(metadata,device='cuda',precision=bits)
              for bits in (32,16,8)}
    return params,models


class TradingErrorTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('ATM_STAGE8_WINDOW')=='confirm','Isolated WMA candidate replay')
    def test_wma_window_boundaries_and_account_effect(self):
        """Compare independent WMA candidates to unchanged production, holding all other fields fixed."""
        from dataclasses import replace
        from gpu_full_market_config import MODEL_CODE
        from gpu_regression_search import _workload
        from common.neural_networks.model_store import _decodeInferenceData
        from test_gpu_error_arithmetic import _diagnostic

        symbols,raw,digits = scale.PublicMarketReplayTests()._markets()
        weights = DEFAULT_ARCHIVE.parent/'search'/'models'/(MODEL_CODE+'.safetensors')
        metadata = _decodeInferenceData(weights.read_bytes(),MODEL_CODE)
        model = create_research_inference_model(metadata,device='cuda',precision=32)
        self.assertTrue(all(item['source']=='raw' for item in model.getInputs()))
        binding,features,columns,_,_ = _workload(MODEL_CODE)
        column, = columns['WMA']
        decimals = [digits[s]['price'] for s in symbols]
        configs = [SymbolConfig(isolated=True,leverage=1,allocation_ratio=1/len(symbols),
                    price_precision=digits[s]['price'],quantity_precision=digits[s]['quantity'],
                    quote_precision=digits[s]['quote']) for s in symbols]
        capital = 100000.
        simulator = GPUSimulator()
        candidates = torch.linspace(.1,.9,257,dtype=torch.float64,device='cuda').reshape(-1,1)
        report = dict(symbols=symbols,bars=10080,start=scale._START,model=MODEL_CODE,
                      scope='Stage 7 scale-test policy, 3-symbol archive. Only WMA varies. Fixed raw NNA.',
                      capital=capital,coefficient=.4321,parameter_bits=32,candidates=257,results=[])
        for period in (14,15):
            selected = list(features)
            selected[column] = replace(selected[column],parameters=(('nSamples',period),))
            for bits in (64,32):
                engine = StreamingAnalysis(digits,dict.fromkeys(symbols,tuple(selected)),precision=bits,
                    engine_precision=bits,models={MODEL_CODE:model})
                try:
                    packed = engine.prepare(raw)
                finally:
                    engine.clear()
                values = packed.features
                source = packed.prices[:,:,3].double().cpu().numpy()
                if bits==64:
                    reference = values[:,:,column].cpu().numpy()
                for label,mode,refresh in (('original',0,0),('direct',1,0),('refresh',3,period)):
                    _,alternative,timing = _diagnostic(source,decimals,bits,1,mode,refresh,samples=period)
                    if mode==0:
                        np.testing.assert_array_equal(alternative,values[:,:,column].cpu().numpy())
                    trial = values.clone()
                    trial[:,:,column] = torch.as_tensor(alternative,device=trial.device,dtype=trial.dtype)
                    signal = scale._commodity_policy(trial)
                    options = dict(initial_balance=capital,engine_precision=bits,analysis_precision=bits,
                                   inference_precision=32,strategy_parameter_precision=32,symbol_names=symbols)
                    result = simulator.evaluate(packed.prices,signal,[[.4321]],configs,record_events=True,**options)
                    direction = signal[:,:,0].cpu().numpy()
                    balance = result.field('wallet_balance').item()
                    fills = result.fill_events()
                    if mode==0:
                        base_direction,base_balance,base_fills = direction,balance,fills
                    item = dict(period=period,bits=bits,candidate=label,vs_fp64=_compare(reference,alternative),
                        diagnostic_time=timing,direction_vs_original=_compare(base_direction,direction),
                        balance=balance,trades=len(fills),fill_trace_exact=fills==base_fills,
                        balance_change_percent=100*(balance/base_balance-1))
                    if bits==32:
                        batch = simulator.evaluate(packed.prices,signal,candidates,configs,operation='optimization',**options)
                        scores = score_results(batch,capital).cpu().numpy()
                        self.assertTrue(np.isfinite(scores).all())
                        ranks = np.argsort(np.argsort(-scores,kind='stable'))
                        if mode==0:
                            base_scores,base_ranks = scores,ranks
                        item.update(score_vs_original=_compare(base_scores[None],scores[None]),
                                    rank_changes=int((base_ranks!=ranks).sum()),winner=int(ranks.argmin()))
                    report['results'].append(item)
        path = DEFAULT_ARCHIVE.parent/('stage8_window_'+str(time.time_ns())+'.json')
        with path.open('x',encoding='utf-8') as target:
            json.dump(report,target,allow_nan=False)
        print('STAGE8_WINDOW',path.name)

    @unittest.skipUnless(os.environ.get('ATM_STAGE8_TRADING')=='confirm','Archived GPU study only')
    def test_precision_to_decisions_and_ranks(self):
        replay = scale.PublicMarketReplayTests()
        symbols,raw,digits = replay._markets()
        fields = replay._input_fields
        bars = 10080
        self.assertTrue(all(len(raw[s]['kline'])==bars for s in symbols))
        capital, coefficient = 100000., .4321
        configs = [SymbolConfig(isolated=True,leverage=1,allocation_ratio=1/len(symbols),
                    price_precision=digits[s]['price'],quantity_precision=digits[s]['quantity'],
                    quote_precision=digits[s]['quote']) for s in symbols]
        candidates = torch.linspace(.1,.9,257,device='cuda',dtype=torch.float64).reshape(-1,1)
        report = dict(symbols=symbols,bars=bars,start=scale._START,fields=fields,capital=capital,
            scale=coefficient,policy='test_optimizer_scale._commodity_policy, target_strategy',
            inputs='15 indicator columns and raw close, minmax, 16 bars, seed 7149',
            comparison='one factor changed per edge, no FP64 search',
            timing='Only GPU analysis from loaded rows through simulation and optional search. Includes first compile.',
            memory='RSS sampled after CUDA sync, PyTorch allocation peak per case, MiB',
            search='257 FP64 source coefficients linearly spaced .1 through .9, FP32 engine',
            results={})
        with scale._ARCHIVE.open('rb') as source:
            report['market_sha256'] = hashlib.file_digest(source,'sha256').hexdigest()
        process = psutil.Process()
        for network in ('MLP','CNN','RNN'):
            params,models = _models(network,fields)
            columns = tuple(FeatureSpec(code,0,'indicator',field,code,tuple(params[code+'_0'].items()))
                            for code,field in fields.items())
            ivp = dict(nSamples=30,gammaFactor=.05,deltaFactor=1.,prominence=.1,distance=5,height=.5)
            columns += (FeatureSpec('IVP',0,'indicator','NB4','IVP',tuple(ivp.items())),
                        FeatureSpec('NN0',0,'indicator','NNA','NNA',(('nnCode','profile'),),closed=False))
            configs_by_case = {'reference':(64,64,32,32),'analysis':(64,32,32,32),
                               'engine':(32,32,32,32),'coefficients':(32,32,16,32),
                               'nn16':(32,32,32,16),'nn8':(32,32,32,8)}
            measurements = report['results'][network] = {}
            observed = {}
            for label,(engine,indicators,parameters,inference) in configs_by_case.items():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                stream = StreamingAnalysis(digits,dict.fromkeys(symbols,columns),precision=indicators,
                    engine_precision=engine,models={'profile':models[inference]},
                    analysis_parameters={s:{0:params} for s in symbols})
                try:
                    packed = stream.prepare(raw)
                finally:
                    stream.clear()
                signals = scale._commodity_policy(packed.features)
                options = dict(initial_balance=capital,engine_precision=engine,analysis_precision=indicators,
                    strategy_parameter_precision=parameters,inference_precision=inference,symbol_names=symbols)
                simulator = GPUSimulator()
                single = simulator.evaluate(packed.prices,signals,[[coefficient]],configs,
                    record_events=True,**options)
                torch.cuda.synchronize()
                middle = time.perf_counter()
                if engine==32:
                    batch = simulator.evaluate(packed.prices,signals,candidates,configs,operation='optimization',**options)
                    scores = score_results(batch,capital)
                    self.assertTrue(bool(torch.isfinite(scores).all()))
                    torch.cuda.synchronize()
                stop = time.perf_counter()
                elapsed = middle-start
                result = dict(precision=[engine,indicators,parameters,inference],seconds=elapsed,
                    kips=bars*len(symbols)/1000/elapsed,rss=process.memory_info().rss/2**20,
                    vram=torch.cuda.max_memory_allocated()/2**20,stats_dtype=str(single.stats.dtype))
                self.assertEqual(single.stats.dtype,torch.float64)
                fills = single.fill_events()
                result.update(trades=len(fills),balance=single.field('wallet_balance').item())
                self.assertGreater(len(fills),0)
                series = dict(prices=packed.prices,ordinary=packed.features[:,:,:-1],
                              nna=packed.features[:,:,-1],direction=signals[:,:,0],exposure=signals[:,:,1],
                              wallet=single.account_history[:,0][None])
                current = {key:value.cpu().numpy() for key,value in series.items()}
                self.assertTrue(np.isfinite(current['nna']).any(axis=1).all())
                current['fills'] = fills
                if label=='analysis':
                    # Keep production signals untouched. Isolate reduction precision and the NNA column.
                    fixed = packed.features.double()
                    direction = scale._commodity_policy(fixed)[:,:,0].cpu().numpy()
                    baseline = observed['reference']
                    fixed[:,:,-1] = torch.as_tensor(baseline['nna'],device=fixed.device)
                    held = scale._commodity_policy(fixed)[:,:,0].cpu().numpy()
                    result['direction_controls'] = dict(
                        reduction_only=_compare(direction,current['direction']),
                        all_features_fixed_reduction=_compare(baseline['direction'],direction),
                        ordinary_only_fixed_reduction=_compare(baseline['direction'],held),
                        nna_only_on_changed_indicators=_compare(held,direction))
                    del fixed
                if engine==32:
                    values = scores.cpu().numpy()
                    order = np.argsort(-values,kind='stable')
                    current.update(ranks=np.argsort(order),scores=values,
                                   counts=batch.field('trade_count').cpu().numpy())
                    result.update(search_seconds=stop-middle,search_kips=len(values)*len(symbols)*(bars-1)/1000/(stop-middle),
                        winner=int(order[0]),best_fills=int(current['counts'][order[0]]),
                        no_fills=int((current['counts']==0).sum()))
                    del batch,scores
                observed[label] = current
                measurements[label] = result
                if label!='reference':
                    parent = dict(analysis='reference',engine='analysis').get(label,'engine')
                    left = observed[parent]
                    diff = {k:_compare(left[k],current[k]) for k in series}
                    old = measurements[parent]
                    diff.update(against=parent,balance_change_percent=100*(result['balance']/old['balance']-1),
                        fill_count_change_percent=100*(result['trades']/old['trades']-1))
                    position = next((i for i,pair in enumerate(zip(left['fills'],fills))
                                     if pair[0]!=pair[1]),min(len(left['fills']),len(fills)))
                    if position<max(len(left['fills']),len(fills)):
                        diff['first_fill_difference'] = [rows[position] if position<len(rows) else None
                                                         for rows in (left['fills'],fills)]
                    if 'ranks' in left and 'ranks' in current:
                        diff['rank_change_percent'] = 100*float(np.mean(left['ranks']!=current['ranks']))
                        diff['score'] = _compare(left['scores'][None],current['scores'][None])
                    result['delta'] = diff
                del single,signals,packed,series
            print('STAGE8_TRADING',network,[(k,v['trades'],v.get('winner')) for k,v in measurements.items()])
            del models,observed
        path = DEFAULT_ARCHIVE.parent/('stage8_trading_'+str(time.time_ns())+'.json')
        with path.open('x',encoding='utf-8') as target:
            json.dump(report,target,allow_nan=False)
        print('STAGE8_TRADING',path.name)
