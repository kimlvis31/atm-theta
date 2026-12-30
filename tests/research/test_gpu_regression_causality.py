"""Short future-perturbation witnesses; no DB, saved models or live trading.

Run explicitly with tests/run_tests.py test_gpu_regression_causality.
ATM_GPU_CAUSALITY_REFERENCE optionally names an existing absolute directory
for the immutable CPU reference. Missing/invalid CUDA cases remain skips or
failures; this module does not claim day/week or double-buffer coverage.
"""
import copy
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import unittest

import torch

from test_gpu_analysis import PACKAGES, PRECISIONS, marketRows
from test_gpu_indicator_profile import settings


BARS, CUTOFF = 96, 60
SYMBOLS = ('CAUSAL_A', 'CAUSAL_B')


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _plain(value):
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if hasattr(value, 'item'):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return 'nan' if math.isnan(value) else '+inf' if value > 0 else '-inf'
    return value


def _fixture(missing=True):
    baseline = {symbol: marketRows(BARS, missing=missing) for symbol in SYMBOLS}
    changed = copy.deepcopy(baseline)
    for target, table in changed[SYMBOLS[0]].items():
        for timestamp, row in table.items():
            index = timestamp//60
            if index < CUTOFF:
                continue
            if target == 'kline':
                for column in range(2, 6):
                    if row[column] is not None:
                        row[column] *= 1.6+.25*math.sin(index)
                columns = range(7, 11)
            elif target == 'depth':
                columns = range(2, 14)
            elif target == 'aggTrade':
                columns = range(2, 8)
            else:
                columns = range(2, 5)
            for column in columns:
                if row[column] is not None:
                    row[column] *= 1.3+.4*math.cos(index*.7+column)
    return baseline, changed


class _Model:
    """Fixed untrained MLP; the same weights and FP32 inference in both runs."""
    def __init__(self, device, higher=False):
        self.inputs = [dict(source='raw',target='metric',field='OPENINTEREST',normalization='minmax')]
        if higher:
            self.inputs += [dict(source='raw',target='kline',field='CLOSEPRICE',normalization='zscore'),
                dict(source='aggregated',target='kline',field='CLOSEPRICE',intervalID=2,normalization='maxabs')]
        self.model = torch.nn.Sequential(torch.nn.Flatten(),torch.nn.Linear(8*len(self.inputs),8),
            torch.nn.Tanh(),torch.nn.Linear(8,1),torch.nn.Sigmoid()).to(device).eval()
        with torch.no_grad():
            for index, parameter in enumerate(self.model.parameters()):
                parameter.copy_(torch.linspace(-.3+index*.02,.4+index*.02,parameter.numel(),
                    device=device).reshape_as(parameter))

    def getInputs(self): return self.inputs
    def getNKlines(self): return 8
    def getDevice(self): return str(next(self.model.parameters()).device)
    def getAnalysisScope(self): return 'interval'

    def forward(self, inputData):
        if inputData.ndim == 2:
            inputData = inputData[None]
        with torch.no_grad():
            return self.model(inputData.float())


def _cpu_conditions(baseline, changed):
    from common.neural_networks import features
    modules = dict(PACKAGES, IVP='interpreted_volume_profile',NNA='neural_network_analysis')
    sources = {}
    for code, package in modules.items():
        module = importlib.import_module('data.common.market-analysis.'+package+'.analysis')
        sources[code] = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
    sources['features'] = hashlib.sha256(Path(features.__file__).read_bytes()).hexdigest()
    sources['witness'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    import numpy
    import scipy
    model = _Model('cpu')
    return dict(schema=1,bars=BARS,cutoff=CUTOFF,symbols=SYMBOLS,precisions=PRECISIONS,
        input_sha256=_digest(_plain([baseline,changed])),parameters=_plain(settings()),sources=sources,
        model_weights=_plain([parameter.detach().tolist() for parameter in model.model.parameters()]),
        torch=torch.__version__,numpy=numpy.__version__,scipy=scipy.__version__)


def _cpu_outputs(raw):
    parameters = settings()
    parameters['NNA'] = dict(nnCode='causal',alpha=.5,beta=2)
    packages = dict(PACKAGES,IVP='interpreted_volume_profile',NNA='neural_network_analysis')
    result = {}
    model = _Model('cpu')
    for symbol, rows in raw.items():
        result[symbol] = {}
        for code, package in packages.items():
            module = importlib.import_module('data.common.market-analysis.'+package+'.analysis')
            records, exposed = {}, []
            for timestamp in rows['kline']:
                module.generate(intervalID=0,precisions=PRECISIONS,timestamp=timestamp,
                    klines=rows['kline'],depths=rows['depth'],aggTrades=rows['aggTrade'],
                    metrics=rows['metric'],analysisResults=records,rawTimestamp=timestamp,
                    dataRaw=rows,dataAggregated={},neuralNetworks={'causal':model},**parameters[code])
                exposed.append(_plain(module.linearize(0,code,records[timestamp])))
            result[symbol][code] = exposed
    return result


def _cpu_reference(baseline, changed):
    conditions = _cpu_conditions(baseline, changed)
    condition_hash = _digest(conditions)
    configured = os.environ.get('ATM_GPU_CAUSALITY_REFERENCE')
    path = None
    if configured:
        directory = Path(configured)
        if not directory.is_absolute() or not directory.is_dir():
            raise ValueError('ATM_GPU_CAUSALITY_REFERENCE must be an existing absolute directory')
        path = directory/'cpu_causality_reference.json'
        if path.exists():
            saved = json.loads(path.read_text(encoding='utf-8'))
            if saved.get('condition_sha256') != condition_hash or _digest(saved.get('conditions')) != condition_hash:
                raise ValueError('CPU causality reference conditions changed; refusing reuse or overwrite')
            if saved.get('output_sha256') != _digest(saved.get('outputs')):
                raise ValueError('CPU causality reference is incomplete or corrupted')
            print('CAUSALITY_CPU_REFERENCE reused',condition_hash,flush=True)
            return saved['outputs']
    outputs = [_cpu_outputs(baseline),_cpu_outputs(changed)]
    if path is not None:
        payload = dict(condition_sha256=condition_hash,conditions=conditions,
            output_sha256=_digest(outputs),outputs=outputs)
        with path.open('x',encoding='utf-8') as stream:
            stream.write(_json(payload))
    print('CAUSALITY_CPU_REFERENCE generated',condition_hash,'preserved='+str(path is not None),flush=True)
    return outputs


class CPUCausalityTests(unittest.TestCase):
    def test_original_17_cpu_modules_ignore_other_symbol_future_rows_with_frozen_reference(self):
        baseline, changed = _fixture()
        self.assertEqual(_plain(baseline[SYMBOLS[1]]),_plain(changed[SYMBOLS[1]]))
        for target in baseline[SYMBOLS[0]]:
            left, right = baseline[SYMBOLS[0]][target],changed[SYMBOLS[0]][target]
            self.assertEqual([left[t] for t in left if t<CUTOFF*60],[right[t] for t in right if t<CUTOFF*60])
            self.assertNotEqual([left[t] for t in left if t>=CUTOFF*60],[right[t] for t in right if t>=CUTOFF*60])
        original, perturbed = _cpu_reference(baseline,changed)
        self.assertEqual(len(original[SYMBOLS[0]]),17)
        for symbol in SYMBOLS:
            for code, values in original[symbol].items():
                with self.subTest(symbol=symbol,module=code):
                    other = perturbed[symbol][code]
                    # Each original CPU module sees its entire future dictionary.
                    # Passing only prefixes would hide accidental future reads.
                    for index in range(CUTOFF):
                        self.assertEqual(values[index],other[index],
                            'first past mismatch %s %s timestamp=%s'%(symbol,code,index*60))
                    if symbol == SYMBOLS[1]:
                        self.assertEqual(values,other)
                    else:
                        self.assertNotEqual(values[CUTOFF:],other[CUTOFF:],code+' future fixture was not observed')


def _specs():
    from research.core.simulation.gpu.analysis import _PACKAGES
    from research.core.simulation.gpu.strategy_registry import FeatureSpec
    cases = settings()
    cases['NNA'] = dict(nnCode='causal',alpha=.5,beta=2)
    specs, selections = [], {}
    for code, parameters in cases.items():
        fields = ('NNA',) if code=='NNA' else _PACKAGES[code][1]
        start = len(specs)
        specs += [FeatureSpec(code+'_'+field,0,'indicator',field,code,tuple(parameters.items()),closed=code!='NNA')
            for field in fields]
        selections[code] = slice(start,len(specs))
    for interval, closed in ((1,True),(1,False),(2,True),(2,False),(5,True),(5,False)):
        specs.append(FeatureSpec('higher_%s_%s'%(interval,closed),interval,'kline',5,closed=closed))
    specs += [FeatureSpec('forming_sma',2,'indicator','SMA','SMA',(('nSamples',3),),closed=False)]
    return tuple(specs),selections


@unittest.skipUnless(torch.cuda.is_available(),'CUDA required; unavailable coverage is not a pass')
class GPUCausalityTests(unittest.TestCase):
    def _equal(self, left, right, label):
        torch.testing.assert_close(left,right,rtol=0,atol=0,equal_nan=True,msg=label)

    def _changed(self, left, right, label):
        equal = (left==right)|(torch.isnan(left)&torch.isnan(right))
        self.assertFalse(bool(equal.all()),label+' future fixture was not processed')

    def test_17_gpu_modules_and_closed_forming_higher_bars_ignore_one_symbol_future_across_chunks(self):
        from research.core.simulation.gpu.streaming import StreamingAnalysis
        baseline, changed = _fixture()
        specs, selections = _specs()
        outputs = []
        for raw in (baseline,changed):
            engine = StreamingAnalysis(dict.fromkeys(SYMBOLS,PRECISIONS),dict.fromkeys(SYMBOLS,specs),
                precision=32,models={'causal':_Model('cuda')},max_bytes=128*1024*1024)
            try:
                outputs.append(engine.prepare(raw).features.clone())
            finally:engine.clear()
        left, right = outputs
        self._equal(left[:,:CUTOFF],right[:,:CUTOFF],'all past indicators/higher bars')
        self._equal(left[1],right[1],'unchanged symbol including its future')
        for code, selection in selections.items():
            with self.subTest(module=code):
                self.assertTrue(bool(torch.isfinite(left[0,:,selection]).any()),code+' has no exercised output')
                self._changed(left[0,CUTOFF:,selection],right[0,CUTOFF:,selection],code)
        for raw, expected in zip((baseline,changed),outputs):
            engine = StreamingAnalysis(dict.fromkeys(SYMBOLS,PRECISIONS),dict.fromkeys(SYMBOLS,specs),
                precision=32,models={'causal':_Model('cuda')},max_bytes=128*1024*1024)
            try:
                chunks=[];begin=0
                # 59/60 crosses hourly, five-minute and three-minute boundaries.
                for end in (59,60,61,BARS):
                    piece={s:{target:{t:row for t,row in table.items() if begin*60<=t<end*60}
                        for target,table in raw[s].items()} for s in SYMBOLS}
                    chunks.append(engine.prepare(piece).features.clone());begin=end
                self._equal(torch.cat(chunks,dim=1),expected,'chunked versus full-history causality witness')
            finally:engine.clear()

    def test_nna_raw_and_higher_input_windows_normalization_predictions_and_scores_are_causal(self):
        from research.core.simulation.gpu.pipeline import prepare_market
        from research.core.simulation.gpu.nna import market_windows,infer_windows
        from research.core.simulation.gpu.strategy_registry import FeatureSpec
        from research.core.simulation.gpu.analysis import precompute_nna
        baseline, changed = _fixture()
        model = _Model('cuda',higher=True)
        spec=FeatureSpec('NNA',0,'indicator','NNA','NNA',(('nnCode','causal'),),closed=False)
        witnesses=[]
        for raw in (baseline,changed):
            context=prepare_market(raw,dict.fromkeys(SYMBOLS,PRECISIONS),(spec,),precision=32,
                models={'causal':model},max_bytes=128*1024*1024)
            try:
                windows=market_windows(context,SYMBOLS[0],model,tuple(range(BARS)))
                captured=[]
                # Capture the actual normalized inputs without changing forward.
                handle=model.model.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach().clone()))
                try:predictions,valid=infer_windows(model,windows)
                finally:handle.remove()
                normalized=torch.cat(captured)
                features=torch.tensor([[float('nan') if row[2] is None else row[2]]
                    for row in raw[SYMBOLS[0]]['metric'].values()],device='cuda',dtype=torch.float64)
                raw_model=_Model('cuda')
                score=precompute_nna(raw_model,features,alpha=.5,beta=2,precision=32)['NNA']
                witnesses.append((windows.clone(),normalized,predictions,valid,score))
            finally:context.clear()
        for label,left,right in zip(('windows','normalization','predictions','valid','score'),*witnesses):
            with self.subTest(stage=label):
                self._equal(left[:CUTOFF],right[:CUTOFF],label)
                if label!='valid':self._changed(left[CUTOFF:],right[CUTOFF:],label)

    def test_original_strategy_cross_account_fills_and_candidate_prefix_scores_are_causal(self):
        from research.core.simulation.gpu.engine import GPUSimulator,SymbolConfig
        from data.common.trading_strategies.example_momentum.gpu import momentum_strategy
        from research.core.optimization.parameter_optimizer import ScoreConfig,score_results
        baseline,changed=_fixture(missing=False)
        def tensors(raw):
            prices=torch.tensor([[row[2:6] for row in raw[s]['kline'].values()] for s in SYMBOLS],
                device='cuda',dtype=torch.float32)
            times=torch.arange(BARS,device='cuda',dtype=torch.int64)*60
            signals=times.float()[None,:,None].expand(2,-1,-1).contiguous()
            return prices,signals,times
        configs=[SymbolConfig(isolated=False,allocation_ratio=.5,price_precision=5,quantity_precision=3) for _ in SYMBOLS]
        candidates=((.001,1.),(.002,1.),(.004,1.))
        for candidate in candidates:
            runs=[];prefix_scores=[]
            for raw in (baseline,changed):
                prices,signals,times=tensors(raw)
                simulator=GPUSimulator()
                trace=torch.empty((BARS,4),device='cuda',dtype=torch.float64)
                options=dict(strategy=momentum_strategy(),engine_precision=32,analysis_precision=32,
                    strategy_parameter_precision=32,initial_balance=100000.,timestamps=times)
                result=simulator.evaluate(prices,signals,[candidate],configs,trace=trace,record_events=True,**options)
                runs.append((trace,result))
                prefix=simulator.evaluate(prices[:,:CUTOFF],signals[:,:CUTOFF],[candidate],configs,
                    **dict(options,timestamps=times[:CUTOFF]))
                self._equal(trace[CUTOFF-1,3:4],prefix.field('wallet_balance'),'prefix wallet witness')
                prefix_scores.append(score_results(prefix,100000.,ScoreConfig()))
                self.assertTrue(bool(torch.isfinite(prefix_scores[-1]).all()),'Candidate prefix score must be valid')
            with self.subTest(candidate=candidate):
                left,right=runs
                self._equal(left[0][:CUTOFF],right[0][:CUTOFF],'trade counts/positions/shared wallet')
                for name in ('events','account_history'):
                    self._equal(getattr(left[1],name)[:CUTOFF],getattr(right[1],name)[:CUTOFF],name)
                # State/tracker buffers are defined only on actual event rows.
                active=(left[1].events[:CUTOFF,...,0]!=0).any(-1)
                for name in ('event_states','event_tracker'):
                    self._equal(getattr(left[1],name)[:CUTOFF][active],getattr(right[1],name)[:CUTOFF][active],name)
                self.assertGreater(float(left[0][CUTOFF-1,0]),0.,'Past trading must actually occur')
                self._changed(left[0][CUTOFF:],right[0][CUTOFF:],'future account trace')
                self._equal(prefix_scores[0],prefix_scores[1],'same-candidate prefix score')


def tearDownModule():
    print('CAUSALITY_SCOPE CPU original17; GPU FP32 original17 + 3m/5m/1h closed/forming; '
        'NNA windows/normalization/predictions/scores; original momentum strategy, two-symbol CROSS account, '
        'fills/account snapshots and three candidate prefix scores. NOT COVERED: combined-analysis scheduler, '
        '1d/7d boundaries, double buffering, LIMIT/cancel/resume, production optimizer loop, '
        'CPU account/order causality, unfilled order-request buffers, true public receipt timestamps '
        'or late-arrival scheduling.',flush=True)
