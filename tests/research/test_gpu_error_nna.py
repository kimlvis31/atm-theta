"""Opt-in, short Stage 8 witness for the preserved first NNA discrepancy.

ATM_GPU_ERROR_NNA=confirm tests/run_tests.py test_gpu_error_nna
No simulations, trading, DB access, model creation on disk, or temporary files.
Only the final diagnostic JSON is exclusively created beside DEFAULT_ARCHIVE.
"""
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time
import unittest

import numpy as np
import torch

from gpu_full_market_config import MODEL_CODE
from gpu_regression_market import DEFAULT_ARCHIVE, Market
from gpu_regression_simulation import PROJECT


SYMBOL, TIMESTAMP = 'BATUSDT', 1719834540
ROOT = DEFAULT_ARCHIVE.parent
REFERENCE = ROOT / 'references' / '20261221T003616869796Z'
MEASUREMENT = ROOT / 'runs' / '20261221T030609653015Z' / 'gpu1' / '20261221T030609827704Z' / 'measurement.json'


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _error(reference, actual):
    left = torch.as_tensor(reference).detach().cpu().double().flatten()
    right = torch.as_tensor(actual).detach().cpu().double().flatten()
    if left.shape != right.shape or not bool(torch.isfinite(left).all() & torch.isfinite(right).all()):
        raise ValueError('Diagnostic requires equally shaped finite values')
    difference, norm = right-left, left.norm()
    return dict(cells=left.numel(), exact_mismatches=int((left != right).sum()),
        relative_l2_percent=None if norm == 0 else float(difference.norm()/norm*100),
        maximum_absolute_error=float(difference.abs().max()),
        zero_reference_changed=int(((left == 0) & (right != 0)).sum()),
        direction_agreement_percent=float((left.sign() == right.sign()).double().mean()*100))


def _cpu_curve(prediction):
    # The exact established evaluateNNA arithmetic, including Python round.
    value = float(prediction)*2-1
    before = math.atan(pow(value/.5, 2))*2/math.pi
    rounded = abs(round(before, 5))
    return dict(centered=value, before_round=before,
                score=rounded if value >= 0 else -rounded)


def _score_kernel(predictions):
    """Call production score_nna and its own unrounded helper on fixed outputs."""
    from research.core.simulation.gpu.analysis import _HEADER, compile_kernel
    path = PROJECT/'sys/data/common/market-analysis/neural_network_analysis/analysis.cu'
    source = 'typedef double real;\ntypedef double score_type;\n'+_HEADER+path.read_text(encoding='utf-8')
    source += '''
extern "C" __global__ void stage8_before_round(const float* p,double* out,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n)out[i]=nna_score_unrounded((double)p[i]*2.0-1.0,0.5,2);
}
'''
    p = predictions.detach().to(device='cuda', dtype=torch.float32).reshape(-1).contiguous()
    valid = torch.ones(len(p), device='cuda', dtype=torch.uint8)
    output = torch.empty(len(p), device='cuda', dtype=torch.float64)
    before = torch.empty_like(output)
    args = (p, valid, output, ctypes.c_int(len(p)), ctypes.c_int(0), ctypes.c_double(.5), ctypes.c_int(2))
    compile_kernel(source, 'score_nna', device=p.device)((len(p)+127)//128, 128, args)
    compile_kernel(source, 'stage8_before_round', device=p.device)(
        (len(p)+127)//128, 128, (p, before, ctypes.c_int(len(p))))
    return output.cpu(), before.cpu()


class _Capture:
    """Observe real normalization/forward inputs without replacing arithmetic."""
    def __init__(self, model):
        self.model = model
        self.prepared = self.predictions = None

    def __getattr__(self, name):
        return getattr(self.model, name)

    def forward(self, inputData):
        self.prepared = inputData.detach().clone()
        self.predictions = self.model.forward(inputData=inputData)
        return self.predictions


def _forward(model, tensor):
    """Read hidden affine output and output logit using non-mutating hooks."""
    network = model._InferenceModel__model
    layers, handles = {}, []
    for name in ('hidden', 'output'):
        def capture(module, args, output, name=name):
            layers[name] = output.detach().cpu().clone()
        handles.append(getattr(network, name).register_forward_hook(capture))
    try:
        predictions = model.forward(inputData=tensor).detach().cpu()
    finally:
        for handle in handles:
            handle.remove()
    return predictions, layers


@unittest.skipUnless(os.environ.get('ATM_GPU_ERROR_NNA') == 'confirm', 'Opt-in preserved NNA discrepancy diagnostic')
class NNAErrorInvestigationTests(unittest.TestCase):
    def test_first_preserved_discrepancy_normalization_forward_score_and_batch(self):
        if not torch.cuda.is_available():
            self.skipTest('CUDA is required; no CPU fallback')
        started = time.perf_counter()
        report = dict(schema=1, status='running', symbol=SYMBOL, timestamp=TIMESTAMP,
            timestamp_utc=datetime.fromtimestamp(TIMESTAMP, timezone.utc).isoformat(),
            scope='One preserved first-discrepancy batch; no CPU simulation rerun',
            alpha=.5, beta=2, numeric_tolerance=0, cases=[], times_seconds={})
        output = ROOT/('stage8_nna_'+str(time.time_ns())+'.json')
        try:
            self._investigate(report)
            report['status'] = 'complete'
        except BaseException as error:
            report.update(status='failed', error=type(error).__name__+': '+str(error))
            raise
        finally:
            report['times_seconds']['total'] = time.perf_counter()-started
            with output.open('x', encoding='utf-8') as stream:
                json.dump(report, stream, separators=(',', ':'), allow_nan=False)
            print('STAGE8_NNA '+json.dumps(dict(status=report['status'], output=str(output),
                seconds=report['times_seconds']['total'], diagnosis=report.get('diagnosis'),
                error=report.get('error')), separators=(',', ':')), flush=True)

    def _investigate(self, report):
        from common.neural_networks.features import buildInputTensor, _fieldIndexes
        from common.neural_networks.inference import createInferenceModel
        from common.neural_networks.model_store import _decodeInferenceData, inferenceModelPath
        from research.core.simulation.gpu.nna import infer_windows
        from research.core.simulation.nna_inference import create_research_inference_model

        begin = time.perf_counter()
        bundle, manifest, measurement = (_read(REFERENCE/'simulation_reference.json'),
            _read(REFERENCE/'cpu_reference.json'), _read(MEASUREMENT))
        self.assertEqual((manifest['status'], manifest['bars'], len(manifest['symbols'])), ('complete', 43201, 10))
        first = next(row for row in measurement['analysis']['first_exact'] if row['module'] == 'NNA')
        self.assertEqual((first['symbol'], first['timestamp'], float(first['cpu']), float(first['gpu'])),
            (SYMBOL, TIMESTAMP, -.00053, -.00054))
        reference_path = REFERENCE/'cpu_reference.npy'
        self.assertEqual(_hash(reference_path), manifest['sha256'])
        self.assertEqual(_hash(reference_path), bundle['files']['cpu_reference.npy'])
        index = (TIMESTAMP-manifest['start'])//60
        field = manifest['fields'].index(['NNA', 'NNA'])
        reference = np.load(reference_path, mmap_mode='r', allow_pickle=False)
        self.assertEqual(reference.shape, (43201, 10, 74))
        anchor = float(reference[index, manifest['symbols'].index(SYMBOL), field])
        self.assertEqual(anchor, float(first['cpu']))
        del reference
        model_path = REFERENCE/'models'/(MODEL_CODE+'.safetensors')
        digest = _hash(model_path)
        self.assertEqual(digest, bundle['identity']['models'][MODEL_CODE])
        self.assertEqual(_hash(inferenceModelPath(PROJECT, MODEL_CODE)), digest)
        data = _decodeInferenceData(model_path.read_bytes(), MODEL_CODE)
        self.assertEqual((data['neuralNetworkType'], data['nKlines'], data['formatVersion']), ('MLP', 8, 2))
        self.assertTrue(all(item['source'] == 'raw' and item['target'] == 'kline' for item in data['inputs']))
        # Reject changed CPU reference arithmetic instead of silently comparing a new baseline.
        source_hashes = bundle['identity']['cpu_sources']
        for relative in ('src/common/neural_networks/features.py', 'src/common/neural_networks/inference.py'):
            self.assertEqual(_hash(PROJECT/relative), source_hashes[relative])
        report['anchors'] = dict(cpu=anchor, gpu=float(first['gpu']), first_exact=first,
            reference=str(REFERENCE), measurement=str(MEASUREMENT), model_sha256=digest,
            cpu_reference_sha256=manifest['sha256'])
        report['environment'] = dict(torch=str(torch.__version__), cuda=torch.version.cuda,
            device=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
            matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
            float32_matmul_precision=torch.get_float32_matmul_precision(),
            preserved_environment=measurement.get('environment'))
        report['times_seconds']['verify_preserved_anchors'] = time.perf_counter()-begin
        batch_start = index//128*128
        first_stamp = manifest['start']+batch_start*60
        stamps = list(range(first_stamp, first_stamp+128*60, 60))
        offset = index-batch_start
        with Market(DEFAULT_ARCHIVE) as market:
            self.assertEqual(market.manifest, bundle['identity']['market_manifest'])
            raw = {'kline': market.rows(SYMBOL, 'kline', stamps[0]-7*60, stamps[-1])}
            report['archive_sha256'] = market.archive_id
        inputs = data['inputs']
        columns = [_fieldIndexes('kline')[item['field'].upper()] for item in inputs]
        windows = torch.tensor([[[raw['kline'][stamp-(7-t)*60][column] for column in columns]
            for t in range(8)] for stamp in stamps], dtype=torch.float64)
        normalized = torch.stack([buildInputTensor(inputs, 8, stamp, raw, {}) for stamp in stamps])
        self.assertTrue(bool(torch.isfinite(windows).all()))
        report.update(inputs=inputs, batch=dict(size=128, first=stamps[0], last=stamps[-1],
            anchor_row=offset, selection='Original full 128-row batch from replay start index 0'),
            raw_anchor_window=windows[offset].tolist(), cpu_normalized_anchor=normalized[offset].tolist(),
            indicator_input_effect=dict(applicable=False,
                reason='Preserved model references raw kline only; indicator outputs cannot alter these inputs. '
                       'Indicator-fed synthetic models in test_optimizer_scale are a separate experiment.'))
        cpu = createInferenceModel(data, device='cpu')
        cpu_single, cpu_layers = _forward(cpu, normalized[offset:offset+1])
        self.assertEqual(_cpu_curve(cpu_single.item())['score'], anchor,
            'Short original CPU inference does not reproduce the preserved CPU score')
        cpu_batch, _ = _forward(cpu, normalized)
        report['cpu_batch_effect'] = _error(cpu_single, cpu_batch[offset:offset+1])
        report['cpu_anchor_forward'] = dict(prediction=cpu_single.item(), **_cpu_curve(cpu_single.item()))
        first_stages = {}
        for bits in (32, 16, 8):
            begin = time.perf_counter()
            try:
                gpu = create_research_inference_model(data, device='cuda', precision=bits)
            except (RuntimeError, NotImplementedError) as error:
                if bits == 32:
                    raise
                report['cases'].append(dict(inference_precision=bits, status='unsupported', reason=str(error)))
                continue
            batch_predictions = {}
            for size in (1, 128):
                selected = slice(offset, offset+1) if size == 1 else slice(None)
                row = 0 if size == 1 else offset
                wrapped = _Capture(gpu)
                prediction, valid = infer_windows(wrapped, windows[selected].cuda())
                self.assertTrue(bool(valid.all()))
                prepared = wrapped.prepared.detach().cpu()
                fixed, layers = _forward(gpu, normalized[selected])
                actual = prediction.detach().cpu()
                batch_predictions[size] = actual[row:row+1].clone()
                scores, before = _score_kernel(actual)
                fixed_scores, _ = _score_kernel(fixed)
                cpu_fixed_score, cpu_fixed_before = _score_kernel(cpu_single)
                item = dict(inference_precision=bits, batch_size=size, status='measured',
                    normalization=_error(normalized[selected], prepared),
                    normalization_anchor=_error(normalized[offset], prepared[row]),
                    fixed_input_forward_anchor=_error(cpu_single, fixed[row:row+1]),
                    normalized_input_effect_at_fixed_inference=_error(fixed, actual),
                    prediction=float(actual[row]), score=float(scores[row]), before_round=float(before[row]),
                    cpu_curve_on_gpu_prediction=_cpu_curve(float(actual[row])),
                    gpu_curve_on_cpu_prediction=dict(before_round=float(cpu_fixed_before[0]), score=float(cpu_fixed_score[0])),
                    fixed_input_gpu_score=float(fixed_scores[row]),
                    score_error_percent=_error([anchor], scores[row:row+1]),
                    hidden_affine=_error(cpu_layers['hidden'], layers['hidden'][row:row+1]),
                    output_logit=_error(cpu_layers['output'], layers['output'][row:row+1]),
                    matches_preserved_gpu=float(scores[row]) == float(first['gpu']))
                if bits == 32:
                    if item['normalization_anchor']['exact_mismatches']:
                        stage = 'normalization'
                    elif item['hidden_affine']['exact_mismatches']:
                        stage = 'hidden_affine'
                    elif item['output_logit']['exact_mismatches']:
                        stage = 'output_logit'
                    elif item['fixed_input_forward_anchor']['exact_mismatches']:
                        stage = 'sigmoid'
                    elif float(scores[row]) != anchor:
                        stage = 'score_curve_or_round'
                    else:
                        stage = 'no_anchor_difference_reproduced'
                    first_stages[str(size)] = stage
                    item['prepared_anchor'] = prepared[row].tolist()
                report['cases'].append(item)
            report.setdefault('gpu_batch_effect', {})[str(bits)] = _error(
                batch_predictions[1], batch_predictions[128])
            if bits == 32:
                # Change only the input representation; keep inference and
                # production normalization implementation fixed at FP32.
                wrapped32 = _Capture(gpu)
                shifted, valid32 = infer_windows(wrapped32, windows.cuda().float())
                self.assertTrue(bool(valid32.all()))
                shifted_score, _ = _score_kernel(shifted)
                report['raw_source_precision_effect_fixed_fp32_inference'] = dict(
                    source_precisions=[64, 32],
                    normalization=_error(normalized, wrapped32.prepared),
                    forward_anchor=_error(batch_predictions[128], shifted[offset:offset+1]),
                    score=float(shifted_score[offset]),
                    score_error_percent=_error([anchor], shifted_score[offset:offset+1]),
                    reason='The preserved model has no indicator inputs; this isolates its actual raw input precision.')
            torch.cuda.synchronize()
            report['times_seconds']['inference_fp'+str(bits)] = time.perf_counter()-begin
            del gpu
        primary = next(item for item in report['cases'] if item.get('inference_precision') == 32 and item.get('batch_size') == 128)
        report['diagnosis'] = dict(first_observed_stage_by_batch=first_stages,
            preserved_gpu_reproduced=primary['matches_preserved_gpu'],
            interpretation='Observed operations only; no formula, tolerance or production change is proposed. '
                           'Different GPU/backend environments can leave the preserved mismatch unreproduced.')
