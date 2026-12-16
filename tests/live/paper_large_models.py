"""Opt-in 100 MB paper fixtures; never changes CACs or existing model files.

Run via tests/run_tests.py paper_large_models. ATM_PAPER_LARGE=prepare writes
missing fixtures; verify only reloads. Without that variable only plans run.
"""
import gc
import json
import math
import os
import time
import unittest
from copy import deepcopy

from paper_models import ROOT, MODEL_PREFIX, CONFIRMED_SYMBOLS, build_plan, model_specs


LARGE_PREFIX = 'ATM_PAPER_100M_'
TARGET_PARAMETERS = 25_000_000


def large_code(small_code):
    if small_code not in model_specs():
        raise ValueError('Unknown small paper fixture code: ' + str(small_code))
    return LARGE_PREFIX + small_code[len(MODEL_PREFIX):]


def parameter_count(metadata, hidden=None):
    hidden = metadata['hiddenSize'] if hidden is None else hidden
    features = len(metadata['inputs'])
    network = metadata['neuralNetworkType']
    if network == 'MLP':
        return hidden * (metadata['nKlines'] * features + 2) + 1
    if network == 'CNN':
        return hidden * (3 * features + 2) + 1
    return hidden * hidden + hidden * (features + 3) + 1


def large_specs(symbols):
    """Use only the eleven models referenced by the exact CPU5/CUDA45 plan."""
    used = {item['nna']['code'] for item in build_plan(symbols)}
    result = {}
    for code, original in model_specs().items():
        if code not in used:
            continue
        metadata = deepcopy(original)
        if metadata['neuralNetworkType'] == 'RNN':
            coefficient = len(metadata['inputs']) + 3
            estimate = (math.sqrt(coefficient ** 2 + 4 * (TARGET_PARAMETERS - 1)) - coefficient) / 2
        else:
            estimate = (TARGET_PARAMETERS - 1) / (parameter_count(metadata, 1) - 1)
        lower = max(1, math.floor(estimate))
        metadata['hiddenSize'] = min((lower, lower + 1),
                                     key=lambda value: abs(parameter_count(metadata, value) - TARGET_PARAMETERS))
        metadata['neuralNetworkCode'] = large_code(code)
        result[large_code(code)] = metadata
    if len(result) != 11:
        raise ValueError('The confirmed allocation must reference eleven shared models')
    return result


def _fixture(metadata):
    """Same sin(index + parameter ordinal)*.05 weights as small fixtures, chunked."""
    import torch
    from common.neural_networks.inference import createModel
    with torch.random.fork_rng(devices=[]):
        model = createModel(metadata)
    with torch.no_grad():
        for ordinal, parameter in enumerate(model.parameters(), 1):
            flat = parameter.view(-1)
            for start in range(0, flat.numel(), 262144):
                stop = min(start + 262144, flat.numel())
                values = torch.arange(start, stop, dtype=torch.float32)
                flat[start:stop].copy_(torch.sin(values + ordinal) * 0.05)
    return model


def _check_stored(stored, metadata, model):
    import torch
    if stored is None:
        raise FileNotFoundError('Prepare missing fixture: ' + metadata['neuralNetworkCode'])
    actual = {key: value for key, value in stored.items() if key not in ('stateDict', 'revision')}
    if actual != metadata or set(stored['stateDict']) != set(model.state_dict()):
        raise FileExistsError('Existing large fixture metadata differs: ' + metadata['neuralNetworkCode'])
    for name, tensor in model.state_dict().items():
        if not torch.equal(tensor, stored['stateDict'][name]):
            raise FileExistsError('Existing large fixture weights differ: ' + metadata['neuralNetworkCode'])


def run_large_models(mode, symbols):
    if mode not in ('prepare', 'verify'):
        raise ValueError('ATM_PAPER_LARGE must be prepare or verify')
    import psutil
    import torch
    from common.neural_networks.inference import createInferenceModel
    from common.neural_networks.model_store import inferenceModelPath, loadInferenceData, saveInferenceModel
    specs = large_specs(symbols)
    if mode == 'verify' and not torch.cuda.is_available():
        raise RuntimeError('CUDA45 verification requires CUDA; no CPU fallback permitted')
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for code, metadata in specs.items():
            started = time.perf_counter()
            # Standard persistence makes several complete snapshots. Leave ample
            # headroom before allocating, and never retain all eleven models.
            if psutil.virtual_memory().available < 1024 ** 3:
                raise MemoryError('At least 1 GiB available RAM required for one large fixture')
            model = stored = inference = output = None
            try:
                path = inferenceModelPath(ROOT, code)
                model = _fixture(metadata)
                count = sum(parameter.numel() for parameter in model.parameters())
                if count != parameter_count(metadata):
                    raise RuntimeError('Standard architecture parameter count changed')
                stored = loadInferenceData(ROOT, code)
                created = stored is None
                if created and mode == 'prepare':
                    stored = saveInferenceModel(ROOT, code, metadata, model, overwrite=False)
                _check_stored(stored, metadata, model)
                model = None
                finite = None
                if mode == 'verify':
                    # Reload persisted bytes, then honor the actual metadata device.
                    stored = None
                    stored = loadInferenceData(ROOT, code)
                    if metadata['device'] == 'cuda':
                        free, _ = torch.cuda.mem_get_info()
                        if free < 512 * 1024 ** 2:
                            raise MemoryError('At least 512 MiB free CUDA memory required')
                    inference = createInferenceModel(stored)
                    if inference.getDevice() != metadata['device']:
                        raise RuntimeError('Large fixture device differs from its allocation')
                    output = inference.forward(torch.zeros(1, metadata['nKlines'], len(metadata['inputs'])))
                    finite = tuple(output.shape) == (1, 1) and bool(torch.isfinite(output).all().item())
                    if not finite:
                        raise RuntimeError('Large fixture batch=1 output is invalid')
                print(json.dumps({'event': 'paper_large_model', 'mode': mode, 'code': code,
                                  'created': created, 'parameters': count, 'bytes': path.stat().st_size,
                                  'hiddenSize': metadata['hiddenSize'], 'device': metadata['device'],
                                  'sha256': stored['revision'], 'outputFinite': finite,
                                  'seconds': round(time.perf_counter() - started, 3)}, allow_nan=False), flush=True)
            finally:
                model = stored = inference = output = None
                gc.collect()
                if torch.cuda.is_initialized():
                    torch.cuda.empty_cache()
    finally:
        torch.set_num_threads(previous_threads)


class PaperLargeModelTests(unittest.TestCase):
    def test_plan_or_explicit_models(self):
        mode = os.environ.get('ATM_PAPER_LARGE')
        if mode:
            from test_live_paper import selection
            symbols = selection()
            if tuple(symbols) != CONFIRMED_SYMBOLS:
                raise ValueError('The confirmed selection order changed')
            run_large_models(mode, symbols)
            return
        specs = large_specs(CONFIRMED_SYMBOLS)
        self.assertEqual(specs, large_specs(CONFIRMED_SYMBOLS))
        small = model_specs()
        for code, metadata in specs.items():
            original = small[MODEL_PREFIX + code[len(LARGE_PREFIX):]]
            expected = dict(original, neuralNetworkCode=code, hiddenSize=metadata['hiddenSize'])
            self.assertEqual(metadata, expected)
            count = parameter_count(metadata)
            self.assertLess(abs(count - TARGET_PARAMETERS), 5100)
            self.assertLessEqual(abs(count - TARGET_PARAMETERS), abs(parameter_count(metadata, metadata['hiddenSize'] + 1) - TARGET_PARAMETERS))
            self.assertLessEqual(abs(count - TARGET_PARAMETERS), abs(parameter_count(metadata, metadata['hiddenSize'] - 1) - TARGET_PARAMETERS))
