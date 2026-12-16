"""Explicit reversible model-token switch; never starts Live or sends orders.

ATM_PAPER_LARGE_SWITCH=check|apply|restore|verify, ATM_PAPER_LAUNCH=<latest>.
Only apply/restore write, and only the fifty existing PAPER_A*.cac files.
"""
import json
import os
import time
import unittest
from copy import deepcopy

from paper_models import (ROOT, ALLOWED_ACCOUNTS, build_plan, model_specs,
                          _decode_json, _read_bytes, _sha, _migration_context,
                          _live_evidence, _write_existing)


def _metadata(specs):
    """Inspect mapped safetensors metadata, never deserialize model tensors."""
    from safetensors import safe_open
    from common.neural_networks.model_store import inferenceModelPath
    result = {}
    for code, expected in specs.items():
        path = inferenceModelPath(ROOT, code)
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(ROOT.resolve()) or not resolved.is_file():
            raise ValueError('Model path is outside the repository')
        for component in (path, *path.parents):
            if component == ROOT.parent:
                break
            if component.is_symlink() or (hasattr(component, 'is_junction') and component.is_junction()):
                raise ValueError('Linked model files are not permitted')
        before = path.stat()
        with safe_open(str(path), framework='pt', device='cpu') as model:
            stored = model.metadata()
            if not isinstance(stored, dict) or set(stored) != {'metadata'}:
                raise ValueError('Expected one model metadata entry: ' + code)
            if json.loads(stored['metadata']) != expected or not list(model.keys()):
                raise ValueError('Model metadata differs from its exact fixture specification: ' + code)
        after = path.stat()
        identity = lambda value: (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)
        if identity(before) != identity(after):
            raise RuntimeError('Model changed while inspecting metadata: ' + code)
        result[code] = identity(after)
    return result


def _state(symbols):
    from common.market_analysis.configuration import decodeConfiguration
    from common.program_config import normalizeProgramConfig
    from paper_accounts import preflight_accounts
    from paper_large_models import large_code
    plan = build_plan(symbols, allocation='cpu5_gpu45')
    directory = ROOT / 'sys/data/live/core/tm/cac'
    if {p.name for p in directory.glob('PAPER_*.cac')} != {i['configurationCode'] + '.cac' for i in plan}:
        raise ValueError('Exactly PAPER_A01 through PAPER_A50 are required')
    raw, variants = {}, set()
    for item in plan:
        name = item['configurationCode']
        original = _read_bytes(directory / (name + '.cac'), 131072)
        actual = decodeConfiguration(_decode_json(original), allowExecutionMode=True)
        small = dict(item['configuration'], nnaExecutionMode='DEDICATED')
        large = deepcopy(small)
        interval = item['nna']['intervalID']
        if interval is None:
            large['combined']['NNA_0']['nnCode'] = large_code(item['nna']['code'])
        else:
            large[interval]['NNA_0_NeuralNetworkCode'] = large_code(item['nna']['code'])
        matches = [kind for kind, expected in (('small', small), ('large', large)) if actual == expected]
        if len(matches) != 1:
            raise ValueError('Configuration differs from confirmed DEDICATED CPU5/CUDA45 plan: ' + name)
        variants.add(matches[0])
        raw[name] = original
    if len(variants) != 1:
        raise ValueError('Partial small/large configuration sets are refused')
    paths = ('sys/data/live/core/tm/cal.json', 'sys/configs/live/core/dmConfig_cSymbols.config',
             'sys/configs/common/system.config', 'sys/configs/live/core/system.config')
    guard = {p: _read_bytes(ROOT / p) for p in paths}
    cal = _decode_json(guard[paths[0]])
    expected = {i['analysisCode']: {'currencySymbol': i['symbol'],
                'currencyAnalysisConfigurationCode': i['configurationCode']} for i in plan}
    if {k: v for k, v in cal.items() if k.startswith('PAPER_')} != expected:
        raise ValueError('Stored paper analysis identities changed')
    flags = _decode_json(guard[paths[1]])
    for field in ('collectingStream', 'collectingHistorical'):
        if (any(not isinstance(v, dict) or type(v.get(field, False)) is not bool for v in flags.values())
                or {s for s, v in flags.items() if v.get(field, False)} != set(symbols)):
            raise ValueError('Confirmed collection selection changed')
    shared, role = (_decode_json(guard[p]) for p in paths[2:])
    normalized = normalizeProgramConfig({**shared, **role, 'IPC': shared['IPC']},
                                        'live-core', shared['IPC']['authKey'])
    if role.get('nAnalyzers') != 10 or normalized['nAnalyzers'] != 10 or normalized['nnaBatchMode'] != 'IMMEDIATE':
        raise ValueError('Existing ten-Analyzer IMMEDIATE policy is required')
    accounts = preflight_accounts(ROOT, symbols)
    if {a['id'] for a in accounts['accounts']} != ALLOWED_ACCOUNTS or len(accounts['accounts']) != 3:
        raise ValueError('Exactly the three stored virtual paper accounts are required')
    return {'plan': plan, 'raw': raw, 'variant': next(iter(variants)), 'guard': guard, 'accounts': accounts}


def _changes(state, target):
    from paper_large_models import large_code
    from common.market_analysis.configuration import decodeConfiguration
    result = []
    for item in state['plan']:
        small = item['nna']['code']
        codes = {'small': small, 'large': large_code(small)}
        name = item['configurationCode']
        original = state['raw'][name]
        old, new = (json.dumps(codes[v]).encode('ascii') for v in (state['variant'], target))
        if original.count(old) != 1:
            raise ValueError('Expected exactly one plain model-name token: ' + name)
        updated = original.replace(old, new, 1)
        if state['variant'] != target:
            # Reversibility proves that every other existing byte is preserved.
            if updated.count(new) != 1 or updated.replace(new, old, 1) != original:
                raise ValueError('Model token replacement is not reversible')
            decoded = decodeConfiguration(_decode_json(updated), allowExecutionMode=True)
            restored = decodeConfiguration(_decode_json(updated.replace(new, old, 1)), allowExecutionMode=True)
            if restored != decodeConfiguration(_decode_json(original), allowExecutionMode=True) or decoded.get('nnaExecutionMode') != 'DEDICATED':
                raise ValueError('Model switch changed configuration semantics')
            result.append((name, original, updated))
    return result


def run_large_switch(emit, mode, number):
    if mode not in ('check', 'apply', 'restore', 'verify'):
        raise ValueError('Unknown large-model switch operation')
    from paper_large_models import large_specs
    symbols, launch, directory = _migration_context(number)
    selection = _read_bytes(directory / 'selection.jsonl')
    launch_bytes = _read_bytes(directory / f'launch_{number:02d}.json', 65536)
    state = _state(symbols)
    target = 'small' if mode == 'restore' else 'large'
    changes = _changes(state, target)
    # check deliberately permits models not yet prepared.
    specs = large_specs(symbols) if (target == 'large' and mode != 'check') or state['variant'] == 'large' else model_specs()
    models = _metadata(specs)
    evidence = _live_evidence(launch, directory, number)
    emit('paper_large_switch_preflight', mode=mode, launch=number, current=state['variant'], target=target,
         configurations=50, cpu=5, cuda=45, executionMode='DEDICATED', batchMode='IMMEDIATE',
         accounts=sorted(ALLOWED_ACCOUNTS), modelMetadataChecked=len(models), live=evidence,
         changes=[{'configuration': n, 'beforeSha256': _sha(a), 'afterSha256': _sha(b)} for n, a, b in changes])
    if mode == 'verify' and state['variant'] != 'large':
        raise RuntimeError('All fifty configurations must reference the large models')
    if mode in ('check', 'verify'):
        emit('paper_large_switch_verified' if mode == 'verify' else 'paper_large_switch_checked', writes=0,
             current=state['variant'], changes=len(changes))
        return
    # Both endpoints must be available before a reversible offline switch.
    specs = {**model_specs(), **large_specs(symbols)}
    models = _metadata(specs)
    from multiprocessing.shared_memory import SharedMemory
    try:
        singleton = SharedMemory(name='ATMTHETA_live-core', create=True, size=4096)
    except FileExistsError:
        raise RuntimeError('Live Core still owns its singleton; no CAC was changed') from None
    written = []
    def context_unchanged():
        latest_symbols, latest_launch, _ = _migration_context(number)
        if (latest_symbols != symbols or latest_launch != launch or
                _read_bytes(directory / 'selection.jsonl') != selection or
                _read_bytes(directory / f'launch_{number:02d}.json', 65536) != launch_bytes):
            raise RuntimeError('Paper launch or selection changed during switch')
    try:
        evidence = _live_evidence(launch, directory, number)
        if not evidence['stopped'] or not evidence['processTreeEvidencePresent']:
            raise RuntimeError('All recorded Live processes and listener must stop before switching')
        context_unchanged()
        if _state(symbols) != state or _metadata(specs) != models:
            raise RuntimeError('Paper state or model metadata changed during preflight')
        for name, original, updated in changes:
            path = ROOT / 'sys/data/live/core/tm/cac' / (name + '.cac')
            if _read_bytes(path, 131072) != original:
                raise RuntimeError('CAC changed during switch: ' + name)
            written.append((name, original, updated))
            _write_existing(path, updated)
        after = _state(symbols)
        context_unchanged()
        expected_raw = dict(state['raw'])
        expected_raw.update({n: b for n, _, b in changes})
        if (after['variant'] != target or after['raw'] != expected_raw or after['guard'] != state['guard']
                or after['accounts'] != state['accounts'] or _metadata(specs) != models):
            raise RuntimeError('Post-switch verification failed')
        emit('paper_large_switch_applied', target=target, changedFiles=len(changes), singletonHeld=True,
             onlyModelTokensChanged=True)
    except BaseException:
        failures = []
        for name, original, _ in reversed(written):
            try:
                path = ROOT / 'sys/data/live/core/tm/cac' / (name + '.cac')
                _write_existing(path, original)
                if _read_bytes(path, 131072) != original:
                    failures.append(name)
            except BaseException:
                failures.append(name)
        emit('paper_large_switch_rollback', attemptedFiles=len(written), restored=not failures,
             failedConfigurations=failures)
        if failures:
            raise RuntimeError('CAC rollback failed: ' + ', '.join(failures)) from None
        raise
    finally:
        singleton.close()
        singleton.unlink()


class PaperLargeSwitchTests(unittest.TestCase):
    def test_explicit_large_switch(self):
        mode = os.environ.get('ATM_PAPER_LARGE_SWITCH')
        if not mode:
            self.skipTest('ATM_PAPER_LARGE_SWITCH required')
        def emit(event, **values):
            print(json.dumps({'event': event, 'observerEpochSeconds': time.time(), **values},
                             allow_nan=False, separators=(',', ':')), flush=True)
        run_large_switch(emit, mode, int(os.environ['ATM_PAPER_LAUNCH']))
