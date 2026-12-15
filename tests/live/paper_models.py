"""Reusable, explicit paper-test model/configuration setup; no orders or cleanup.

The deterministic weights are fixtures, never trained trading signals. Files are
published through the standard model store without replacing existing models.
Only the opt-in paper runner calls these helpers.
"""
import hashlib
import json
import math
import random
import time
import unittest
from copy import deepcopy
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SEED = 20261215
MODEL_PREFIX = 'ATM_PAPER_FIXTURE_'
ALLOWED_ACCOUNTS = {'ATM_PAPER_01', 'ATM_PAPER_02', 'ATM_PAPER_03'}
GENERAL_POOL = ('SMA', 'EMA', 'WMA', 'BOL', 'DMIxADX', 'MFI', 'PSAR', 'VOL', 'NES', 'WOI', 'MST')
RAW_INPUTS = [{'source': 'raw', 'target': 'kline', 'field': field, 'normalization': normalization}
              for field, normalization in (('OPENPRICE', 'zscore'), ('HIGHPRICE', 'zscore'),
                                            ('LOWPRICE', 'zscore'), ('CLOSEPRICE', 'zscore'),
                                            ('VOLBASE', 'maxabs'), ('VOLQUOTE', 'maxabs'))]


def _symbols(symbols):
    from live.core.cli.launch import identifier
    symbols = list(symbols)
    if len(symbols) != 50 or len(set(symbols)) != 50:
        raise ValueError('Paper analysis requires exactly 50 distinct confirmed symbols')
    for symbol in symbols:
        identifier(symbol)
        identifier('PAPER_' + symbol)
    return symbols


def model_specs():
    """Twelve small, shared models covering type, scope and explicit device."""
    result = {}
    for scope in ('interval', 'combined'):
        for network in ('MLP', 'CNN', 'RNN'):
            for device in ('cpu', 'cuda'):
                code = MODEL_PREFIX + network + '_' + scope.upper() + '_' + device.upper()
                inputs = deepcopy(RAW_INPUTS)
                if scope == 'combined':
                    inputs.extend([{'source': 'aggregated', 'target': 'kline', 'field': 'CLOSEPRICE',
                                    'intervalID': 1, 'normalization': 'zscore'},
                                   {'source': 'analysis', 'target': 'MMACD', 'field': 'MSDELTA_ABSMAREL',
                                    'intervalID': 0, 'normalization': 'maxabs'}])
                metadata = {'formatVersion': 2, 'neuralNetworkCode': code,
                            'neuralNetworkType': network, 'analysisScope': scope,
                            'nKlines': 8, 'hiddenSize': 32, 'device': device, 'inputs': inputs,
                            'testOnly': True, 'trained': False, 'fixtureSeed': SEED}
                if scope == 'combined':
                    metadata['minInterval'] = 0
                result[code] = metadata
    return result


def _defaults():
    from common.market_analysis import analyzers
    from live.core.cli.launch import MASTERS
    result = {'NI_MinCompleteAnalysis': 1, 'NI_NAnalysisToDisplay': 32}
    for master in MASTERS:
        result[master + '_Master'] = False
        descriptor = analyzers.ANALYSES.get(master)
        if descriptor is not None:
            result.update(descriptor['FN_PG_AUTOTRADE_GDAC']())
    return result


def _activate(settings, master, rng):
    settings[master + '_Master'] = True
    if master == 'MMACD':
        settings.update(MMACD_SignalNSamples = 4, MMACD_MA0_LineActive = True,
                        MMACD_MA0_NSamples = 4, MMACD_MA1_LineActive = True,
                        MMACD_MA1_NSamples = 8)
    else:
        settings[master + '_0_LineActive'] = True
        key = master + '_0_NSamples'
        if key in settings:
            settings[key] = rng.choice((4, 8, 12))
        if master == 'SWING':
            settings['SWING_0_SwingRange'] = rng.choice((0.001, 0.0025, 0.005))


def build_plan(symbols):
    """Return exact seeded per-symbol settings; never touches live state."""
    from common.market_analysis import analyzers
    from live.core.cli.launch import validateConfiguration
    symbols = _symbols(symbols)
    rng = random.Random(SEED)
    assignments = [(scope, ('MLP', 'CNN', 'RNN')[index % 3],
                    ('cpu', 'cuda')[(index // 3) % 2])
                   for scope in ('interval', 'combined') for index in range(25)]
    rng.shuffle(assignments)
    defaults, result = _defaults(), []
    for index, (symbol, (scope, network, device)) in enumerate(zip(symbols, assignments), 1):
        configuration = {0: deepcopy(defaults), 1: deepcopy(defaults)}
        general = []
        for master, interval in [('MMACD', 0), ('SWING', 0)] + [
                (master, 1 if offset == 0 else rng.choice((0, 1, 2)))
                for offset, master in enumerate(rng.sample(GENERAL_POOL, 8))]:
            settings = configuration.setdefault(interval, deepcopy(defaults))
            _activate(settings, master, rng)
            general.append({'analysisType': master, 'intervalID': interval,
                            'analysisCode': 'MMACD' if master == 'MMACD' else master + '_0'})
        code = MODEL_PREFIX + network + '_' + scope.upper() + '_' + device.upper()
        interval = rng.choice(sorted(configuration)) if scope == 'interval' else None
        if interval is None:
            configuration['combined'] = {'NNA_0': {'analysisType': 'NNA', 'nnCode': code,
                                                   'alpha': 0.5, 'beta': 2}}
        else:
            configuration[interval].update(NNA_Master = True, NNA_0_LineActive = True,
                                           NNA_0_NeuralNetworkCode = code,
                                           NNA_0_Alpha = 0.5, NNA_0_Beta = 2)
        configuration = validateConfiguration(configuration)
        generalCount = nnaCount = 0
        for key, settings in configuration.items():
            if type(key) is not int:
                continue
            parameters, invalid = analyzers.constructCurrencyAnalysisParamsFromCurrencyAnalysisConfiguration(settings)
            if invalid:
                raise ValueError('Paper configuration contains invalid lines')
            generalCount += sum(not name.startswith('NNA_') for name in parameters)
            nnaCount += sum(name.startswith('NNA_') for name in parameters)
        nnaCount += len(configuration.get('combined', {}))
        if (generalCount, nnaCount) != (10, 1):
            raise ValueError('Paper configuration must contain exactly ten indicators and one NNA')
        digest = hashlib.sha256(json.dumps(configuration, sort_keys = False,
                                           separators = (',', ':')).encode()).hexdigest()
        result.append({'symbol': symbol, 'analysisCode': 'PAPER_' + symbol,
                       'configurationCode': 'PAPER_A' + str(index).zfill(2),
                       'configuration': configuration, 'configurationDigest': digest,
                       'general': general, 'nna': {'code': code, 'scope': scope,
                                                 'intervalID': interval, 'type': network, 'device': device}})
    return result


def _guard(client, symbols):
    status = client.call('getPaperTestStatus', symbols = list(symbols))
    if not isinstance(status, dict) or status.get('result') is not True:
        raise RuntimeError('Paper-only live diagnostic refused the operation')
    accounts = status.get('accounts')
    if isinstance(accounts, dict):
        if accounts.get('result') is False:
            raise RuntimeError('Paper account identity validation failed')
        accounts = accounts.get('items', accounts.get('accounts'))
    if not isinstance(accounts, list):
        raise RuntimeError('Paper diagnostic did not provide account identities')
    for account in accounts:
        if (account.get('id') not in ALLOWED_ACCOUNTS or account.get('virtual') is not True
                or account.get('virtualServerConfirmed') is not True):
            raise RuntimeError('Only confirmed virtual paper accounts may coexist with fixture analyses')
    for item in status.get('analysis', []):
        if any(account not in ALLOWED_ACCOUNTS for account in item.get('appliedAccounts', [])):
            raise RuntimeError('An analysis is attached to an account outside the paper test')
    return status


def _fixture(metadata):
    import torch
    from common.neural_networks.inference import createModel
    # Model construction uses CPU RNG; preserve the caller's RNG state.
    with torch.random.fork_rng(devices = []):
        model = createModel(metadata)
    with torch.no_grad():
        for index, parameter in enumerate(model.parameters(), 1):
            values = torch.arange(parameter.numel(), dtype = torch.float32).reshape(parameter.shape)
            parameter.copy_(torch.sin(values + index) * 0.05)
    return model


def _model_preflight():
    import torch
    from common.neural_networks.model_store import inferenceModelPath, loadInferenceData
    if not torch.cuda.is_available():
        raise RuntimeError('The confirmed mixed CPU/GPU test requires available CUDA; no CPU fallback is permitted')
    prepared = []
    for code, metadata in model_specs().items():
        path = inferenceModelPath(ROOT, code)
        model, stored = _fixture(metadata), loadInferenceData(ROOT, code)
        if stored is not None:
            if any(stored.get(key) != value for key, value in metadata.items()):
                raise FileExistsError('Existing model metadata differs from the paper fixture: ' + code)
            if any(not torch.equal(value, stored['stateDict'][key]) for key, value in model.state_dict().items()):
                raise FileExistsError('Existing model weights differ from the paper fixture: ' + code)
        prepared.append((code, metadata, model, stored, path))
    return prepared


def _prepare_models(client, emit, symbols):
    from common.neural_networks.model_store import saveInferenceModel
    from common.neural_networks.model_registry import getInferenceModel
    _guard(client, symbols)
    prepared = _model_preflight()
    for code, metadata, model, stored, path in prepared:
        _guard(client, symbols)
        created = stored is None
        if created:
            stored = saveInferenceModel(ROOT, code, metadata, model, overwrite = False)
        inference = getInferenceModel(ROOT, code, stored)
        emit('paper_model', code = code, created = created, revision = stored['revision'],
             bytes = path.stat().st_size, device = inference.getDevice(),
             type = metadata['neuralNetworkType'], scope = metadata['analysisScope'],
             nKlines = 8, hiddenSize = 32, trained = False)
    return {'models': len(prepared)}


def _configure(client, emit, plan, limit):
    from common.market_analysis.configuration import decodeConfiguration
    symbols = [item['symbol'] for item in plan]
    status = _guard(client, symbols)
    existing = {item['code']: item for item in status.get('analysis', [])}
    configurationCodes = {item['code'] if isinstance(item, dict) else item
                          for item in status.get('analysisConfigurations', [])}
    # Check every collision and all models before the first live mutation.
    for code, metadata, model, stored, path in _model_preflight():
        if stored is None:
            raise RuntimeError('Prepare every fixture model before analysis configuration: ' + code)
    for item in plan:
        name = item['configurationCode']
        path = ROOT / 'sys/data/live/core/tm/cac' / (name + '.cac')
        if path.exists():
            stored = decodeConfiguration(json.loads(path.read_text(encoding = 'utf-8')))
            if stored != item['configuration']:
                raise FileExistsError('Existing paper analysis configuration differs: ' + name)
        elif name in configurationCodes:
            raise RuntimeError('Registered analysis configuration has no verifiable saved file: ' + name)
        analysis = existing.get(item['analysisCode'])
        if analysis is not None and (analysis.get('symbol') != item['symbol']
                                     or analysis.get('configurationCode') != name):
            raise FileExistsError('Existing analysis identity differs: ' + item['analysisCode'])
    for item in plan[:limit]:
        _guard(client, symbols)
        name = item['configurationCode']
        if name not in configurationCodes:
            response = client.call('addCurrencyAnalysisConfiguration',
                                   currencyAnalysisConfigurationCode = name,
                                   currencyAnalysisConfiguration = item['configuration'])
            if not isinstance(response, dict) or response.get('result') is not True:
                raise RuntimeError('Live analysis configuration creation failed: ' + name)
        if item['analysisCode'] not in existing:
            response = client.call('addCurrencyAnalysis', currencySymbol = item['symbol'],
                                   currencyAnalysisCode = item['analysisCode'],
                                   currencyAnalysisConfigurationCode = name)
            if not isinstance(response, dict) or response.get('result') is not True:
                raise RuntimeError('Live paper analysis creation failed: ' + item['analysisCode'])
        emit('paper_analysis_configured', **{key: value for key, value in item.items() if key != 'configuration'},
             intervalIDs = sorted(key for key in item['configuration'] if type(key) is int))
    selected = plan[:limit]
    return {'analyses': len(selected),
            'intervalNNA': sum(item['nna']['scope'] == 'interval' for item in selected),
            'combinedNNA': sum(item['nna']['scope'] == 'combined' for item in selected),
            'generalIndicators': 10 * len(selected)}


def _status(client, emit, plan):
    status = _guard(client, [item['symbol'] for item in plan])
    expected = {item['analysisCode']: item for item in plan}
    items = status.get('analysis', [])
    ready = 0
    for item in items:
        specification = expected.get(item.get('code'))
        if specification is None:
            continue
        timestamp = item.get('latestOutputTimestamp')
        age = time.time() - timestamp if isinstance(timestamp, (int, float)) and math.isfinite(timestamp) else None
        complete = (item.get('status') == 'ANALYZING' and item.get('nnaReady') is True
                    and len(item.get('nna', [])) == 1 and item.get('generalIndicatorCount') == 10
                    and item.get('generalIndicatorsReady') == 10 and age is not None and 0 <= age <= 180
                    and item.get('configurationCode') == specification['configurationCode'])
        ready += int(complete)
        emit('paper_analysis_status', **item, ready = complete, outputAgeSeconds = age)
    result = {'expected': 50, 'found': sum(item.get('code') in expected for item in items), 'ready': ready,
              'limitation': 'ANALYZING alone does not prove readiness. General indicators count finite fields; '
                            'SWING can require a market reversal. Combined NNA requires eight 3m closes '
                            'and eight finite 1m MMACD values. Fixture outputs are untrained.'}
    emit('paper_analysis_summary', **result)
    return result


def run_models(client, emit, symbols, mode, limit = None):
    """Execute one explicitly selected phase; never starts accounts or trades."""
    plan = build_plan(symbols)
    if limit is not None and (type(limit) is not int or not 1 <= limit <= 50):
        raise ValueError('Paper analysis creation limit must be an integer in 1..50')
    if mode in ('model_prepare', 'models'):
        return _prepare_models(client, emit, [item['symbol'] for item in plan])
    if mode in ('analysis_configure', 'analyses', 'config'):
        return _configure(client, emit, plan, 1 if limit is None else limit)
    if mode in ('analysis_status', 'status'):
        return _status(client, emit, plan)
    raise ValueError('Unknown paper model phase: ' + str(mode))


class PaperModelPlanTests(unittest.TestCase):
    """Offline validation only: no files, accounts, IPC or collector operations."""

    def test_all_fifty_plans_have_exact_counts_and_repeatable_assignments(self):
        symbols = ['PAPERTEST' + str(index).zfill(2) + 'USDT' for index in range(50)]
        plan = build_plan(symbols)
        self.assertEqual(plan, build_plan(symbols))
        self.assertEqual(len({item['configurationCode'] for item in plan}), 50)
        self.assertEqual({item['nna']['code'] for item in plan}, set(model_specs()))
        self.assertEqual(sum(item['nna']['scope'] == 'combined' for item in plan), 25)
        self.assertEqual(sum(item['nna']['scope'] == 'interval' for item in plan), 25)
        self.assertEqual(sum(item['nna']['device'] == 'cuda' for item in plan), 24)
        for item in plan:
            with self.subTest(symbol = item['symbol']):
                self.assertEqual(len(item['general']), 10)
                self.assertIn({'analysisType': 'MMACD', 'intervalID': 0, 'analysisCode': 'MMACD'}, item['general'])
                self.assertIn({'analysisType': 'SWING', 'intervalID': 0, 'analysisCode': 'SWING_0'}, item['general'])
                self.assertIn(0, item['configuration'])
                self.assertIn(1, item['configuration'])
                self.assertGreaterEqual(len([key for key in item['configuration'] if type(key) is int]), 2)
        for bad in (symbols[:49], symbols + ['EXTRAUSDT'], symbols[:49] + [symbols[0]]):
            with self.assertRaises(ValueError):
                build_plan(bad)

    def test_fixture_metadata_tensor_roundtrip_and_cpu_inference(self):
        import torch
        from safetensors.torch import load, save
        from common.neural_networks.inference import _validateMetadata, createInferenceModel
        for code, metadata in model_specs().items():
            with self.subTest(code = code):
                _validateMetadata(metadata)
                first, second = _fixture(metadata), _fixture(metadata)
                state = first.state_dict()
                self.assertTrue(all(torch.equal(value, second.state_dict()[key]) for key, value in state.items()))
                encoded = save(state, metadata = {'metadata': json.dumps(metadata, sort_keys = True)})
                restored = load(encoded)
                self.assertTrue(all(torch.equal(value, restored[key]) for key, value in state.items()))
                # This offline check validates architecture/weights on CPU.
                # Explicit CUDA placement is checked only by live model_prepare.
                model = createInferenceModel(dict(metadata, stateDict = restored), device = 'cpu')
                output = model.forward(torch.zeros(8, len(metadata['inputs'])))
                self.assertEqual(tuple(output.shape), (1,))
                self.assertTrue(torch.isfinite(output).all().item())
                self.assertTrue(metadata['testOnly'])
                self.assertFalse(metadata['trained'])
