"""Reusable, explicit paper-test model/configuration setup; no orders or cleanup.

The deterministic weights are fixtures, never trained trading signals. Files are
published through the standard model store without replacing existing models.
Only the opt-in paper runner calls these helpers.

Device migration through tests/run_tests.py paper_models is explicitly opt-in:
ATM_PAPER_DEVICE_MODE=plan|check|apply|verify, ATM_PAPER_DEVICE_LAUNCH=<latest>,
ATM_PAPER_DEVICE_TARGET=cpu5_gpu45 (default) or original. Apply requires stopped
Live processes and holds Live MAIN's singleton throughout verification/writes.

Execution migration uses the same runner and stopped-target guards:
ATM_PAPER_EXECUTION_MODE=plan|check|apply|verify,
ATM_PAPER_EXECUTION_LAUNCH=<latest>. Only the fifty existing PAPER_A*.cac files
can gain nnaExecutionMode=DEDICATED; CPU5/CUDA45 and all other values stay intact.
"""
import hashlib
import json
import math
import os
import random
import time
import unittest
from copy import deepcopy
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SEED = 20261215
MODEL_PREFIX = 'ATM_PAPER_FIXTURE_'
ALLOWED_ACCOUNTS = {'ATM_PAPER_01', 'ATM_PAPER_02', 'ATM_PAPER_03'}
CPU_SYMBOLS = frozenset(('BTCUSDT', 'LTCUSDT', 'ETCUSDT', 'DASHUSDT', 'RLCUSDT'))
CONFIRMED_SYMBOLS = ('BTCUSDT', 'ETHUSDT', 'BCHUSDT', 'XRPUSDT', 'LTCUSDT', 'TRXUSDT', 'ETCUSDT',
                     'LINKUSDT', 'XLMUSDT', 'ADAUSDT', 'XMRUSDT', 'DASHUSDT', 'ZECUSDT', 'XTZUSDT',
                     'ATOMUSDT', 'BNBUSDT', 'ONTUSDT', 'IOTAUSDT', 'BATUSDT', 'VETUSDT', 'NEOUSDT',
                     'QTUMUSDT', 'IOSTUSDT', 'THETAUSDT', 'ALGOUSDT', 'ZILUSDT', 'KNCUSDT', 'ZRXUSDT',
                     'COMPUSDT', 'DOGEUSDT', 'KAVAUSDT', 'BANDUSDT', 'RLCUSDT', 'SNXUSDT', 'DOTUSDT',
                     'YFIUSDT', 'CRVUSDT', 'TRBUSDT', 'SUSHIUSDT', 'RUNEUSDT', 'EGLDUSDT', 'SOLUSDT',
                     'UNIUSDT', 'AVAXUSDT', 'ENJUSDT', 'KSMUSDT', 'NEARUSDT', 'FILUSDT', 'AAVEUSDT', 'RSRUSDT')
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


def build_plan(symbols, allocation = 'cpu5_gpu45'):
    """Return exact seeded per-symbol settings; never touches live state."""
    from common.market_analysis import analyzers
    from live.core.cli.launch import validateConfiguration
    symbols = _symbols(symbols)
    if allocation not in ('original', 'cpu5_gpu45'):
        raise ValueError('Unknown paper inference device allocation')
    if allocation == 'cpu5_gpu45' and not CPU_SYMBOLS.issubset(symbols):
        raise ValueError('The five confirmed CPU symbols are required for the 5/45 allocation')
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
        # Consume exactly the original random sequence before changing devices.
        if allocation == 'cpu5_gpu45':
            device = 'cpu' if symbol in CPU_SYMBOLS else 'cuda'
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


def _model_preflight(require_cuda = True, exact = False):
    import torch
    from common.neural_networks.model_store import inferenceModelPath, loadInferenceData
    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError('The confirmed mixed CPU/GPU test requires available CUDA; no CPU fallback is permitted')
    prepared = []
    for code, metadata in model_specs().items():
        path = inferenceModelPath(ROOT, code)
        model, stored = _fixture(metadata), loadInferenceData(ROOT, code)
        if stored is not None:
            actualMetadata = {key: value for key, value in stored.items() if key not in ('stateDict', 'revision')}
            if ((exact and actualMetadata != metadata) or
                    any(stored.get(key) != value for key, value in metadata.items())):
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
            stored = decodeConfiguration(json.loads(path.read_text(encoding = 'utf-8')), allowExecutionMode = True)
            if {key: value for key, value in stored.items() if key != 'nnaExecutionMode'} != item['configuration']:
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


def _read_bytes(path, maximum = 4 * 1024 * 1024):
    path = Path(path)
    resolved = path.resolve(strict = True)
    if not resolved.is_relative_to(ROOT.resolve()) or not resolved.is_file():
        raise ValueError('Paper migration input is outside the repository')
    for component in (path, *path.parents):
        if component == ROOT.parent:
            break
        if component.is_symlink() or (hasattr(component, 'is_junction') and component.is_junction()):
            raise ValueError('Linked paper migration inputs are not permitted')
    if resolved.stat().st_size > maximum:
        raise ValueError('Paper migration input exceeds its read bound')
    with resolved.open('rb') as stream:
        data = stream.read(maximum + 1)
    if len(data) > maximum:
        raise ValueError('Paper migration input exceeds its read bound')
    return data


def _decode_json(data):
    def pairs(values):
        result = {}
        for key, value in values:
            if key in result:
                raise ValueError('Duplicate paper migration JSON field')
            result[key] = value
        return result
    return json.loads(data.decode('utf-8-sig'), object_pairs_hook = pairs)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _manifest():
    """Hash other settings/state too, without printing their contents."""
    result, total = {}, 0
    for directory in ('sys/configs/common', 'sys/configs/live',
                      'sys/data/live/core/tm', 'sys/data/common/neural-networks'):
        for path in sorted((ROOT / directory).rglob('*')):
            if path.is_symlink() or (hasattr(path, 'is_junction') and path.is_junction()):
                raise ValueError('Linked paper migration state is not permitted')
            if path.is_dir():
                continue
            data = _read_bytes(path, 64 * 1024 * 1024)
            total += len(data)
            if len(result) >= 10000 or total > 256 * 1024 * 1024:
                raise ValueError('Paper migration state manifest exceeds its bound')
            result[path.relative_to(ROOT).as_posix()] = _sha(data)
    return result


def _manifest_digest(manifest):
    return _sha(json.dumps(manifest, sort_keys = True, separators = (',', ':')).encode())


def _migration_context(number):
    from test_live_paper import selection, LOG_DIR
    if type(number) is not int or not 1 <= number <= 999:
        raise ValueError('An explicit paper launch number in 1..999 is required')
    launches = [int(path.stem.removeprefix('launch_')) for path in LOG_DIR.glob('launch_*.json')
                if path.stem.removeprefix('launch_').isdigit()]
    if not launches or number != max(launches):
        raise ValueError('Paper device migration requires the latest recorded launch')
    symbols = selection()
    if tuple(symbols) != CONFIRMED_SYMBOLS:
        raise ValueError('The confirmed paper symbol order has changed')
    launch = _decode_json(_read_bytes(LOG_DIR / f'launch_{number:02d}.json', 65536))
    if (type(launch.get('main')) is not int or launch['main'] <= 0 or
            type(launch.get('created')) not in (int, float) or not math.isfinite(launch['created'])
            or launch['created'] <= 0 or launch.get('selection_count') != 50):
        raise ValueError('Paper device migration launch identity is invalid')
    return symbols, launch, LOG_DIR


def _migration_state(symbols):
    """Accept only one complete known allocation, never a partially edited one."""
    import torch
    from common.market_analysis.configuration import decodeConfiguration
    originals = build_plan(symbols, allocation = 'original')
    targets = build_plan(symbols, allocation = 'cpu5_gpu45')
    original_cpu = {item['symbol'] for item in originals if item['nna']['device'] == 'cpu'}
    if len(original_cpu) != 26 or not CPU_SYMBOLS.issubset(original_cpu):
        raise ValueError('A retained CPU symbol was not originally CPU')
    directory = ROOT / 'sys/data/live/core/tm/cac'
    expected_names = {item['configurationCode'] + '.cac' for item in originals}
    actual_names = {path.name for path in directory.glob('PAPER_*.cac')}
    if actual_names != expected_names:
        raise ValueError('Exactly the fifty named paper analysis configurations are required')
    models = _model_preflight(require_cuda = False, exact = True)
    expected_models = {code + '.safetensors' for code, *_ in models}
    actual_models = {path.name for path in (ROOT / 'sys/data/common/neural-networks').glob('*.safetensors')}
    if actual_models != expected_models or any(stored is None for _, _, _, stored, _ in models):
        raise ValueError('Exactly the twelve existing fixture models are required')
    states = {code: stored for code, _, _, stored, _ in models}
    for code, _, _, stored, _ in models:
        if code.endswith('_CPU'):
            counterpart = states[code[:-4] + '_CUDA']
            if any(not torch.equal(value, counterpart['stateDict'][key])
                   for key, value in stored['stateDict'].items()):
                raise ValueError('The paired CPU/CUDA fixture weights are different')
    raw, decoded = {}, {}
    for item in originals:
        name = item['configurationCode']
        raw[name] = _read_bytes(directory / (name + '.cac'), 131072)
        decoded[name] = decodeConfiguration(_decode_json(raw[name]), allowExecutionMode = True)
    execution_modes = {name: value.get('nnaExecutionMode', 'LOCAL') for name, value in decoded.items()}
    base = {name: {key: settings for key, settings in value.items() if key != 'nnaExecutionMode'}
            for name, value in decoded.items()}
    matches = [name for name, plan in (('original', originals), ('cpu5_gpu45', targets))
               if all(base[item['configurationCode']] == item['configuration'] for item in plan)]
    if len(matches) != 1:
        raise ValueError('Paper configurations differ from both complete confirmed allocations')
    cal = _decode_json(_read_bytes(ROOT / 'sys/data/live/core/tm/cal.json'))
    expected = {item['analysisCode']: {'currencySymbol': item['symbol'],
                                     'currencyAnalysisConfigurationCode': item['configurationCode']}
                for item in originals}
    if {code: settings for code, settings in cal.items() if code.startswith('PAPER_')} != expected:
        raise ValueError('The stored fifty paper analysis identities or configuration mappings changed')
    flags = _decode_json(_read_bytes(ROOT / 'sys/configs/live/core/dmConfig_cSymbols.config'))
    for field in ('collectingStream', 'collectingHistorical'):
        if (any(not isinstance(value, dict) or type(value.get(field, False)) is not bool for value in flags.values())
                or {symbol for symbol, value in flags.items() if value.get(field, False)} != set(symbols)):
            raise ValueError('The confirmed fifty-symbol collection flags changed')
    return {'allocation': matches[0], 'plans': {'original': originals, 'cpu5_gpu45': targets},
            'raw': raw, 'models': {code: stored['revision'] for code, _, _, stored, _ in models},
            'nonPaperAnalyses': sum(not code.startswith('PAPER_') for code in cal),
            'executionModes': execution_modes}


def _live_evidence(launch, directory, number):
    """Inspect identities and listeners; never contact the core or exchange."""
    import psutil
    from common.program_config import normalizeProgramConfig
    identities = {(launch['main'], launch['created'])}
    tree_evidence = False
    stages = directory / f'db_stages_{number:03d}.jsonl'
    if stages.exists():
        with stages.open('rb') as stream:
            size = stages.stat().st_size
            offset = max(0, size - 4 * 1024 * 1024)
            stream.seek(offset)
            tail = stream.read(size - offset)
            lines = tail.splitlines()[1:] if offset else tail.splitlines()
            for raw in lines:
                try:
                    row = json.loads(raw)
                except (ValueError, UnicodeError):
                    continue
                tree = row.get('process_tree', {})
                if (tree.get('root_pid') == launch['main'] and
                        type(tree.get('root_created_epoch')) in (int, float) and
                        abs(tree['root_created_epoch'] - launch['created']) < 0.1):
                    tree_evidence = True
                    for member in tree.get('members', []):
                        if type(member.get('pid')) is int and type(member.get('created_epoch')) in (int, float):
                            identities.add((member['pid'], member['created_epoch']))
    alive = []
    for pid, created in sorted(identities):
        try:
            process = psutil.Process(pid)
            if process.is_running() and abs(process.create_time() - created) < 0.1:
                alive.append(pid)
        except psutil.NoSuchProcess:
            pass
        except psutil.AccessDenied:
            raise RuntimeError('A recorded Live process exit cannot be verified') from None
    shared = _decode_json(_read_bytes(ROOT / 'sys/configs/common/system.config'))
    port = normalizeProgramConfig(shared, 'live-core', shared['IPC']['authKey'])['IPC']['ports']['live-core']
    listening = any(connection.status == psutil.CONN_LISTEN and connection.laddr
                    and connection.laddr.port == port for connection in psutil.net_connections(kind = 'tcp'))
    return {'recordedProcessIdentities': len(identities), 'runningRecordedPids': alive,
            'processTreeEvidencePresent': tree_evidence,
            'liveCoreListenerPresent': listening, 'stopped': not alive and not listening}


def _write_existing(path, data):
    """Preserve the existing file and encoding; no temporary or backup files."""
    with path.open('r+b') as stream:
        stream.seek(0)
        if stream.write(data) != len(data):
            raise OSError('Paper configuration write was incomplete')
        stream.truncate()
        stream.flush()
        os.fsync(stream.fileno())


def run_device_migration(emit, mode, target, number):
    """Explicit plan/check/apply/verify hook for the existing fifty fixtures."""
    if mode not in ('plan', 'check', 'apply', 'verify') or target not in ('original', 'cpu5_gpu45'):
        raise ValueError('Unknown paper device migration operation or target')
    symbols, launch, directory = _migration_context(number)
    selection_bytes = _read_bytes(directory / 'selection.jsonl')
    launch_bytes = _read_bytes(directory / f'launch_{number:02d}.json', 65536)
    state = _migration_state(symbols)
    current = state['allocation']
    before = {item['configurationCode']: item for item in state['plans'][current]}
    changes = []
    for item in state['plans'][target]:
        name = item['configurationCode']
        old = before[name]['nna']['code']
        new = item['nna']['code']
        if old == new:
            continue
        original = state['raw'][name]
        old_token = json.dumps(old).encode('ascii')
        new_token = json.dumps(new).encode('ascii')
        if original.count(old_token) != 1:
            raise ValueError('Expected exactly one unescaped model-code token in the original configuration')
        updated = original.replace(old_token, new_token, 1)
        from common.market_analysis.configuration import decodeConfiguration
        decoded_updated = decodeConfiguration(_decode_json(updated), allowExecutionMode = True)
        if ({key: value for key, value in decoded_updated.items() if key != 'nnaExecutionMode'} != item['configuration']
                or decoded_updated.get('nnaExecutionMode', 'LOCAL') != state['executionModes'][name]):
            raise ValueError('The byte-preserving model-code replacement changed another configuration value')
        changes.append({'name': name, 'symbol': item['symbol'], 'old': old, 'new': new,
                        'original': original, 'updated': updated})
    if len(changes) != (0 if current == target else 21):
        raise ValueError('Exactly twenty-one device references must change between the confirmed allocations')
    evidence = _live_evidence(launch, directory, number)
    emit('paper_device_before', mode = mode, target = target, allocation = current, launch = number,
         cpuSymbols = sorted(item['symbol'] for item in state['plans'][current] if item['nna']['device'] == 'cpu'),
         models = state['models'], configurations = 50, nonPaperAnalyses = state['nonPaperAnalyses'],
         changes = [{'configuration': item['name'], 'symbol': item['symbol'], 'old': item['old'], 'new': item['new'],
                     'beforeSha256': _sha(item['original']), 'afterSha256': _sha(item['updated'])} for item in changes],
         live = evidence, selectionSha256 = _sha(selection_bytes), launchSha256 = _sha(launch_bytes))
    if mode in ('plan', 'check'):
        emit('paper_device_checked', allocation = current, target = target, changes = len(changes), writes = 0)
        return
    if mode == 'verify':
        if current != target:
            raise RuntimeError('The complete paper configuration is not at the requested allocation')
        emit('paper_device_verified', allocation = current, configurations = 50, models = 12, writes = 0)
        return
    from multiprocessing.shared_memory import SharedMemory
    try:
        singleton = SharedMemory(name = 'ATMTHETA_live-core', create = True, size = 4096)
    except FileExistsError:
        raise RuntimeError('Live Core still owns its singleton; no configuration was changed') from None
    written, manifest = [], None
    try:
        evidence = _live_evidence(launch, directory, number)
        if not evidence['stopped'] or not evidence['processTreeEvidencePresent']:
            raise RuntimeError('All recorded Live processes and its listener must stop before applying')
        latest_symbols, latest_launch, _ = _migration_context(number)
        if (latest_symbols != symbols or latest_launch != launch or
                _read_bytes(directory / 'selection.jsonl') != selection_bytes or
                _read_bytes(directory / f'launch_{number:02d}.json', 65536) != launch_bytes):
            raise RuntimeError('The selected symbols or launch record changed during preflight')
        # Validate again after acquiring the same singleton used by Live MAIN.
        checked = _migration_state(symbols)
        if checked['allocation'] != current or checked['raw'] != state['raw'] or checked['models'] != state['models']:
            raise RuntimeError('Paper configuration or models changed during migration preflight')
        manifest = _manifest()
        expected_manifest = dict(manifest)
        for item in changes:
            relative = 'sys/data/live/core/tm/cac/' + item['name'] + '.cac'
            if manifest.get(relative) != _sha(item['original']):
                raise RuntimeError('A configuration changed before its byte replacement')
            expected_manifest[relative] = _sha(item['updated'])
        for item in changes:
            path = ROOT / 'sys/data/live/core/tm/cac' / (item['name'] + '.cac')
            if _read_bytes(path) != item['original']:
                raise RuntimeError('A configuration changed during migration')
            written.append(item)
            _write_existing(path, item['updated'])
        after = _migration_state(symbols)
        actual_manifest = _manifest()
        final_symbols, final_launch, _ = _migration_context(number)
        if (after['allocation'] != target or after['models'] != state['models'] or actual_manifest != expected_manifest
                or final_symbols != symbols or final_launch != launch
                or _read_bytes(directory / 'selection.jsonl') != selection_bytes
                or _read_bytes(directory / f'launch_{number:02d}.json', 65536) != launch_bytes):
            raise RuntimeError('Post-migration full-state verification failed')
        emit('paper_device_applied', allocation = target, cpu = 5 if target == 'cpu5_gpu45' else 26,
             gpu = 45 if target == 'cpu5_gpu45' else 24, changedFiles = len(changes),
             beforeManifestSha256 = _manifest_digest(manifest), afterManifestSha256 = _manifest_digest(actual_manifest),
             otherFilesUnchanged = True, modelsUnchanged = True, singletonHeld = True)
    except BaseException:
        failures = []
        for item in reversed(written):
            try:
                _write_existing(ROOT / 'sys/data/live/core/tm/cac' / (item['name'] + '.cac'), item['original'])
            except BaseException:
                failures.append(item['name'])
        try:
            restored = not failures and (manifest is None or _manifest() == manifest)
        except BaseException:
            restored = False
        emit('paper_device_rollback', attemptedFiles = len(written), restored = restored, failedConfigurations = failures)
        if not restored:
            raise RuntimeError('Paper device migration rollback could not restore the complete original state') from None
        raise
    finally:
        singleton.close()
        singleton.unlink()


def _execution_state(symbols):
    """Read and validate the known allocation and dedicated inference settings."""
    import torch
    from common.neural_networks.inference_service import InferenceClient, InferenceService
    from common.program_config import normalizeProgramConfig
    state = _migration_state(symbols)
    if state['allocation'] != 'cpu5_gpu45':
        raise ValueError('Execution migration requires the complete confirmed CPU5/CUDA45 allocation')
    modes = set(state['executionModes'].values())
    if len(modes) != 1:
        raise ValueError('Execution migration refuses a partially changed LOCAL/DEDICATED configuration set')
    if not torch.cuda.is_available():
        raise RuntimeError('The confirmed CUDA45 placement requires available CUDA; no device fallback is permitted')
    # This deliberately avoids loadProgramConfig: that startup helper may persist
    # defaults. Preflight must remain read-only and never start an IPC service.
    shared = _decode_json(_read_bytes(ROOT / 'sys/configs/common/system.config'))
    role = _decode_json(_read_bytes(ROOT / 'sys/configs/live/core/system.config'))
    runtime = {**shared, **role, 'IPC': shared['IPC']}
    normalized = normalizeProgramConfig(runtime, 'live-core', shared['IPC']['authKey'])
    if normalized['nAnalyzers'] != 10 or role.get('nAnalyzers') != 10:
        raise ValueError('Execution migration requires exactly the existing ten Analyzers')
    if not all(callable(value) for value in (InferenceService, InferenceClient)):
        raise RuntimeError('The dedicated inference service/client is unavailable')
    state.update(executionMode = next(iter(modes)),
                 dedicatedPreflight = {'nAnalyzers': 10, 'nnaBatchMode': normalized['nnaBatchMode'],
                                       'nnaBatchSettings': normalized['nnaBatchSettings'],
                                       'cudaAvailable': True, 'serviceStarted': False, 'connections': 0})
    return state


def _dedicated_bytes(original):
    """Insert only the execution key, preserving every existing setting byte."""
    import re
    from common.market_analysis.configuration import decodeConfiguration
    from live.core.cli.launch import validateConfiguration
    decoded = decodeConfiguration(_decode_json(original), allowExecutionMode = True)
    current = decoded.get('nnaExecutionMode', 'LOCAL')
    if current == 'DEDICATED':
        return original
    if 'nnaExecutionMode' in decoded:
        pattern = rb'("nnaExecutionMode"[ \t\r\n]*:[ \t\r\n]*)"LOCAL"'
        matches = list(re.finditer(pattern, original))
        if len(matches) != 1:
            raise ValueError('Expected exactly one plain existing LOCAL execution-mode token')
        match = matches[0]
        updated = original[:match.start()] + match.group(1) + b'"DEDICATED"' + original[match.end():]
    else:
        closing = re.search(rb'}[ \t\r\n]*\Z', original)
        if closing is None:
            raise ValueError('Paper analysis configuration has no final object delimiter')
        position = closing.start()
        end_value = len(original[:position].rstrip(b' \t\r\n'))
        whitespace = original[end_value:position]
        if b'\n' in whitespace or b'\r' in whitespace:
            newline = b'\r\n' if b'\r\n' in original else b'\n'
            updated = (original[:end_value] + b',' + whitespace
                       + b'    "nnaExecutionMode": "DEDICATED"' + newline + original[position:])
        else:
            updated = original[:end_value] + b', "nnaExecutionMode": "DEDICATED"' + original[end_value:]
    expected = {**decoded, 'nnaExecutionMode': 'DEDICATED'}
    actual = decodeConfiguration(_decode_json(updated), allowExecutionMode = True)
    if actual != expected or validateConfiguration(actual) != expected:
        raise ValueError('The execution-mode insertion changed another analysis setting')
    return updated


def run_execution_migration(emit, mode, number):
    """Explicit, existing-file-only migration to the shared dedicated service."""
    if mode not in ('plan', 'check', 'apply', 'verify'):
        raise ValueError('Unknown paper execution migration operation')
    symbols, launch, directory = _migration_context(number)
    selection_bytes = _read_bytes(directory / 'selection.jsonl')
    launch_bytes = _read_bytes(directory / f'launch_{number:02d}.json', 65536)
    state = _execution_state(symbols)
    changes = []
    for item in state['plans']['cpu5_gpu45']:
        name = item['configurationCode']
        original = state['raw'][name]
        updated = _dedicated_bytes(original)
        if original != updated:
            changes.append({'name': name, 'symbol': item['symbol'], 'original': original, 'updated': updated})
    if len(changes) != (50 if state['executionMode'] == 'LOCAL' else 0):
        raise ValueError('Execution migration must change all fifty LOCAL configurations or none of fifty DEDICATED configurations')
    evidence = _live_evidence(launch, directory, number)
    emit('paper_execution_before', mode = mode, target = 'DEDICATED', executionMode = state['executionMode'],
         allocation = state['allocation'], cpu = 5, gpu = 45, launch = number, configurations = 50,
         models = state['models'], nonPaperAnalyses = state['nonPaperAnalyses'],
         dedicatedPreflight = state['dedicatedPreflight'], live = evidence,
         selectionSha256 = _sha(selection_bytes), launchSha256 = _sha(launch_bytes),
         changes = [{'configuration': item['name'], 'symbol': item['symbol'],
                     'beforeSha256': _sha(item['original']), 'afterSha256': _sha(item['updated'])} for item in changes])
    if mode in ('plan', 'check'):
        emit('paper_execution_checked', executionMode = state['executionMode'], target = 'DEDICATED',
             changes = len(changes), writes = 0, stopped = evidence['stopped'])
        return
    if mode == 'verify':
        if state['executionMode'] != 'DEDICATED':
            raise RuntimeError('All fifty paper configurations must explicitly use DEDICATED')
        emit('paper_execution_verified', executionMode = 'DEDICATED', allocation = 'cpu5_gpu45',
             cpu = 5, gpu = 45, configurations = 50, models = 12, writes = 0)
        return
    from multiprocessing.shared_memory import SharedMemory
    try:
        singleton = SharedMemory(name = 'ATMTHETA_live-core', create = True, size = 4096)
    except FileExistsError:
        raise RuntimeError('Live Core still owns its singleton; no execution configuration was changed') from None
    written, manifest = [], None
    try:
        evidence = _live_evidence(launch, directory, number)
        if not evidence['stopped'] or not evidence['processTreeEvidencePresent']:
            raise RuntimeError('All recorded Live processes and its listener must stop before execution migration')
        latest_symbols, latest_launch, _ = _migration_context(number)
        if (latest_symbols != symbols or latest_launch != launch
                or _read_bytes(directory / 'selection.jsonl') != selection_bytes
                or _read_bytes(directory / f'launch_{number:02d}.json', 65536) != launch_bytes):
            raise RuntimeError('The selected symbols or launch record changed during execution preflight')
        checked = _execution_state(symbols)
        if (checked['raw'] != state['raw'] or checked['models'] != state['models']
                or checked['dedicatedPreflight'] != state['dedicatedPreflight']):
            raise RuntimeError('Paper configuration, models or inference policy changed during execution preflight')
        manifest = _manifest()
        expected_manifest = dict(manifest)
        for item in changes:
            relative = 'sys/data/live/core/tm/cac/' + item['name'] + '.cac'
            if manifest.get(relative) != _sha(item['original']):
                raise RuntimeError('A configuration changed before execution-mode insertion')
            expected_manifest[relative] = _sha(item['updated'])
        for item in changes:
            path = ROOT / 'sys/data/live/core/tm/cac' / (item['name'] + '.cac')
            if _read_bytes(path) != item['original']:
                raise RuntimeError('A configuration changed during execution migration')
            written.append(item)
            _write_existing(path, item['updated'])
        after = _execution_state(symbols)
        actual_manifest = _manifest()
        final_symbols, final_launch, _ = _migration_context(number)
        if (after['executionMode'] != 'DEDICATED' or after['models'] != state['models']
                or after['dedicatedPreflight'] != state['dedicatedPreflight']
                or actual_manifest != expected_manifest or final_symbols != symbols or final_launch != launch
                or _read_bytes(directory / 'selection.jsonl') != selection_bytes
                or _read_bytes(directory / f'launch_{number:02d}.json', 65536) != launch_bytes):
            raise RuntimeError('Post-execution-migration full-state verification failed')
        emit('paper_execution_applied', executionMode = 'DEDICATED', allocation = 'cpu5_gpu45',
             cpu = 5, gpu = 45, changedFiles = len(changes), onlyExecutionModeChanged = True,
             beforeManifestSha256 = _manifest_digest(manifest), afterManifestSha256 = _manifest_digest(actual_manifest),
             otherFilesUnchanged = True, modelsUnchanged = True, singletonHeld = True)
    except BaseException:
        failures = []
        for item in reversed(written):
            try:
                _write_existing(ROOT / 'sys/data/live/core/tm/cac' / (item['name'] + '.cac'), item['original'])
            except BaseException:
                failures.append(item['name'])
        try:
            restored = not failures and (manifest is None or _manifest() == manifest)
        except BaseException:
            restored = False
        emit('paper_execution_rollback', attemptedFiles = len(written), restored = restored, failedConfigurations = failures)
        if not restored:
            raise RuntimeError('Paper execution migration rollback could not restore the complete original state') from None
        raise
    finally:
        singleton.close()
        singleton.unlink()


class PaperModelPlanTests(unittest.TestCase):
    """Pure fixture checks plus one separately opted-in migration operation."""

    def setUp(self):
        execution = os.environ.get('ATM_PAPER_EXECUTION_MODE')
        if execution and os.environ.get('ATM_PAPER_DEVICE_MODE'):
            self.fail('Select one explicit migration operation at a time')
        if execution and self._testMethodName != 'test_explicit_execution_migration':
            self.skipTest('Run pure fixture checks separately from execution migration')
        if os.environ.get('ATM_PAPER_DEVICE_MODE') and self._testMethodName != 'test_explicit_device_migration':
            self.skipTest('Run pure fixture checks separately from the explicit existing-file operation')

    def test_all_fifty_plans_have_exact_counts_and_repeatable_assignments(self):
        symbols = ['PAPERTEST' + str(index).zfill(2) + 'USDT' for index in range(50)]
        plan = build_plan(symbols, allocation = 'original')
        self.assertEqual(plan, build_plan(symbols, allocation = 'original'))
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
                build_plan(bad, allocation = 'original')

    def test_cpu5_gpu45_changes_only_twenty_one_device_references(self):
        original = build_plan(CONFIRMED_SYMBOLS, allocation = 'original')
        updated = build_plan(CONFIRMED_SYMBOLS)
        self.assertEqual(sum(item['nna']['device'] == 'cuda' for item in updated), 45)
        self.assertEqual({item['symbol'] for item in updated if item['nna']['device'] == 'cpu'}, CPU_SYMBOLS)
        self.assertEqual(sum(old['nna']['code'] != new['nna']['code'] for old, new in zip(original, updated)), 21)
        for old, new in zip(original, updated):
            with self.subTest(symbol = old['symbol']):
                self.assertEqual(old['symbol'], new['symbol'])
                self.assertEqual(old['analysisCode'], new['analysisCode'])
                self.assertEqual(old['configurationCode'], new['configurationCode'])
                self.assertEqual(old['general'], new['general'])
                for field in ('scope', 'intervalID', 'type'):
                    self.assertEqual(old['nna'][field], new['nna'][field])
                restored = deepcopy(new['configuration'])
                interval = new['nna']['intervalID']
                if interval is None:
                    restored['combined']['NNA_0']['nnCode'] = old['nna']['code']
                else:
                    restored[interval]['NNA_0_NeuralNetworkCode'] = old['nna']['code']
                self.assertEqual(restored, old['configuration'])

    def test_explicit_device_migration(self):
        mode = os.environ.get('ATM_PAPER_DEVICE_MODE')
        if not mode:
            self.skipTest('ATM_PAPER_DEVICE_MODE required for the existing-file device migration')
        target = os.environ.get('ATM_PAPER_DEVICE_TARGET', 'cpu5_gpu45')
        number = int(os.environ['ATM_PAPER_DEVICE_LAUNCH'])
        def emit(event, **values):
            print(json.dumps({'event': event, 'observerEpochSeconds': time.time(), **values},
                             allow_nan = False, separators = (',', ':')), flush = True)
        run_device_migration(emit, mode, target, number)

    def test_explicit_execution_migration(self):
        mode = os.environ.get('ATM_PAPER_EXECUTION_MODE')
        if not mode:
            self.skipTest('ATM_PAPER_EXECUTION_MODE required for the existing-file execution migration')
        number = int(os.environ['ATM_PAPER_EXECUTION_LAUNCH'])
        def emit(event, **values):
            print(json.dumps({'event': event, 'observerEpochSeconds': time.time(), **values},
                             allow_nan = False, separators = (',', ':')), flush = True)
        run_execution_migration(emit, mode, number)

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
