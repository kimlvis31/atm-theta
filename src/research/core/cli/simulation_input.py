"""JSON boundary for Research's existing historical simulation worker.

Module import uses only the standard library; TEF descriptors are resolved lazily
from the existing registry. Indicator-specific mathematical checks remain in
Simulation.start(), using the existing analyzer constructors.
JSON arrays become worker tuples/sets and interval object keys become integers.
"""
import copy
import importlib
import json
import math
import re
from datetime import datetime
from common.trade_strat.contracts import DEFAULT_STRATEGY_TYPE, usesTargetExposure


_FIELDS = ('simulationCode', 'simulationRange', 'considerSlippage',
           'assets', 'positions', 'currencyAnalysisConfigurations', 'tradeConfigurations')
_OPTIONAL_FIELDS=('gpuWorkload','device','precision','enginePrecision','analysisPrecision','strategyParameterPrecision','inferencePrecision','analysisExport','partialLimitFills')
_TARGETS = ('kline', 'depth', 'aggTrade', 'metric')
_MASTERS = ('SMA', 'EMA', 'WMA', 'BOL', 'DMIxADX', 'IVP', 'MST', 'MFI', 'MMACD',
            'NES', 'NNA', 'PSAR', 'STS', 'SWING', 'TPD', 'VOL', 'WOI')
_IDENTIFIER = re.compile(r'[A-Za-z0-9_-]{1,100}\Z')


def _error(field, message):
    raise ValueError(f'{field}: {message}')


def _object(value, field, required = (), optional = ()):
    if type(value) is not dict:
        _error(field, 'must be a JSON object')
    if set(required) - value.keys():
        _error(field, 'missing required fields (' + ', '.join(key for key in required if key not in value) + ')')
    if required and value.keys() - set(required) - set(optional):
        _error(field, 'contains unsupported fields')
    return value


def _name(value, field):
    # Codes/symbols must remain safe Windows filenames.
    if type(value) is not str or not _IDENTIFIER.fullmatch(value):
        _error(field, 'use 1-100 ASCII letters, digits, underscores or hyphens')
    if value.upper().split('.')[0] in {'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(1, 10)), *(f'LPT{i}' for i in range(1, 10))}:
        _error(field, 'reserved filename is not allowed')
    return value


def _number(value, field, minimum = 0, maximum = None, integer = False, unlimited = False):
    # JSON null represents the GUI's unlimited maxAllocatedBalance (float inf).
    if value is None and unlimited:
        return float('inf')
    try:
        finite = math.isfinite(value)
    except (TypeError, OverflowError):
        finite = False
    if type(value) not in ((int,) if integer else (int, float)) or not finite:
        _error(field, 'must be a finite integer' if integer else 'must be a finite number')
    if value < minimum or (maximum is not None and maximum < value):
        _error(field, 'is outside the supported range')
    return value


def _boolean(value, field):
    if type(value) is not bool:
        _error(field, 'must be true or false')
    return value


def _timestamp(value, field):
    if type(value) is str:
        try:
            parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
            if parsed.tzinfo is None:
                _error(field, 'ISO time must include Z or an explicit UTC offset')
            value = parsed.timestamp()
            if not value.is_integer():
                _error(field, 'must have whole-second precision')
            value = int(value)
        except (ValueError, OverflowError):
            _error(field, 'use Unix seconds or ISO time with Z/UTC offset')
    return _number(value, field, maximum = 253402300799, integer = True)


def _range(value, field, inclusive = False):
    if type(value) not in (list, tuple) or len(value) != 2:
        _error(field, 'must contain start and end timestamps')
    result = tuple(_timestamp(item, field) for item in value)
    if result[0] > result[1] or (not inclusive and result[0] == result[1]):
        _error(field, 'start must be before end' if not inclusive else 'start must not be after end')
    return result


def _json_tree(value, field):
    if value is None or type(value) in (str, bool):
        return
    if type(value) in (int, float):
        _number(value, field, -float('inf'))
        return
    if type(value) is list:
        for item in value:
            _json_tree(item, field)
        return
    if type(value) is dict and all(type(key) is str for key in value):
        for item in value.values():
            _json_tree(item, field)
        return
    _error(field, 'contains unsupported JSON types')


def _strategy_settings(tc, *, device='CPU'):
    strategyType = tc.get('strategyType', DEFAULT_STRATEGY_TYPE)
    if 'strategyType' in tc:
        try:
            from common.trade_strat.strategy_loader import getStrategy, normalizeStrategyType
            normalized = normalizeStrategyType(strategyType)
            spec = None
            if device == 'GPU' and not usesTargetExposure(normalized):
                from pathlib import Path
                from research.core.simulation.gpu.strategy_registry import load_registry
                spec = load_registry(Path(__file__).resolve().parents[4]).resolve(normalized)
            else:
                getStrategy(strategyType)
        except Exception:
            _error('tradeConfigurations strategyType', 'unsupported trading strategy')
        params = tc.get('strategyParams', {} if usesTargetExposure(normalized) else None)
        _object(params, 'tradeConfigurations strategyParams')
        _json_tree(params, 'tradeConfigurations strategyParams')
        tc['strategyParams'] = params
        if spec is not None and spec.input_kind in ('external_target', 'kline_window'):
            tc['strategyType'] = normalized
            expected = set(spec.parameter_names)
            if spec.input_kind == 'kline_window':
                expected.add('nSamples')
            if set(params) != expected:
                _error('tradeConfigurations strategyParams', 'requires ' + ', '.join(sorted(expected)))
            for name in spec.parameter_names:
                _number(params[name], 'tradeConfigurations ' + name, 0)
            if spec.input_kind == 'kline_window':
                _number(params['nSamples'], 'tradeConfigurations nSamples', 2, 16777215, integer=True)
        if 'gpuInputs' in tc:
            if spec is None or spec.input_kind != 'external_target':
                _error('tradeConfigurations gpuInputs', 'requires a GPU strategy with external input')
            inputs = _object(tc['gpuInputs'], 'tradeConfigurations gpuInputs', ('symbol','analysis','timestamps'))
            _name(inputs['symbol'], 'tradeConfigurations gpuInputs symbol')
            from pathlib import Path
            from .gpu_jobs import safe_path
            for field in ('analysis', 'timestamps'):
                safe_path(Path(__file__).resolve().parents[4], inputs[field], '.npy')
        elif spec is not None and spec.input_kind == 'external_target':
            _error('tradeConfigurations gpuInputs', 'explicit recorded external inputs are required')
        if not usesTargetExposure(normalized):
            return
    elif 'strategyParams' in tc:
        _error('tradeConfigurations strategyParams', 'requires strategyType')
    elif 'gpuInputs' in tc:
        _error('tradeConfigurations gpuInputs', 'requires explicit GPU external-input strategyType')
    for field in ('teff_functionType', 'teff_functionParams'):
        if field not in tc:
            _error('tradeConfigurations ' + field, 'is required for the TEF strategy')
    functionType = _name(tc['teff_functionType'], 'tradeConfigurations teff_functionType')
    registry = importlib.import_module('common.trade_strat.teffunctions')
    if functionType not in registry.TEFFUNCTIONS_DESCRIPTORS:
        _error('tradeConfigurations teff_functionType', 'unsupported TEF function')
    descriptors = registry.TEFFUNCTIONS_DESCRIPTORS[functionType]
    params = tc['teff_functionParams']
    if type(params) not in (list, tuple) or len(params) != len(descriptors):
        _error('tradeConfigurations teff_functionParams', 'parameter count must match the TEF descriptor')
    for value, descriptor in zip(params, descriptors):
        _json_tree(value, 'tradeConfigurations teff_functionParams')
        try:
            acceptable = descriptor['isAcceptable'](value)
        except Exception:
            acceptable = False
        if not acceptable:
            _error('tradeConfigurations teff_functionParams', 'parameter is outside the TEF descriptor range')
    tc['teff_functionParams'] = tuple(params)


def _validate(data):
    """Return fresh addSimulation kwargs, or raise a value-free field error.

    Supply all seven top-level fields. See scripts/research/simulation/example.json.
    dataRanges describe locally available inclusive ranges, in chronological order.
    Their availability is ultimately checked by the existing data manager/worker.
    """
    _object(data,'simulation',_FIELDS,optional=_OPTIONAL_FIELDS)
    if data.get('device', 'CPU') not in ('CPU', 'GPU'):
        _error('device', 'must be CPU or GPU')
    if 'analysisExport' in data and data['analysisExport'] is not False:
        _error('analysisExport', 'analysis export is no longer supported')
    if 'gpuWorkload' in data:
        if data.get('device','CPU')!='GPU':
            _error('gpuWorkload','applies only to GPU simulation')
        if data['gpuWorkload'] is None:
            _error('gpuWorkload','must be a JSON object')
        from research.core.simulation.gpu.precision import resolve_workload
        resolve_workload(data['gpuWorkload'])
    result = copy.deepcopy(data)
    from research.core.simulation.inference_precision import resolve_inference_precision
    result['inferencePrecision'] = resolve_inference_precision(data.get('inferencePrecision'))
    if data.get('device','CPU')=='CPU' and result['inferencePrecision']==8:
        _error('inferencePrecision','CPU FP8 is unavailable; choose FP16 or FP32')
    result.pop('analysisExport', None)
    if 'partialLimitFills' in result:
        _boolean(result['partialLimitFills'], 'partialLimitFills')
        if not result['partialLimitFills']:
            result.pop('partialLimitFills')
    if data.get('device', 'CPU') == 'GPU':
        from research.core.simulation.gpu.precision import resolve_precision,resolve_precision_groups,announce_precision_adjustments
        result['precision'] = resolve_precision('simulation', data.get('precision'))
        groups = resolve_precision_groups('simulation',result['precision'],engine_precision=data.get('enginePrecision'),
            analysis_precision=data.get('analysisPrecision'),strategy_parameter_precision=data.get('strategyParameterPrecision'),inference_precision=result['inferencePrecision'])
        announce_precision_adjustments(groups)
        result.update(enginePrecision=groups.engine,analysisPrecision=groups.analysis,
            strategyParameterPrecision=groups.strategy_parameter,inferencePrecision=groups.inference)
    elif 'precision' in data:
        _error('precision', 'applies only to GPU simulation')
    elif any(field in data for field in ('enginePrecision','analysisPrecision','strategyParameterPrecision')):
        _error('enginePrecision/analysisPrecision/strategyParameterPrecision','apply only to GPU simulation; CPU retains its existing engine and indicators')
    code = result['simulationCode']
    if code is not None:
        _name(code, 'simulationCode')
    result['simulationRange'] = _range(result['simulationRange'], 'simulationRange')
    for field in ('considerSlippage',):
        _boolean(result[field], field)
    assets = _object(result['assets'], 'assets')
    positions = _object(result['positions'], 'positions')
    cacs = _object(result['currencyAnalysisConfigurations'], 'currencyAnalysisConfigurations')
    tcs = _object(result['tradeConfigurations'], 'tradeConfigurations')
    if not assets or not positions:
        _error('assets/positions', 'at least one asset and one position are required')

    for cacCode, intervals in cacs.items():
        from common.market_analysis.configuration import decodeConfiguration
        intervals = decodeConfiguration(intervals)
        _name(cacCode, 'currencyAnalysisConfigurations code')
        _object(intervals, 'currencyAnalysisConfigurations intervals')
        normalized = {}
        for interval, settings in intervals.items():
            if interval == 'combined':
                normalized[interval] = settings
                continue
            if type(interval) is int:
                intervalID = interval
            elif type(interval) is str and interval in tuple(str(i) for i in range(15)):
                intervalID = int(interval)
            else:
                _error('currencyAnalysisConfigurations interval', 'use interval IDs 0-14')
            if not 0 <= intervalID <= 14 or intervalID in normalized:
                _error('currencyAnalysisConfigurations interval', 'invalid or duplicate interval ID')
            _object(settings, 'currencyAnalysisConfigurations settings')
            _json_tree(settings, 'currencyAnalysisConfigurations settings')
            for master in _MASTERS:
                _boolean(settings.get(master + '_Master'), 'currencyAnalysisConfigurations ' + master + '_Master')
            for key, value in settings.items():
                if key.endswith('_LineActive'):
                    _boolean(value, 'currencyAnalysisConfigurations LineActive')
            if not any(settings[master + '_Master'] for master in _MASTERS) and not intervals.get('combined'):
                _error('currencyAnalysisConfigurations settings', 'enable at least one analysis master')
            normalized[intervalID] = settings
        if not normalized:
            _error('currencyAnalysisConfigurations intervals', 'at least one interval is required')
        cacs[cacCode] = normalized

    tcFields = ('leverage', 'isolated', 'orderType', 'orderOffset', 'direction', 'fullStopLossImmediate',
                'fullStopLossClose', 'postStopLossReentry')
    for tcCode, tc in tcs.items():
        _name(tcCode, 'tradeConfigurations code')
        _object(tc, 'tradeConfigurations settings', tcFields,
                ('teff_functionType', 'teff_functionParams', 'strategyType', 'strategyParams', 'gpuInputs'))
        _number(tc['leverage'], 'tradeConfigurations leverage', 1, 20, integer = True)
        for field in ('isolated', 'postStopLossReentry'):
            _boolean(tc[field], 'tradeConfigurations ' + field)
        if tc['orderType'] not in ('LIMIT', 'MARKET', 'ADAPTIVE'):
            _error('tradeConfigurations orderType', 'use LIMIT, MARKET or ADAPTIVE')
        if tc['direction'] not in ('LONG', 'SHORT', 'BOTH'):
            _error('tradeConfigurations direction', 'use LONG, SHORT or BOTH')
        if tc['orderType'] == 'MARKET':
            if tc['orderOffset'] is not None:
                _error('tradeConfigurations orderOffset', 'must be null for MARKET')
        else:
            _number(tc['orderOffset'], 'tradeConfigurations orderOffset', 0, 1)
        for field in ('fullStopLossImmediate', 'fullStopLossClose'):
            if tc[field] is not None:
                _number(tc[field], 'tradeConfigurations ' + field, 0, 1)
        _strategy_settings(tc, device=data.get('device', 'CPU'))

    positionFields = ('contractType', 'quoteAsset', 'precisions', 'dataRanges', 'currencyAnalysisConfigurationCode',
                      'tradeConfigurationCode', 'isolated', 'leverage', 'assumedRatio', 'weightedAssumedRatio',
                      'maxAllocatedBalance', 'firstOpenTSs', 'tradable')
    for symbol, position in positions.items():
        _name(symbol, 'positions symbol')
        _object(position, 'positions settings', positionFields)
        if position['contractType'] not in ('PERPETUAL', 'TRADIFI_PERPETUAL'):
            _error('positions contractType', 'unsupported contract type')
        for field in ('quoteAsset', 'currencyAnalysisConfigurationCode', 'tradeConfigurationCode'):
            _name(position[field], 'positions ' + field)
        if position['quoteAsset'] not in assets:
            _error('positions quoteAsset', 'must reference a supplied asset')
        if position['currencyAnalysisConfigurationCode'] not in cacs:
            _error('positions currencyAnalysisConfigurationCode', 'must reference a supplied configuration')
        if position['tradeConfigurationCode'] not in tcs:
            _error('positions tradeConfigurationCode', 'must reference a supplied configuration')
        tc = tcs[position['tradeConfigurationCode']]
        if 'gpuInputs' in tc and tc['gpuInputs']['symbol'] != symbol:
            _error('tradeConfigurations gpuInputs symbol', 'must match its position symbol')
        _boolean(position['isolated'], 'positions isolated')
        _number(position['leverage'], 'positions leverage', 1, 20, integer = True)
        if position['isolated'] != tc['isolated'] or position['leverage'] != tc['leverage']:
            _error('positions leverage/isolated', 'must match the referenced trade configuration')
        if _boolean(position['tradable'], 'positions tradable') is not True:
            _error('positions tradable', 'only tradable positions are sent to the simulation worker')
        _number(position['assumedRatio'], 'positions assumedRatio', 0)
        _number(position['weightedAssumedRatio'], 'positions weightedAssumedRatio', 0)
        if not math.isclose(position['weightedAssumedRatio'], round(position['assumedRatio'] * position['leverage'], 3)):
            _error('positions weightedAssumedRatio', 'must equal assumedRatio times leverage rounded to 3 decimals')
        position['maxAllocatedBalance'] = _number(position['maxAllocatedBalance'], 'positions maxAllocatedBalance', unlimited = True)
        _object(position['precisions'], 'positions precisions', ('price', 'quantity', 'quote'))
        for precision in position['precisions'].values():
            _number(precision, 'positions precisions', 0, 18, integer = True)
        _object(position['firstOpenTSs'], 'positions firstOpenTSs', _TARGETS)
        _object(position['dataRanges'], 'positions dataRanges', _TARGETS)
        overlap = False
        for target in _TARGETS:
            first = position['firstOpenTSs'][target]
            if first is not None:
                position['firstOpenTSs'][target] = _timestamp(first, 'positions firstOpenTSs ' + target)
            ranges = position['dataRanges'][target]
            if ranges is None:
                continue
            if type(ranges) is not list:
                _error('positions dataRanges ' + target, 'must be an array of ranges or null')
            normalized = [_range(item, 'positions dataRanges ' + target, inclusive = True) for item in ranges]
            if any(a[1] >= b[0] for a, b in zip(normalized, normalized[1:])):
                _error('positions dataRanges ' + target, 'ranges must be sorted and non-overlapping')
            position['dataRanges'][target] = normalized
            overlap |= any(start <= result['simulationRange'][1] and result['simulationRange'][0] <= end for start, end in normalized)
        if not overlap:
            _error('positions dataRanges', 'at least one available data range must overlap the simulation range')

    assetFields = ('initialWalletBalance', 'allocatableBalance', 'allocationRatio', 'assumedRatio',
                   'weightedAssumedRatio', 'maxAllocatedBalance', '_positionSymbols',
                   '_positionSymbols_crossed', '_positionSymbols_isolated')
    for assetName, asset in assets.items():
        _name(assetName, 'assets name')
        if assetName not in ('USDT', 'USDC'):
            _error('assets name', 'use USDT or USDC as in the Research GUI')
        _object(asset, 'assets settings', assetFields)
        for field in ('initialWalletBalance', 'allocatableBalance', 'assumedRatio'):
            _number(asset[field], 'assets ' + field)
        _number(asset['allocationRatio'], 'assets allocationRatio', 0, 1)
        if asset['allocatableBalance'] > asset['initialWalletBalance']:
            _error('assets allocatableBalance', 'must not exceed initialWalletBalance')
        members = {symbol for symbol, pos in positions.items() if pos['quoteAsset'] == assetName}
        for field, expected in (('_positionSymbols', members),
                                ('_positionSymbols_crossed', {s for s in members if not positions[s]['isolated']}),
                                ('_positionSymbols_isolated', {s for s in members if positions[s]['isolated']})):
            values = asset[field]
            if type(values) not in (list, set) or any(type(item) is not str for item in values):
                _error('assets ' + field, 'must be a symbol array')
            if len(values) != len(set(values)) or set(values) != expected:
                _error('assets ' + field, 'must match the supplied positions and margin types')
            asset[field] = set(values)
        if members:
            _number(asset['weightedAssumedRatio'], 'assets weightedAssumedRatio')
            asset['maxAllocatedBalance'] = _number(asset['maxAllocatedBalance'], 'assets maxAllocatedBalance', unlimited = True)
        elif asset['weightedAssumedRatio'] is not None or asset['maxAllocatedBalance'] is not None:
            _error('assets', 'unused assets require null weightedAssumedRatio and maxAllocatedBalance')
    return result


def validate(data):
    """Return normalized addSimulation kwargs without leaking invalid input values."""
    try:
        return _validate(data)
    except (TypeError, OverflowError, RecursionError):
        _error('simulation', 'invalid nested field types or excessive JSON depth')


async def _prompt(ask):
    """Collect raw values; the caller validates and handles cancellation."""
    from pathlib import Path
    examplePath = Path(__file__).resolve().parents[4] / 'scripts/research/simulation/example.json'
    try:
        with examplePath.open(encoding='utf-8') as source:
            template = json.load(source)
        _object(template, 'prompt defaults', ('assets', 'positions', 'currencyAnalysisConfigurations', 'tradeConfigurations'),
                tuple(field for field in _FIELDS + _OPTIONAL_FIELDS if field not in
                      ('assets', 'positions', 'currencyAnalysisConfigurations', 'tradeConfigurations')))
        for field in ('assets', 'positions', 'currencyAnalysisConfigurations', 'tradeConfigurations'):
            _object(template[field], 'prompt defaults ' + field)
        defaultSymbol, defaultPosition = next(iter(template['positions'].items()))
        _object(defaultPosition, 'prompt defaults position')
        defaultAsset = defaultPosition['quoteAsset']
        defaultAnalysisCode = defaultPosition['currencyAnalysisConfigurationCode']
        defaultTradeCode = defaultPosition['tradeConfigurationCode']
        for field in ('contractType', 'isolated', 'leverage', 'assumedRatio', 'maxAllocatedBalance'):
            defaultPosition[field]
        _object(defaultPosition['precisions'], 'prompt defaults precisions', ('price', 'quantity', 'quote'))
        _object(template['assets'][defaultAsset], 'prompt defaults asset')
        for field in ('initialWalletBalance', 'allocatableBalance', 'allocationRatio'):
            template['assets'][defaultAsset][field]
        intervals = _object(template['currencyAnalysisConfigurations'][defaultAnalysisCode], 'prompt defaults analyses')
        defaultInterval = next(iter(intervals))
        _object(intervals[defaultInterval], 'prompt defaults interval')
        strategyDefaults = _object(template['tradeConfigurations'][defaultTradeCode], 'prompt defaults strategy',
            ('leverage', 'isolated', 'orderType', 'orderOffset', 'direction', 'fullStopLossImmediate',
             'fullStopLossClose', 'postStopLossReentry'),
            ('strategyType', 'strategyParams', 'teff_functionType', 'teff_functionParams', 'gpuInputs'))
    except (OSError, UnicodeError, ValueError, KeyError, StopIteration, TypeError, AttributeError, RecursionError):
        raise ValueError('simulation prompt defaults: scripts/research/simulation/example.json '
                         'is missing or has an invalid template format') from None

    async def text(label, default):
        answer = (await ask(f'{label} [{default}]: ')).strip()
        return answer or default

    async def typed(label, default):
        answer = await ask(f'{label} (JSON; blank = {json.dumps(default)}): ')
        if not answer.strip():
            return copy.deepcopy(default)
        try:
            return json.loads(answer)
        except (json.JSONDecodeError, ValueError, RecursionError):
            _error(label.split(' ')[0], 'invalid JSON input')

    async def count(label):
        value = await typed(label, 1)
        return _number(value, label, 1, 100, integer = True)

    result = {}
    result['simulationCode'] = (await ask('Simulation code (letters/digits/_/-, blank = automatic): ')).strip() or None
    start = await ask('Simulation start (Unix seconds or ISO UTC, e.g. 2026-01-01T00:00:00Z): ')
    end = await ask('Simulation end (Unix seconds or ISO UTC, after start): ')
    result['simulationRange'] = [int(value) if value.strip().isdigit() else value.strip() for value in (start, end)]
    defaultPosition['dataRanges'] = {target: ([result['simulationRange'].copy()] if target == 'kline' else None) for target in _TARGETS}
    defaultPosition['firstOpenTSs'] = {target: (result['simulationRange'][0] if target == 'kline' else None) for target in _TARGETS}
    result['considerSlippage'] = await typed('considerSlippage true/false', True)
    partial = await typed('partialLimitFills (LIMIT: current-bar opposite taker volume; MARKET unchanged; default OFF) true/false', False)
    _boolean(partial, 'partialLimitFills')
    if partial:
        result['partialLimitFills'] = True
    result['device'] = await text('Simulation device CPU/GPU', 'CPU')
    if result['device'] == 'GPU':
        result['enginePrecision'] = await text('GPU engine precision FP32/FP64', 'FP64')
        result['analysisPrecision'] = await text('GPU indicator precision FP32/FP64', 'FP64')
        result['strategyParameterPrecision'] = await text('GPU strategy parameter precision FP16/FP32/FP64', 'FP64')
    choices='FP8/FP16/FP32' if result['device']=='GPU' else 'FP16/FP32'
    result['inferencePrecision'] = await text('Neural-network inference precision '+choices,'FP32')
    result['assets'] = {}
    for index in range(await count('assets count')):
        name = await text(f'assets entry {index + 1} name USDT/USDC', defaultAsset if index == 0 else 'USDC')
        _name(name, 'assets name')
        if name in result['assets']:
            _error('assets name', 'duplicate asset')
        asset = {}
        for field in ('initialWalletBalance', 'allocatableBalance', 'allocationRatio'):
            asset[field] = await typed('assets ' + field, template['assets'][defaultAsset][field])
        result['assets'][name] = asset
    result['positions'] = {}
    for index in range(await count('positions count')):
        symbol = await text(f'positions entry {index + 1} symbol', defaultSymbol)
        _name(symbol, 'positions symbol')
        if symbol in result['positions']:
            _error('positions symbol', 'duplicate position')
        position = {}
        base = defaultPosition
        for field in ('contractType', 'quoteAsset', 'currencyAnalysisConfigurationCode', 'tradeConfigurationCode'):
            position[field] = await text('positions ' + field, base[field])
        for field in ('isolated', 'leverage', 'assumedRatio', 'maxAllocatedBalance'):
            position[field] = await typed('positions ' + field + (' (null = unlimited)' if field == 'maxAllocatedBalance' else ''), base[field])
        position['precisions'] = {}
        for field in ('price', 'quantity', 'quote'):
            position['precisions'][field] = await typed('positions precisions ' + field, base['precisions'][field])
        position['dataRanges'] = {}
        position['firstOpenTSs'] = {}
        for target in _TARGETS:
            position['dataRanges'][target] = await typed('positions dataRanges ' + target + ' [[inclusive start,end],...] or null; Unix seconds or ISO UTC', base['dataRanges'][target])
            position['firstOpenTSs'][target] = await typed('positions firstOpenTSs ' + target + ' timestamp or null', base['firstOpenTSs'][target])
        _number(position['assumedRatio'], 'positions assumedRatio')
        _number(position['leverage'], 'positions leverage', 1, 20, integer = True)
        if position['maxAllocatedBalance'] is not None:
            _number(position['maxAllocatedBalance'], 'positions maxAllocatedBalance')
        _boolean(position['isolated'], 'positions isolated')
        position['weightedAssumedRatio'] = round(position['assumedRatio'] * position['leverage'], 3)
        position['tradable'] = True
        result['positions'][symbol] = position
    result['currencyAnalysisConfigurations'] = {}
    for index in range(await count('currencyAnalysisConfigurations count')):
        code = await text(f'currencyAnalysisConfigurations entry {index + 1} code', defaultAnalysisCode)
        _name(code, 'currencyAnalysisConfigurations code')
        if code in result['currencyAnalysisConfigurations']:
            _error('currencyAnalysisConfigurations code', 'duplicate configuration')
        intervals = {}
        for _ in range(await count('currencyAnalysisConfigurations interval count')):
            interval = await text('currencyAnalysisConfigurations interval ID 0=1m through 14=1M', defaultInterval)
            if interval in intervals:
                _error('currencyAnalysisConfigurations interval', 'duplicate interval')
            intervals[interval] = await typed('currencyAnalysisConfigurations interval settings (all master bools plus indicator parameters; worker validates indicator math)', template['currencyAnalysisConfigurations'][defaultAnalysisCode][defaultInterval])
        result['currencyAnalysisConfigurations'][code] = intervals
    result['tradeConfigurations'] = {}
    for index in range(await count('tradeConfigurations count')):
        code = await text(f'tradeConfigurations entry {index + 1} code', defaultTradeCode)
        _name(code, 'tradeConfigurations code')
        if code in result['tradeConfigurations']:
            _error('tradeConfigurations code', 'duplicate configuration')
        tc = {}
        strategyType = await text('tradeConfigurations strategyType',
                                  strategyDefaults.get('strategyType', DEFAULT_STRATEGY_TYPE))
        for field, default in strategyDefaults.items():
            if field in ('strategyType', 'strategyParams'):
                continue
            if not usesTargetExposure(strategyType.lower()) and field in ('teff_functionType', 'teff_functionParams'):
                continue
            if type(default) is str:
                tc[field] = await text('tradeConfigurations ' + field, default)
            else:
                tc[field] = await typed('tradeConfigurations ' + field, default)
        if not usesTargetExposure(strategyType.lower()):
            tc['strategyType'] = strategyType
            tc['strategyParams'] = await typed('tradeConfigurations strategyParams', strategyDefaults.get('strategyParams', {}))
        result['tradeConfigurations'][code] = tc
    # GUI-derived fields never need to be entered manually.
    for name, asset in result['assets'].items():
        members = {symbol: pos for symbol, pos in result['positions'].items() if pos['quoteAsset'] == name}
        asset['_positionSymbols'] = list(members)
        asset['_positionSymbols_crossed'] = [symbol for symbol, pos in members.items() if not pos['isolated']]
        asset['_positionSymbols_isolated'] = [symbol for symbol, pos in members.items() if pos['isolated']]
        asset['assumedRatio'] = sum(pos['assumedRatio'] for pos in members.values())
        asset['weightedAssumedRatio'] = sum(pos['weightedAssumedRatio'] for pos in members.values()) if members else None
        asset['maxAllocatedBalance'] = (None if any(pos['maxAllocatedBalance'] is None for pos in members.values())
                                        else sum(pos['maxAllocatedBalance'] for pos in members.values())) if members else None
    return result


async def prompt(ask):
    try:
        return await _prompt(ask)
    except (TypeError, OverflowError, RecursionError):
        _error('simulation', 'invalid nested field types or excessive JSON depth')
