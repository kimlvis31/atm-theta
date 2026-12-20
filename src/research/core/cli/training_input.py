"""Offline input handling for training an existing Research model.

Dates use UTC (``YYYY/MM/DD HH:MM`` or an ISO date with a UTC offset).
The returned dictionary is suitable for TRADEMANAGER's ``runTraining`` FAR.
Model existence, its control key and locally available data remain core checks.
Interactive ``safetensors:SOURCE`` asks for a new output code, a CPU/CUDA device
and optional analysis configuration JSON. Both flows select trainingPrecision
(default FP32; explicit FP16 requires a supported CPU/CUDA AMP backend).
"""
import math
import json
from datetime import datetime, timezone


_OPTIMIZERS = {
    'SGD': {'momentum': 0, 'dampening': 0, 'weight_decay': 0, 'nesterov': False},
    'Adam': {'betas': (0.9, 0.999), 'eps': 1e-8, 'weight_decay': 0, 'amsgrad': False},
    'RMSprop': {'momentum': 0, 'alpha': 0.99, 'eps': 1e-8, 'centered': False, 'weight_decay': 0},
    'Adagrad': {'lr_decay': 0, 'weight_decay': 0, 'initial_accumulator_value': 0, 'eps': 1e-10},
    'AdamW': {'betas': (0.9, 0.999), 'eps': 1e-8, 'weight_decay': 0, 'amsgrad': False},
}
_LOSSES = ('MSE', 'MAE', 'BCE')
_FIELDS = {'neuralNetworkCode', 'controlKey', 'targetCurrencySymbol', 'targetRange',
           'optimizer', 'lossFunction', 'swingRange', 'nEpochs', 'batchSize', 'learningRate'}
_OPTIONAL_FIELDS = {'outputNeuralNetworkCode', 'analysisConfig', 'trainingDevice', 'trainingPrecision'}


def resolve_training_precision(value=32):
    if isinstance(value,str):
        value = value.strip().upper()
        if value.startswith('FP'):value = value[2:]
        if value not in ('16','32'):
            _error('trainingPrecision','must be FP16 or FP32')
        value = int(value)
    if type(value) is not int or value not in (16,32):
        _error('trainingPrecision','must be FP16 or FP32')
    return value


def _error(field, reason):
    # Never include submitted values (including unknown dictionary keys).
    raise ValueError(f'{field}: {reason}')


def _number(value, field, minimum = 0, maximum = None, exclusiveMinimum = False):
    if type(value) not in (int, float):
        _error(field, 'must be a finite number')
    try:
        value = float(value)
    except (OverflowError, ValueError):
        _error(field, 'must be a finite number')
    if not math.isfinite(value):
        _error(field, 'must be a finite number')
    if value < minimum or (exclusiveMinimum and value == minimum):
        _error(field, 'is below the allowed range')
    if maximum is not None and value > maximum:
        _error(field, 'is above the allowed range')
    return value


def _date(value, field):
    if isinstance(value, str):
        try:
            try:
                parsed = datetime.strptime(value, '%Y/%m/%d %H:%M').replace(tzinfo = timezone.utc)
            except ValueError:
                parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
                if parsed.tzinfo is None or parsed.utcoffset().total_seconds() != 0:
                    _error(field, 'must specify UTC')
            value = parsed.timestamp()
        except (ValueError, OverflowError, OSError):
            _error(field, 'must be UTC YYYY/MM/DD HH:MM, an ISO UTC date, or epoch seconds')
    return _number(value, field)


def _description(value, field, allowed):
    if not isinstance(value, dict) or set(value) != {'type', 'params'}:
        _error(field, 'must contain type and params only')
    kind = value['type']
    if not isinstance(kind, str) or kind not in allowed:
        _error(field + '.type', 'unsupported type')
    params = value['params']
    if params is None:
        params = {}
    if not isinstance(params, dict):
        _error(field + '.params', 'must be an object or null')
    return kind, dict(params)


def _optimizer(value):
    kind, params = _description(value, 'optimizer', _OPTIMIZERS)
    if set(params) - set(_OPTIMIZERS[kind]):
        _error('optimizer.params', 'contains unsupported fields')
    for name, value in params.items():
        field = 'optimizer.params.' + name
        if name in ('nesterov', 'amsgrad', 'centered'):
            if type(value) is not bool:
                _error(field, 'must be a boolean')
        elif name == 'betas':
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                _error(field, 'must contain two numbers in [0, 1)')
            betas = tuple(_number(item, field, maximum = 1) for item in value)
            if any(item == 1 for item in betas):
                _error(field, 'must contain two numbers in [0, 1)')
            params[name] = betas
        else:
            params[name] = _number(value, field)
    if kind == 'SGD' and params.get('nesterov', False):
        if params.get('momentum', 0) <= 0 or params.get('dampening', 0) != 0:
            _error('optimizer.params.nesterov', 'requires positive momentum and zero dampening')
    return {'type': kind, 'params': params}


def _loss(value):
    kind, params = _description(value, 'lossFunction', _LOSSES)
    if set(params) - {'reduction'}:
        _error('lossFunction.params', 'contains unsupported fields')
    # The training loop calls loss.item()/backward() and needs a scalar loss.
    if params.get('reduction', 'mean') not in ('mean', 'sum'):
        _error('lossFunction.params.reduction', 'must be mean or sum')
    return {'type': kind, 'params': params}


def validate(data, requireControlKey = True):
    """Validate without I/O; return fresh, typed ``runTraining`` keyword arguments.

    With ``requireControlKey = False``, a missing key is allowed so the caller can
    check non-secret settings before asking for a key using hidden input.
    """
    if not isinstance(data, dict):
        _error('training', 'must be an object')
    if set(data) - _FIELDS - _OPTIONAL_FIELDS:
        _error('training', 'contains unsupported fields')
    for field in sorted(_FIELDS - {'controlKey'}):
        if field not in data:
            _error(field, 'is required')
    result = {'trainingPrecision':resolve_training_precision(data.get('trainingPrecision',32))}
    if 'outputNeuralNetworkCode' in data:
        from research.core.cli.simulation_input import _name
        result['outputNeuralNetworkCode'] = _name(data['outputNeuralNetworkCode'], 'outputNeuralNetworkCode')
    if 'trainingDevice' in data:
        if not isinstance(data['trainingDevice'], str) or data['trainingDevice'] not in ('auto', 'cpu', 'cuda', 'cuda:0'):
            _error('trainingDevice', 'must be auto, cpu, cuda or cuda:0')
        if 'outputNeuralNetworkCode' not in result:
            _error('trainingDevice', 'requires outputNeuralNetworkCode for safetensors training')
        result['trainingDevice'] = data['trainingDevice']
    if 'analysisConfig' in data:
        from common.market_analysis.configuration import decodeConfiguration
        from research.core.cli.simulation_input import _json_tree, _boolean, _MASTERS
        try:
            configuration = decodeConfiguration(data['analysisConfig'])
        except ValueError:
            _error('analysisConfig', 'must be a valid interval/combined analysis configuration')
        for interval, settings in configuration.items():
            if interval == 'combined':
                continue
            _json_tree(settings, 'analysisConfig settings')
            for master in _MASTERS:
                _boolean(settings.get(master + '_Master'), 'analysisConfig ' + master + '_Master')
            for name, value in settings.items():
                if name.endswith('_LineActive'):
                    _boolean(value, 'analysisConfig LineActive')
        result['analysisConfig'] = configuration
    if 'analysisConfig' in data and 'outputNeuralNetworkCode' not in data:
        _error('analysisConfig', 'requires outputNeuralNetworkCode for safetensors training')
    for field in ('neuralNetworkCode', 'targetCurrencySymbol'):
        if not isinstance(data[field], str) or not data[field].strip():
            _error(field, 'must be a nonempty string')
        result[field] = data[field].strip()
    if 'controlKey' in data:
        key = data['controlKey']
        if not isinstance(key, str):
            _error('controlKey', 'must be a string')
        try:
            key.encode('utf-8')
        except UnicodeEncodeError:
            _error('controlKey', 'must be valid UTF-8')
        result['controlKey'] = key
    elif requireControlKey and 'outputNeuralNetworkCode' not in result:
        _error('controlKey', 'is required')
    elif requireControlKey:
        result['controlKey'] = ''
    target = data['targetRange']
    if not isinstance(target, (list, tuple)) or len(target) != 2:
        _error('targetRange', 'must contain start and end dates')
    result['targetRange'] = tuple(_date(value, 'targetRange.' + label)
                                  for label, value in zip(('start', 'end'), target))
    if result['targetRange'][0] >= result['targetRange'][1]:
        _error('targetRange', 'start must precede end')
    result['optimizer'] = _optimizer(data['optimizer'])
    result['lossFunction'] = _loss(data['lossFunction'])
    for field in ('nEpochs', 'batchSize'):
        if type(data[field]) is not int or data[field] <= 0:
            _error(field, 'must be a positive integer')
        result[field] = data[field]
    result['learningRate'] = _number(data['learningRate'], 'learningRate', minimum = 1e-6,
                                     maximum = 1, exclusiveMinimum = True)
    result['swingRange'] = _number(data['swingRange'], 'swingRange', minimum = 0.001, maximum = 0.05)
    return result


async def prompt(ask):
    """Ask one field at a time; never request or return a control key.

    ``ask`` is an async callable receiving one label and returning a string.
    Cancellation is handled by the caller. Validate the result before key input.
    A ``safetensors:SOURCE`` code selects a separately named safetensors output.
    """
    async def integer(label, field):
        try:
            return int(await ask(label))
        except ValueError:
            _error(field, 'must be an integer')

    async def number(label, field):
        try:
            return float(await ask(label))
        except ValueError:
            _error(field, 'must be a number')

    async def parameter(name, default, field):
        label = name + ' [' + str(default).lower() + '] (Enter for default): '
        raw = await ask(label)
        if not raw.strip():
            return default
        if type(default) is bool:
            if raw.strip().lower() not in ('true', 'false'):
                _error(field, 'must be true or false')
            return raw.strip().lower() == 'true'
        try:
            return float(raw)
        except ValueError:
            _error(field, 'must be a number')

    data = {}
    data['neuralNetworkCode'] = await ask('Existing model code (model list): ')
    if data['neuralNetworkCode'].startswith('safetensors:'):
        from research.core.cli.simulation_input import _name
        data['neuralNetworkCode'] = _name(data['neuralNetworkCode'][len('safetensors:'):], 'neuralNetworkCode')
        data['outputNeuralNetworkCode'] = _name(await ask('New output model code (must not exist): '),
                                                'outputNeuralNetworkCode')
        data['trainingDevice'] = (await ask('Training device (auto, cpu, cuda, cuda:0) [auto] (Enter for default): ')).strip() or 'auto'
        rawConfig = await ask('Analysis configuration JSON [none] (Enter for raw inputs): ')
        if rawConfig.strip():
            try:
                data['analysisConfig'] = json.loads(rawConfig)
            except (ValueError, RecursionError):
                _error('analysisConfig', 'must be a JSON interval/combined analysis configuration')
    data['targetCurrencySymbol'] = await ask('Target currency symbol (for example BTCUSDT): ')
    start = await ask('Start UTC (YYYY/MM/DD HH:MM): ')
    end = await ask('End UTC (YYYY/MM/DD HH:MM): ')
    data['targetRange'] = [start, end]
    kind = await ask('Optimizer type (SGD, Adam, RMSprop, Adagrad, AdamW): ')
    defaults = _OPTIMIZERS.get(kind)
    if defaults is None:
        _error('optimizer.type', 'unsupported type')
    params = {}
    for name, default in defaults.items():
        field = 'optimizer.params.' + name
        if name == 'betas':
            beta1 = await parameter('Optimizer beta1', default[0], field)
            beta2 = await parameter('Optimizer beta2', default[1], field)
            params[name] = (beta1, beta2)
        else:
            suffix = ' (true/false)' if type(default) is bool else ''
            params[name] = await parameter('Optimizer ' + name + suffix, default, field)
    data['optimizer'] = {'type': kind, 'params': params}
    kind = await ask('Loss type (MSE, MAE, BCE): ')
    if kind not in _LOSSES:
        _error('lossFunction.type', 'unsupported type')
    reduction = await ask('Loss reduction (mean or sum) [mean] (Enter for default): ')
    data['lossFunction'] = {'type': kind, 'params': {'reduction': reduction.strip() or 'mean'}}
    data['nEpochs'] = await integer('Epoch count (positive integer): ', 'nEpochs')
    data['batchSize'] = await integer('Batch size (positive integer): ', 'batchSize')
    data['learningRate'] = await number('Learning rate (>0.000001, <=1): ', 'learningRate')
    data['swingRange'] = await number('Swing range (0.001 to 0.05; 0.01 means 1%): ', 'swingRange')
    rawPrecision = await ask('Training precision (FP16, FP32) [FP32] (Enter for default): ')
    data['trainingPrecision'] = resolve_training_precision(rawPrecision.strip() or 32)
    return data
