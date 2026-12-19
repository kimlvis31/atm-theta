"""Read-only Research market IPC adapter for CUDA jobs."""
import threading
import time

def validate_market(data):
    source = data.get('data', {})
    if set(source) != {'market'} or not isinstance(source['market'], dict):
        raise ValueError('data requires only market settings')
    market = source['market']
    if set(market) - {'simulationRange', 'timeoutSeconds', 'analysisSettings'}:
        raise ValueError('Unknown market settings')
    from .simulation_input import _range
    span = list(_range(market.get('simulationRange'), 'data.market.simulationRange'))
    if any((v % 60 for v in span)):
        raise ValueError('simulationRange requires UTC minute seconds with exclusive end')
    timeout = market.get('timeoutSeconds', 60)
    if type(timeout) not in (int, float) or not 0 < timeout <= 600:
        raise ValueError('timeoutSeconds must be positive and <=600')
    if (span[1] - span[0]) // 60 + 1 > data.get('memoryLimitMiB', 1024) * 1024 * 1024 // 4096 // len(data['symbols']):
        raise ValueError('Market range exceeds conservative host/device memory budget')
    if data['strategy'] == 'PATHFINDER' and (not isinstance(market.get('analysisSettings'), dict)):
        raise ValueError('PATHFINDER requires explicit analysisSettings keyed by interval')
    return dict(market, simulationRange=span)

def fetch_rows(ipc, symbol, target, span, timeout, should_stop=None):
    """Console MAIN polling dispatches this callback; worker only waits."""
    ready = threading.Event()
    box = []

    def receive(responder, requestID, functionResult):
        if responder == 'DATAMANAGER':
            box.append(functionResult)
            ready.set()
    request = ipc.sendFAR(targetProcess='DATAMANAGER', functionID='fetchMarketData', functionParams={'symbol': symbol, 'target': target, 'fetchRange': span}, farrHandler=receive, farrHandlerThread=0)
    if request is None:
        raise RuntimeError('Research market request could not be dispatched')
    deadline = time.monotonic() + timeout
    try:
        while not ready.wait(0.05):
            if should_stop is not None and should_stop():
                from ..optimization.parameter_optimizer import OptimizationCancelled
                raise OptimizationCancelled()
            if ready.is_set():
                break
            if time.monotonic() >= deadline:
                raise TimeoutError('Research market request timed out')
        response = box[0]
        if not isinstance(response, dict) or response.get('result') != 'SDF':
            raise ValueError('Research market fetch failed: ' + str(response.get('result') if isinstance(response, dict) else 'invalid response'))
        rows = response.get('data')
        expected = list(range(span[0], span[1] + 1, 60))
        if not isinstance(rows, (list, tuple)) or len(rows) != len(expected) or [row[0] for row in rows] != expected:
            raise ValueError('Market response must cover every requested minute exactly')
        return {row[0]: row for row in rows}
    finally:
        if not ready.is_set():
            ipc.cancelFAR(request)

def load_market(job, ipc, should_stop=None):
    import torch
    from ..simulation.gpu.strategy_registry import load_registry, bind_analysis_features, FeatureSpec
    from ..simulation.gpu.pipeline import build_analysis
    from ..simulation.gpu.precision import get_precision
    from ..simulation.gpu.analysis import _REQUIRED
    data = job['input']
    market = validate_market(data)
    if ipc is None:
        raise ValueError('Market jobs require the Research console IPC adapter')
    spec = load_registry(job['project']).resolve(data['strategy'])
    features = spec.features
    if data['strategy'] != 'sma' and any((f.source == 'external' for f in features)):
        raise ValueError('Strategy requires external features unavailable from market data')
    if any((feature.source == 'indicator' for feature in features)):
        if not isinstance(market.get('analysisSettings'), dict):
            raise ValueError('Indicator strategies require explicit market analysisSettings')
        from common.market_analysis import analyzers
        settings = {}
        for interval, configuration in market['analysisSettings'].items():
            if any((key.startswith('NI_') or key.endswith('_Master') for key in configuration)):
                parameters, invalid = analyzers.constructCurrencyAnalysisParamsFromCurrencyAnalysisConfiguration(configuration)
                if invalid:
                    raise ValueError('Invalid market analysisSettings interval ' + str(interval))
                settings[int(interval)] = parameters
            else:
                settings[int(interval)] = configuration
        features = bind_analysis_features(features, settings)
    targets = {'kline'}
    for feature in features:
        if feature.source == 'indicator':
            targets.update(_REQUIRED.get(feature.analysis, ('kline',)))
        elif feature.source in ('depth', 'metric', 'aggTrade'):
            targets.add(feature.source)
    raw = {}
    precisions = {}
    for symbol, config in zip(data['symbols'], job['configs']):
        raw[symbol] = {}
        start, end = market['simulationRange']
        for target in sorted(targets):
            rows = {}
            for first in range(start, end, 1440 * 60):
                rows.update(fetch_rows(ipc, symbol, target, [first, min(end, first + 1440 * 60) - 60], market.get('timeoutSeconds', 60), should_stop))
            raw[symbol][target] = rows
        precisions[symbol] = {'price': config.price_precision, 'quantity': config.quantity_precision, 'quote': config.quote_precision}
    limit = data.get('memoryLimitMiB', 1024) * 1024 * 1024
    result = build_analysis(raw, precisions, (FeatureSpec('timestamp', 0, 'timestamp', 0, closed=False),) if data['strategy'] == 'sma' else features, precision=get_precision(), max_bytes=limit)
    builder = None
    if data['strategy'] == 'sma':
        symbols = tuple(raw)
        tables = torch.stack([torch.tensor([row[:11] for row in raw[symbol]['kline'].values()], device='cuda', dtype=result.prices.dtype) for symbol in symbols])
        builder = build_sma_analysis(tables, result.prices, job['configs'], symbols, limit)
    return (result.prices, None if builder is not None else result.features, builder, spec.build(job['project']))

def build_sma_analysis(raw, prices, configs, symbols, memory_limit):
    import torch
    from ..simulation.gpu.analysis import AnalysisCache
    from ..simulation.gpu.precision import get_precision
    symbols = tuple(symbols)
    caches = [AnalysisCache({0: {'kline': raw[index]}}, {'price': config.price_precision, 'quantity': config.quantity_precision, 'quote': config.quote_precision}, precision=get_precision(), max_bytes=min(128 * 1024 * 1024, memory_limit // 4 // len(symbols))) for index, config in enumerate(configs)]

    def build(parameters, *, should_stop=None):
        columns = []
        for index, symbol in enumerate(symbols):
            if should_stop is not None and should_stop():
                from ..optimization.parameter_optimizer import OptimizationCancelled
                raise OptimizationCancelled()
            values = parameters[symbol]
            if set(values) != {'nSamples'} or int(values['nSamples']) != values['nSamples'] or values['nSamples'] < 2:
                raise ValueError('SMA requires integer nSamples >=2')
            sma = caches[index].get(0, 'SMA', {'nSamples': int(values['nSamples'])})['SMA']
            columns.append(torch.stack((torch.where(prices[index, :, 3] >= sma, 1.0, -1.0), torch.isfinite(sma).to(prices.dtype)), dim=-1))
        return torch.stack(columns)
    return build
