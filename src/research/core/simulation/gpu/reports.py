"""CUDA reporting with conversion into the existing saved result schema.

No fills are replayed and no account or strategy decisions execute on the CPU.
Only the compact computed reports and actual fills cross the device boundary.
"""
import ctypes
import math
from pathlib import Path

from .runtime import compile_kernel


_COUNTS = ('nTrades', 'nTrades_buy', 'nTrades_sell', 'nTrades_entry', 'nTrades_clear',
           'nTrades_exit', 'nTrades_fslImmed', 'nTrades_fslClose', 'nTrades_liquidation',
           'nTrades_forceClear', 'nTrades_unknown', 'nTrades_gain', 'nTrades_loss')
_SUMMARY_COUNTS = ('nTradeDays', 'nTrades_total', 'nTrades_buy', 'nTrades_sell', 'nTrades_entry',
    'nTrades_clear', 'nTrades_exit', 'nTrades_fslImmed', 'nTrades_fslClose',
    'nTrades_liquidation', 'nTrades_gain', 'nTrades_loss')
_SUMMARY_VALUES = ('gains', 'losses', 'tradingFee', 'walletBalance_initial', 'walletBalance_min',
    'walletBalance_max', 'walletBalance_final', 'wbta_growthRate', 'wbta_volatility', 'wbta_KLINTERVAL_S')
_LOGIC = ('ENTRY', 'EXIT', 'CLEAR', 'FSLIMMED', 'FSLCLOSE', 'LIQUIDATION')
_REASONS = ('baseline', 'duplicate_or_out_of_order_minute', 'below_threshold', 'open_order_pending',
            'opposite_threshold', 'position_held', 'positive_threshold', 'negative_threshold')
_TRACKER_DECODERS = {}


def register_tracker_decoder(name, decoder):
    """Trusted GPU plugins may register a pure snapshot-to-dictionary decoder.

    decoder(state, metadata, timestamp) returns the strategy tracker fields to
    merge with slExited/teff_model. No executable decoder is accepted from JSON.
    """
    if not isinstance(name, str) or not name or not callable(decoder):
        raise ValueError('A named callable tracker decoder is required.')
    _TRACKER_DECODERS[name] = decoder


def _optional(value):
    return None if math.isnan(value) else value


def _tracker(event, state, metadata, timestamps, configuration, timestamp_origin = None):
    sl = None
    if event[15] != 0:
        index = int(event[16])
        sl = ('LONG' if event[15] > 0 else 'SHORT', timestamps[index] if timestamp_origin is None else timestamp_origin + index * 60)
    tracker = {'slExited': sl, 'teff_model': {}}
    strategy = configuration.get('strategyType', 'tef')
    name = configuration.get('teff_functionType') if strategy == 'tef' else strategy
    if name in _TRACKER_DECODERS:
        decoded = _TRACKER_DECODERS[name](state, metadata, timestamps[int(event[1]) - 1])
        if not isinstance(decoded, dict):
            raise TypeError('Tracker decoder must return a dictionary.')
        tracker.update(decoded)
        return tracker
    if strategy == 'tef':
        name = configuration.get('teff_functionType')
        if name == 'PATHFINDER':
            if len(state) < 16 or metadata is None:
                raise ValueError('PATHFINDER reporting requires model and MODE snapshots.')
            tracker['teff_model'] = {'tefVal_prev': state[0],
                'tefDir_prev': 'LONG' if state[1] > 0 else 'SHORT',
                'MODE': int(metadata[0]), 'LASTDIR': int(state[2]),
                'MST_last': state[3] if state[4] else None,
                'STS_last': state[5] if state[6] else None,
                'AVGENTRY': state[14] if state[14] else None,
                'CYC_ACTIVE': bool(state[7]), 'CYC_SIDE': int(state[8]),
                'CYC_PEAK': state[9], 'CYC_BASE': state[10], 'CYC_MAX': state[11],
                'NBUY': int(state[12]), 'NSELL': int(state[13])}
        elif name not in (None, 'target', 'sma'):
            raise ValueError('No GPU tracker decoder is registered for ' + str(name))
    elif strategy == 'example_momentum':
        if len(state) < 2 or metadata is None:
            raise ValueError('Momentum reporting requires decision tracker snapshots.')
        decisionTimestamp = timestamps[int(event[1]) - 1]
        tracker['strategyState'] = {strategy: {'previousClose': state[0],
            'previousTimestamp': float(decisionTimestamp), 'lastDecisionTimestamp': float(decisionTimestamp),
            'lastChange': _optional(metadata[0]),
            'lastSignal': {0: None, 1: 'LONG', -1: 'SHORT', 2: 'CLEAR'}[int(metadata[2])],
            'lastReason': _REASONS[int(metadata[1])]}}
    elif strategy not in ('target', 'sma'):
        raise ValueError('No GPU tracker decoder is registered for ' + str(strategy))
    return tracker


def build_reports(result, timestamps, *, symbols, quote, initial_balance, quote_precision,
                  simulation_end, configurations = None, continuation = None, start_bar = 0,
                  timestamp_origin = None, _device_timestamps = None,
                  _host_trace_batch_bytes = 8*1024*1024):
    """Compute FP64 reports on CUDA, then format existing Python result records.

    Requires one account's event trace [T,S,P,17], account_history [T,4],
    optional shared event_states [T,S,K] and event_tracker [T,S,3].
    configurations maps each symbol to its existing trade configuration.
    """
    import torch
    if type(_host_trace_batch_bytes) is not int or _host_trace_batch_bytes<1:
        raise ValueError('Host trace batch budget must be a positive integer')
    events = result.events
    history = result.account_history
    if not isinstance(events, torch.Tensor) or events.device.type != 'cuda' or events.dtype != torch.float64:
        raise ValueError('GPU reports require an FP64 CUDA event trace.')
    if events.ndim != 4 or events.shape[1] != len(symbols) or not 1 <= events.shape[2] <= 34 or events.shape[3] < 17:
        raise ValueError('GPU event trace must have shape [bars,symbols,1..34,>=17].')
    if not isinstance(history, torch.Tensor) or history.dtype != torch.float64 or history.device != events.device:
        raise ValueError('GPU reports require FP64 account history on the event device.')
    bars = len(timestamps)
    if not bars or events.shape[0] != bars or history.shape != (bars, 4):
        raise ValueError('Account history, timestamps and events must align.')
    if type(quote_precision) is not int or not 0 <= quote_precision <= 12:
        raise ValueError('Invalid quote precision.')
    timestamps = tuple(timestamps)
    if any(type(value) is not int or not 0 <= value < 2**63 for value in timestamps):
        raise ValueError('Report timestamps must be nonnegative int64 seconds.')
    if any(current <= previous for previous, current in zip(timestamps, timestamps[1:])):
        raise ValueError('Report timestamps must be strictly increasing.')
    if _device_timestamps is None:
        deviceTimes = torch.tensor(timestamps, dtype = torch.int64, device = events.device)
    else:
        # Private replay fast path: this is the same immutable timestamp buffer
        # just supplied to the engine from the validated host tuple above.
        if (not isinstance(_device_timestamps, torch.Tensor) or _device_timestamps.device != events.device or
                _device_timestamps.dtype != torch.int64 or _device_timestamps.shape != (bars,) or
                not _device_timestamps.is_contiguous()):
            raise ValueError('Replay report timestamp buffer must be contiguous CUDA int64 [bars]')
        deviceTimes = _device_timestamps
    # This is output-capacity arithmetic, never account/report calculation.
    # Each observed UTC hour can create at most one report; gaps cannot exceed
    # the number of input bars. Python integers avoid timestamp subtraction overflow.
    reportCapacity = (1 if continuation is not None else 0) + min(bars, int(timestamps[-1]) // 3600 - int(timestamps[0]) // 3600 + 1)
    if reportCapacity < 1:
        raise ValueError('Report timestamps must be ordered.')
    computed = torch.empty((reportCapacity, 30), dtype = torch.float64, device = events.device)
    summary = torch.empty(22, dtype = torch.float64, device = events.device)
    count = torch.empty(1, dtype = torch.int64, device = events.device)
    if start_bar not in (0, 1) or start_bar >= bars:
        raise ValueError('Invalid report overlap length.')
    carry = continuation['values'] if continuation is not None else torch.empty(75, dtype=torch.float64, device=events.device)
    carryTimes = continuation['times'] if continuation is not None else torch.empty(3, dtype=torch.int64, device=events.device)
    kernel = compile_kernel(Path(__file__).with_suffix('.cu').read_text(encoding = 'utf-8'),
                            'theta_reports', device = events.device)
    kernel(1, 128 if bars >= 256 else 1, (events.contiguous(), history.contiguous(), deviceTimes, computed, summary, count,
        ctypes.c_int(bars), ctypes.c_int(len(symbols)), ctypes.c_int(events.shape[2]), ctypes.c_int(events.shape[3]),
        ctypes.c_double(initial_balance), ctypes.c_double(10.0 ** quote_precision), ctypes.c_longlong(simulation_end),
        carry, carryTimes, ctypes.c_int(continuation is not None), ctypes.c_int(start_bar)))
    # Resolve sparse valid slots once, preserving chronological symbol/phase
    # order for both reports and tracker snapshots.
    indices = torch.nonzero(events[..., 0], as_tuple = True)
    states = getattr(result, 'event_states', None)
    trackers = getattr(result, 'event_tracker', None)
    for name, tensor in (('event_states', states), ('event_tracker', trackers)):
        if tensor is None:
            continue
        if (not isinstance(tensor, torch.Tensor) or tensor.device != events.device or
                tensor.dtype != torch.float64 or tensor.ndim not in (3, 4) or
                tensor.shape[:2] != events.shape[:2] or
                (tensor.ndim == 4 and tensor.shape[2] != events.shape[2])):
            raise ValueError('GPU ' + name + ' must align with the event trace.')
    if trackers is not None and trackers.shape[-1] != 3:
        raise ValueError('GPU event_tracker must contain three metadata fields.')
    eventColumns = events.shape[-1]
    stateColumns = states.shape[-1] if states is not None else 0
    trackerColumns = trackers.shape[-1] if trackers is not None else 0
    # Reports/invariants are small. Decode sparse traces in bounded transfers
    # so the complete FP64 host trace never coexists with all Python logs.
    # No account arithmetic or selected value changes at this boundary.
    header = computed.numel() + summary.numel() + 4
    trades = len(indices[0])
    freeBytes, _ = torch.cuda.mem_get_info(events.device)
    def copy_outputs(outputs,values):
        if values*16<=freeBytes*.8:
            return torch.cat(tuple(outputs)).cpu()
        packed=torch.empty(values,dtype=torch.float64,device='cpu')
        offset=0
        for tensor in outputs:
            packed[offset:offset+tensor.numel()].copy_(tensor)
            offset+=tensor.numel()
        return packed
    def header_outputs():
        yield computed.reshape(-1)
        yield summary
        yield count.to(dtype = torch.float64)
        yield result.field('trade_count')[0:1]
        yield result.field('wallet_balance')[0:1]
        yield history[-1, 0:1]
    packed=copy_outputs(header_outputs(),header)
    reportCount, expectedTrades, finalWallet, historyWallet = packed[header - 4:header].tolist()
    expectedTrades = int(expectedTrades)
    periodic = {}
    for row in packed[:int(reportCount) * 30].reshape(-1, 30).tolist():
        record = {name: int(value) for name, value in zip(_COUNTS, row[1:14])}
        for index, field in enumerate(('walletBalance', 'marginBalance', 'commitmentRate', 'riskLevel')):
            for suffix, value in zip(('open', 'min', 'max', 'close'), row[14 + index*4:18 + index*4]):
                record[field + '_' + suffix] = value
        record['_intervalID'] = 5
        periodic[int(row[0])] = {quote: record}
    values = packed[computed.numel():computed.numel() + 22].tolist()
    total = {name: int(value) for name, value in zip(_SUMMARY_COUNTS, values[:12])}
    assetSummary = dict(total)
    assetSummary.update({name: _optional(value) for name, value in zip(_SUMMARY_VALUES, values[12:])})
    assetSummary['wbta_KLINTERVAL_S'] = int(assetSummary['wbta_KLINTERVAL_S'])
    previousTrades = continuation.get('trade_count', 0) if continuation is not None else 0
    if trades != expectedTrades - previousTrades or total['nTrades_total'] != expectedTrades:
        raise RuntimeError('GPU report trade count does not match engine result.')
    if historyWallet != finalWallet:
        raise RuntimeError('GPU report final wallet does not match engine result.')
    if assetSummary['walletBalance_final'] != finalWallet:
        raise RuntimeError('GPU summary final wallet does not match engine result.')
    logs = []
    configurations = configurations or {}
    columns=eventColumns+stateColumns+trackerColumns
    batchRows=max(1,min(8192,_host_trace_batch_bytes//(columns*8)))
    for begin in range(0,trades,batchRows):
        selected=tuple(index[begin:begin+batchRows] for index in indices)
        rows=len(selected[0])
        def trace_outputs():
            yield events[selected].reshape(-1)
            if states is not None:
                yield states[selected[:2] if states.ndim==3 else selected].reshape(-1)
            if trackers is not None:
                yield trackers[selected[:2] if trackers.ndim==3 else selected].reshape(-1)
        trace=copy_outputs(trace_outputs(),rows*columns)
        offset=rows*eventColumns
        eventRows=trace[:offset].reshape(rows,eventColumns)
        end=offset+rows*stateColumns
        stateRows=trace[offset:end].reshape(rows,stateColumns) if states is not None else None
        trackerRows=trace[end:].reshape(rows,trackerColumns) if trackers is not None else None
        # Keep the existing small Python-object batch independently of the
        # transfer batch, so small traces cannot gain a large float-list peak.
        for local in range(0,rows,1024):
            eventBatch=eventRows[local:local+1024].tolist()
            stateBatch=stateRows[local:local+1024].tolist() if states is not None else [[] for _ in eventBatch]
            trackerBatch=trackerRows[local:local+1024].tolist() if trackers is not None else [None for _ in eventBatch]
            for event, state, metadata in zip(eventBatch, stateBatch, trackerBatch):
                symbol = symbols[int(event[2])]
                logs.append({'timestamp': timestamps[int(event[1])], 'positionSymbol': symbol,
                    'logicSource': _LOGIC[int(event[9])], 'side': 'BUY' if event[4] > 0 else 'SELL',
                    'quantity': event[6], 'price': event[5], 'profit': event[10], 'tradingFee': event[11],
                    'totalQuantity': event[12], 'entryPrice': _optional(event[13]), 'walletBalance': event[14],
                    'tradeControlTracker': _tracker(event, state, metadata, timestamps, configurations.get(symbol, {}), timestamp_origin)})
            del eventBatch,stateBatch,trackerBatch
        del trace,eventRows,stateRows,trackerRows
    return {'continuation': {'values': carry, 'times': carryTimes, 'trade_count': expectedTrades}, 'tradeLogs': logs, 'periodicReports': periodic,
            'simulationSummary': {'total': total, quote: assetSummary}}
