"""CPU/CUDA account observations after a bar's fills and account updates.

Rows precede the strategy decision for their timestamp. Consumers own retention;
neither the simulation nor the CUDA decoder accumulates a second full history.
"""
from dataclasses import dataclass
from itertools import islice, zip_longest
import math
import sys


@dataclass(frozen=True)
class SimulationState:
    timestamp: int
    trade_count: int
    positions: tuple
    wallet_balances: tuple


def iter_gpu_states(trace, timestamps, symbols, quote, *, start_bar=0):
    """Decode the public FP64 [bars,symbols+2] trace in bounded transfers.

    Column order remains cumulative fills, quantities in symbol order, wallet.
    The initial row is the first bar's state before any decision; subsequent
    rows contain fills from the preceding decision. A continued window repeats
    its first bar; pass start_bar=1 when that row was already delivered.
    """
    import torch
    symbols = tuple(symbols)
    if (not isinstance(trace, torch.Tensor) or trace.device.type != 'cuda' or
            trace.dtype != torch.float64 or trace.ndim != 2 or
            trace.shape != (len(timestamps), len(symbols)+2) or not trace.is_contiguous()):
        raise ValueError('State trace requires contiguous CUDA float64 [bars,symbols+2]')
    if (not symbols or len(set(symbols)) != len(symbols) or
            any(not isinstance(symbol, str) or not symbol for symbol in symbols) or
            not isinstance(quote, str) or not quote):
        raise ValueError('State diagnostics require unique symbol names and a quote asset')
    if type(start_bar) is not int or start_bar not in (0, 1) or start_bar >= len(timestamps):
        raise ValueError('Invalid state diagnostic overlap length')
    if any(type(stamp) is not int or not 0 <= stamp < 2**63 for stamp in timestamps):
        raise ValueError('State timestamps require nonnegative int64 UTC seconds')
    if any(current <= previous for previous, current in zip(timestamps, islice(timestamps, 1, None))):
        raise ValueError('State timestamps must be strictly increasing')
    # Bound both the FP64 host tensor and Python float conversion independently
    # of history length. Existing market/report chunking remains unchanged.
    batch_rows = max(1, min(8192, (1024*1024)//((len(symbols)+2)*8)))
    for begin in range(start_bar, len(timestamps), batch_rows):
        host = trace[begin:begin+batch_rows].detach().cpu()
        for offset in range(len(host)):
            values = host[offset].tolist()
            yield SimulationState(timestamps[begin+offset], int(values[0]),
                tuple(zip(symbols, values[1:-1])), ((quote, values[-1]),))
        del host


def first_state_mismatch(expected, observed, *, rel_tol=0.0, abs_tol=0.0):
    """Return the earliest differing row/field, or None for matching streams.

    Exact comparison is the default. Tolerances apply only to quantities and
    balances; timestamps, fill counts, symbol names and quote names stay exact.
    Missing rows and differing timelines are reported instead of interpolated.
    Each input is consumed only until its first mismatch.
    """
    if (not math.isfinite(rel_tol) or not math.isfinite(abs_tol) or
            rel_tol < 0 or abs_tol < 0):
        raise ValueError('State comparison tolerances must be finite and nonnegative')
    missing = object()
    for index, (left, right) in enumerate(zip_longest(expected, observed, fillvalue=missing)):
        if left is missing or right is missing:
            row = right if left is missing else left
            return dict(index=index, timestamp=row.timestamp, field='row',
                        expected=None if left is missing else left,
                        observed=None if right is missing else right)
        for field in ('timestamp', 'trade_count', 'positions', 'wallet_balances'):
            before, after = getattr(left, field), getattr(right, field)
            if field in ('positions', 'wallet_balances'):
                before, after = dict(before), dict(after)
                equal = before.keys() == after.keys()
                if equal:
                    for name, value in before.items():
                        if not math.isclose(value, after[name], rel_tol=rel_tol, abs_tol=abs_tol):
                            return dict(index=index, timestamp=left.timestamp, field=field+'.'+name,
                                        expected=value, observed=after[name])
            else:
                equal = before == after
            if not equal:
                return dict(index=index, timestamp=left.timestamp, field=field,
                            expected=before, observed=after)
    return None


class Simulation:
    def setStateDiagnostics(self, consumer):
        """Attach consumer(SimulationState) before start; None disables it.

        Both devices report after fills/account updates and before the next
        strategy decision. CUDA delivery follows each ordinary replay chunk.
        Consumers can stream rows to storage or comparison without retaining
        them. Observation failures disable further delivery, are reported to
        stderr, and remain available through getStateDiagnosticsStatus().
        """
        if consumer is not None and not callable(consumer):
            raise TypeError('State diagnostic consumer must be callable or None')
        if getattr(self, '_Simulation__status', 'QUEUED') != 'QUEUED':
            raise RuntimeError('Attach state diagnostics before starting the simulation')
        self.__stateDiagnosticConsumer = consumer
        self.__stateDiagnosticRows = 0
        self.__stateDiagnosticError = None

    def getStateDiagnosticsStatus(self):
        """Return delivery coverage and an explicit failure, without account data."""
        error = getattr(self, '_Simulation__stateDiagnosticError', None)
        return dict(active=getattr(self, '_Simulation__stateDiagnosticConsumer', None) is not None,
                    delivered_rows=getattr(self, '_Simulation__stateDiagnosticRows', 0),
                    error=dict(error) if error is not None else None)

    def __failStateDiagnostics(self, error, timestamp=None):
        self.__stateDiagnosticConsumer = None
        self.__stateDiagnosticError = dict(type=type(error).__name__, message=str(error), timestamp=timestamp)
        try:
            print('[SIMULATION STATE DIAGNOSTICS] Observation stopped: '+type(error).__name__+
                  ': '+str(error)+'. Simulation execution continues; state history is incomplete.',
                  file=sys.stderr, flush=True)
        except Exception:
            # The status API still reports the failure when stderr is closed.
            pass

    def __deliverState(self, row):
        consumer = getattr(self, '_Simulation__stateDiagnosticConsumer', None)
        if consumer is not None:
            consumer(row)
            self.__stateDiagnosticRows = getattr(self, '_Simulation__stateDiagnosticRows', 0)+1

    def __recordCPUState(self, timestamp):
        if getattr(self, '_Simulation__stateDiagnosticConsumer', None) is None:
            return
        try:
            self.__deliverState(SimulationState(int(timestamp), len(self.__tradeLogs),
                tuple((symbol, position['quantity']) for symbol, position in self.__positions.items()),
                tuple((quote, asset['walletBalance']) for quote, asset in self.__assets.items())))
        except Exception as error:
            self.__failStateDiagnostics(error, int(timestamp))

    def __recordGPUStates(self, replay, start_bar):
        consumer = getattr(self, '_Simulation__stateDiagnosticConsumer', None)
        if consumer is not None:
            timestamp = None
            try:
                for row in iter_gpu_states(replay['state_trace'], replay['timestamps'],
                        replay['symbols'], replay['quote'], start_bar=start_bar):
                    timestamp = row.timestamp
                    self.__deliverState(row)
            except Exception as error:
                self.__failStateDiagnostics(error, timestamp)
