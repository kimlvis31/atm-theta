"""Dense Research-only market transport, with a lazy legacy mapping view."""
from collections.abc import Mapping
import numpy


FORMAT = 'research-market-arrays-v1'
WIDTHS = {'kline': 13, 'depth': 16, 'aggTrade': 10, 'metric': 7}


class DenseMarketTable(Mapping):
    """Keep the transport matrix intact; materialize a Python row only on demand."""
    def __init__(self, timestamps, rows, timestamp_array=None):
        self.timestamps = timestamps
        self.timestamp_array = numpy.asarray(timestamps, dtype=numpy.int64) if timestamp_array is None else timestamp_array
        self.rows = rows

    def __len__(self):
        return len(self.timestamps)

    def __iter__(self):
        return iter(self.timestamps)

    def __getitem__(self, timestamp):
        from bisect import bisect_left
        index = bisect_left(self.timestamps, timestamp)
        if index == len(self.timestamps) or self.timestamps[index] != timestamp:
            raise KeyError(timestamp)
        row = self.rows[index]
        return (int(row[0]), int(row[1])) + tuple(None if numpy.isnan(value) else float(value)
            for value in row[2:-2]) + (bool(row[-2]), int(row[-1]))

    def has_real_source(self, begin):
        from common import constants
        source = self.rows[begin:, -1]
        return bool(numpy.any((source != constants.FORMATTEDDATATYPE_EMPTY) &
                              (source != constants.FORMATTEDDATATYPE_DUMMY)))


def array_payload(rows, target):
    """Compatibility boundary for in-memory transports still supplying tuples."""
    latest = {row[0]: row for row in rows}
    timestamps = numpy.asarray(sorted(latest), dtype=numpy.int64)
    values = numpy.asarray([latest[int(stamp)] for stamp in timestamps], dtype=numpy.float64)
    return {'format': FORMAT, 'timestamps': timestamps,
            'values': values.reshape((-1, WIDTHS[target]))}


def _validate_payload(payload, target):
    if not isinstance(payload, dict):
        payload = array_payload(payload, target)
    if payload.get('format') != FORMAT:
        raise ValueError('Invalid Research market array format')
    timestamps, rows = payload['timestamps'], payload['values']
    if (not isinstance(timestamps, numpy.ndarray) or timestamps.dtype != numpy.int64 or timestamps.ndim != 1 or
            not isinstance(rows, numpy.ndarray) or rows.dtype != numpy.float64 or
            rows.shape != (len(timestamps), WIDTHS[target]) or not rows.flags.c_contiguous or
            not timestamps.flags.c_contiguous):
        raise ValueError('Research market arrays require contiguous int64 timestamps and FP64 rows')
    if len(timestamps) and (numpy.any(timestamps < 0) or numpy.any(timestamps[1:] <= timestamps[:-1]) or
                           not numpy.array_equal(rows[:, 0], timestamps)):
        raise ValueError('Research market array timestamps must be ordered unique row openings')
    return timestamps, rows


def build_dense_raw(positions, begin, end, payloads, legacy_raw=None):
    """Reuse complete matrices; fill only sparse queried ranges and GR gaps."""
    from common import constants
    step = constants.KLINE_INTERVAL_SECs[constants.KLINTERVAL]
    canonical = numpy.arange(begin, end + 1, step, dtype=numpy.int64)
    shared_timestamps = tuple(map(int, canonical))
    result = {}
    for symbol, position in positions.items():
        result[symbol] = {}
        generation = position['GR']
        for target, width in WIDTHS.items():
            fragments = list(payloads.get(symbol, {}).get(target, ()))
            old = (legacy_raw or {}).get(symbol, {}).get(target, {})
            if old:
                fragments.insert(0, array_payload(old.values(), target))
            arrays = [_validate_payload(fragment, target) for fragment in fragments]
            if len(arrays) == 1 and numpy.array_equal(arrays[0][0], canonical):
                result[symbol][target] = DenseMarketTable(shared_timestamps, arrays[0][1], canonical)
                continue
            rows = numpy.empty((len(canonical), width), dtype=numpy.float64)
            rows[:] = numpy.asarray((numpy.nan, numpy.nan) + constants.DUMMYFRAMES[target], dtype=numpy.float64)
            rows[:, 0], rows[:, 1] = canonical, canonical + step - 1
            present = numpy.zeros(len(canonical), dtype=numpy.bool_) if generation is None else (
                (canonical >= generation[0]) & (canonical <= generation[1]))
            for timestamps, values in arrays:
                indices = (timestamps - begin) // step
                if (numpy.any((timestamps - begin) % step) or numpy.any(indices < 0) or
                        numpy.any(indices >= len(canonical))):
                    raise ValueError('Research market arrays must lie within their canonical fetch group')
                rows[indices] = values
                present[indices] = True
            if bool(present.all()):
                timestamps, keys = shared_timestamps, canonical
            else:
                keys = canonical[present]
                timestamps, rows = tuple(map(int, keys)), rows[present]
            result[symbol][target] = DenseMarketTable(timestamps, rows, keys)
    return result
