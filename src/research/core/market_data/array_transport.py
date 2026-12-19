"""Compact pickle representation for the Research-only dense market response."""
import numpy as np


def _restore(start, step, count, core, source):
    timestamps = np.arange(count, dtype = np.int64) * step + start
    values = np.empty((count, core.shape[1] + 4), dtype = np.float64)
    values[:, 0] = timestamps
    values[:, 1] = timestamps + step - 1
    values[:, 2:-2] = core
    values[:, -2] = True
    values[:, -1] = source
    return MarketArrays(format = 'research-market-arrays-v1', timestamps = timestamps, values = values)


class MarketArrays(dict):
    """Keep the consumer schema unchanged; omit verified redundant IPC columns."""
    def __reduce__(self):
        timestamps, values = self['timestamps'], self['values']
        count = len(timestamps)
        if (set(self) != {'format', 'timestamps', 'values'} or
                self['format'] != 'research-market-arrays-v1' or
                timestamps.dtype != np.int64 or timestamps.ndim != 1 or not count or
                values.dtype != np.float64 or values.ndim != 2 or
                values.shape[0] != count or values.shape[1] < 4):
            return dict, (dict(self),)
        start = int(timestamps[0])
        step = int(timestamps[1]) - start if count > 1 else 60
        # Check integer bounds before NumPy arithmetic to exclude overflow.
        end = start + (count - 1) * step
        limits = np.iinfo(np.int64)
        if (step <= 0 or step > limits.max or start < limits.min or end > limits.max - step + 1 or
                not np.all(np.diff(timestamps) == step) or
                not np.array_equal(values[:, 0], timestamps) or
                not np.array_equal(values[:, 1], timestamps + step - 1) or
                np.any((values[:, :2] == 0) & np.signbit(values[:, :2])) or
                not np.all(values[:, -2] == 1)):
            return dict, (dict(self),)
        source = values[:, -1]
        # Preserve unusual/nonintegral sources, including the sign of zero.
        if (np.all(np.isfinite(source)) and np.all(source == np.trunc(source)) and
                not np.any((source == 0) & np.signbit(source))):
            low, high = int(source.min()), int(source.max())
            for dtype in (np.uint8, np.int8, np.uint16, np.int16,
                          np.uint32, np.int32, np.uint64, np.int64):
                bounds = np.iinfo(dtype)
                if bounds.min <= low and high <= bounds.max:
                    source = source.astype(dtype)
                    break
        # NumPy pickles these views as packed values; do not materialize another
        # full matrix merely to make the outgoing slices contiguous.
        return _restore, (start, step, count, values[:, 2:-2], source)
