"""CUDA-only volume profile metadata, smoothing and boundary selection."""
import ctypes
import math
from pathlib import Path

import torch

from .runtime import compile_kernel
from .plugins import effective_analysis_precision


def _profile_tiles(layouts, previous_bins, previous_height, capacity, samples, tile_bars):
    """Bound chronological producer work using already computed metadata.

    A stable grid copies/decays each bin; only a changed grid redistributes the
    preceding profile. Retain the initialization bound even when a missing
    warmup window prevents the predicted first profile from being committed.
    Independent smoothing/peak rows run in the separate finish kernel.
    """
    begin,work = 0,0
    for index,(division,count,_) in enumerate(layouts):
        bins = int(count)
        redistribution = previous_bins if previous_bins and bins and (
            previous_bins != bins or previous_height != division) else 0
        required = capacity*(max(samples,85)+redistribution)
        if index>begin and (index-begin>=tile_bars or work+required>8000000):
            yield begin,index
            begin,work = index,0
        work += required
        if bins:
            previous_bins,previous_height = bins,division
        else:
            previous_bins = 0
    if begin<len(layouts):
        yield begin,len(layouts)




def _source(precision):
    precision = effective_analysis_precision('IVP', precision)
    from .analysis import _HEADER
    from .precision import strategy_precision_source
    path = Path(__file__).resolve().parents[5] / 'sys/data/common/market-analysis/interpreted_volume_profile/analysis.cu'
    # Prices and allocation metadata always retain the exchange's FP64 grid.
    # FP16 uses half coefficients with FP32 volume accumulation: raw traded
    # volume routinely exceeds half's 65504 maximum.
    prefix = 'typedef double real;\n#define IVP_PRECISION %d\n' % precision
    if precision == 16:
        prefix += strategy_precision_source(16)
    return prefix + _HEADER + path.read_text(encoding = 'utf-8')


def compute_ivp(klines, precisions, params, *, max_profile_bytes, max_output_bytes, precision = 64):
    precision = effective_analysis_precision('IVP', precision)
    if precision == 16:
        from .precision import require_precision
        require_precision('simulation', precision, device=klines.device)
    values = dict(params)
    values.pop('analysisCode', None)
    samples, gamma, delta, prominence, distance, height = (values[name] for name in
        ('nSamples', 'gammaFactor', 'deltaFactor', 'prominence', 'distance', 'height'))
    digits = precisions['price']
    bars, stride = klines.shape
    source = _source(precision)
    dtype = torch.float64 if precision == 64 else torch.float32
    metadata_kernel = compile_kernel(source, 'ivp_metadata', device = klines.device)
    update = compile_kernel(source, 'update_ivp_profile', device = klines.device)
    filtering = compile_kernel(source, 'ivp_filter', device = klines.device)
    boundaries = compile_kernel(source, 'ivp_boundaries', device = klines.device)
    metadata = torch.empty((bars, 3), dtype = torch.float64, device = klines.device)
    metadata_kernel(1, 1, (klines, metadata, ctypes.c_int(bars), ctypes.c_int(stride), ctypes.c_int(samples), ctypes.c_int(digits), ctypes.c_double(gamma)))
    # Only allocation/launch metadata crosses to the host; profiles remain CUDA.
    layouts = metadata.cpu().tolist()
    output = torch.full((10, bars), float('nan'), dtype = torch.float64, device = klines.device)
    empty = torch.empty(0, dtype = dtype, device = klines.device)
    previous = None
    old_height = 0
    for index, (division, bin_count, opened) in enumerate(layouts):
        bins = int(bin_count)
        if bins < 0:
            raise ValueError('math domain error: IVP requires positive logarithm arguments')
        if bins == 0:
            previous = None
            continue
        required = bins * (8 + 8 + 4 + 1) + (0 if previous is None else previous.numel() * 8)
        if required > max_profile_bytes:
            raise ValueError('IVP CUDA profiles and peak workspace exceed max_profile_bytes')
        if previous is None and bool(torch.isnan(klines[index - samples + 1:index + 1][:, [7, 4, 3]]).any()):
            continue
        mode = 0 if previous is None else 1 if previous.numel() == bins and old_height == division else 2
        current = torch.empty(bins, dtype = dtype, device = klines.device)
        update((bins + 127) // 128, 128, (klines, empty if previous is None else previous, current,
            *(ctypes.c_int(value) for value in (index, stride, samples, bins, 0 if previous is None else previous.numel())),
            ctypes.c_double(division), ctypes.c_double(old_height), ctypes.c_int(digits), ctypes.c_int(mode), ctypes.c_double(1 - 1 / samples)))
        if opened != opened and bool(current.sum() != 0):
            raise TypeError('IVP opening price is missing')
        smooth = torch.empty_like(current)
        candidates = torch.empty(bins, dtype = torch.int32, device = klines.device)
        selected = torch.empty(bins, dtype = torch.uint8, device = klines.device)
        filtering((bins + 127) // 128, 128, (current, smooth, ctypes.c_int(bins), ctypes.c_double(delta)))
        boundaries(1, 1, (smooth, candidates, selected, output,
            *(ctypes.c_int(value) for value in (bars, index, bins)), ctypes.c_double(division), ctypes.c_double(opened),
            ctypes.c_int(digits), ctypes.c_double(prominence), ctypes.c_int(distance), ctypes.c_double(height)))
        previous = current
        old_height = division
    return {f'NB{index}': output[index] for index in range(10)}


class StreamingIVP:
    """Research IVP recurrence over chronological, nonoverlapping CUDA chunks.

    Only the finite initialization window, the previous CUDA profile and running
    price metadata survive a call. Metadata and profile are separate GPU state:
    the historical maximum cannot be reconstructed from a finite input window.
    Host values describe profile allocation/launch layout only, as in compute_ivp.
    A preview advances private state and leaves every committed tensor untouched.
    """
    def __init__(self, parameters, precisions, *, precision, device, max_bytes):
        precision = effective_analysis_precision('IVP', precision)
        if precision == 16:
            from .precision import require_precision
            require_precision('simulation', precision, device=device)
        if type(precision) is not int or precision not in (16, 32, 64):
            raise ValueError('IVP precision must be 16, 32 or 64')
        self.precision = precision
        self.dtype = torch.float64 if precision == 64 else torch.float32
        if type(max_bytes) is not int or max_bytes <= 0:
            raise ValueError('IVP streaming max_bytes must be a positive integer')
        self.device = torch.device('cuda', device) if type(device) is int else torch.device(device)
        if self.device.type != 'cuda':
            raise ValueError('IVP continuation requires CUDA; CPU fallback is disabled')
        self.digits = precisions.get('price')
        if type(self.digits) is not int or not 0 <= self.digits <= 12:
            raise ValueError('IVP price precision must be an integer from 0 to 12')
        values = dict(parameters)
        values.pop('analysisCode', None)
        values.pop('lineIndex', None)
        names = ('nSamples', 'gammaFactor', 'deltaFactor', 'prominence', 'distance', 'height')
        if set(values) != set(names):
            raise ValueError('IVP requires exactly ' + ', '.join(sorted(names)))
        self.samples, self.gamma, self.delta, self.prominence, self.distance, self.height = (values[name] for name in names)
        if type(self.samples) is not int or not 1 < self.samples < 16777216:
            raise ValueError('IVP nSamples must be an integer from 2 to 16777215')
        if type(self.distance) is not int or not 1 <= self.distance <= 100:
            raise ValueError('IVP distance must be an integer from 1 to 100')
        for name, value, lower, upper in (('gammaFactor', self.gamma, .005, .1), ('deltaFactor', self.delta, .1, 10.),
                ('prominence', self.prominence, .01, 1.), ('height', self.height, 0., 1.)):
            if type(value) not in (int, float) or not math.isfinite(value) or not lower <= value <= upper:
                raise ValueError(f'IVP {name} must be finite and in [{lower}, {upper}]')
        self.lookback = self.samples - 1
        self.max_bytes = max_bytes
        if self.lookback * 11 * 8 * 3 > max_bytes:
            raise ValueError('IVP continuation warmup window exceeds max_bytes')
        from .streaming_work import stage_values
        self.metadata_state = stage_values([float('nan'), float('nan'), float('nan'), 0.],
            dtype=torch.float64, device=self.device)
        self.device = self.metadata_state.device
        self.previous_profile = None
        self.profile_metadata = None
        self._division = 0
        self.processed, self.tail = 0, None
        self._empty = torch.empty(0, dtype = self.dtype, device = self.device)
        source = _source(precision)
        self._metadata = compile_kernel(source, 'ivp_stream_metadata', device = self.device)
        self._metadata_scan = compile_kernel(source, 'ivp_stream_metadata_scan', device = self.device)
        self._metadata_rows = compile_kernel(source, 'ivp_stream_metadata_rows', device = self.device)
        self._update = compile_kernel(source, 'update_ivp_profile', device = self.device)
        self._filter = compile_kernel(source, 'ivp_filter', device = self.device)
        self._boundaries = compile_kernel(source, 'ivp_boundaries', device = self.device)
        self._serial_profiles = compile_kernel(source, 'ivp_stream_profiles', device = self.device)
        self._profiles = compile_kernel(source, 'ivp_stream_prepare', device = self.device)
        self._finish = compile_kernel(source, 'ivp_stream_finish', device = self.device)
        self._preview_metadata = compile_kernel(source, 'ivp_preview_metadata', device = self.device)
        self._preview_profiles = compile_kernel(source, 'ivp_preview_profiles', device = self.device)

    def _prepare_metadata(self, klines, metadata, state):
        bars,stride = klines.shape
        if bars<128:
            self._metadata(1,1,(klines,metadata,state,
                *(ctypes.c_int(value) for value in (bars,stride,self.samples,self.digits)),ctypes.c_double(self.gamma)))
        else:
            self._metadata_scan(1,1,(klines,metadata,state,ctypes.c_int(bars),ctypes.c_int(stride)))
            self._metadata_rows((bars+127)//128,128,(metadata,state,
                *(ctypes.c_int(value) for value in (bars,self.samples,self.digits)),ctypes.c_double(self.gamma)))

    def _preview_serial(self, klines):
        columns = {f'NB{index}':[] for index in range(10)}
        for row in range(len(klines)):
            values = self.advance({'kline':klines[row:row+1]},commit=False)
            for field,value in values.items():
                columns[field].append(value[0])
        return {field:torch.stack(values) for field,values in columns.items()}

    def preview(self, tables):
        """Evaluate independent forming rows from one unchanged committed state."""
        klines = tables['kline']
        if (not isinstance(klines,torch.Tensor) or klines.device != self.device or
                klines.dtype != torch.float64 or klines.ndim != 2 or len(klines)<1 or klines.shape[1]<11):
            raise ValueError('IVP klines must be CUDA float64 [bars, CPU market columns] on the selected device')
        if klines.numel()>2147483647 or self.processed+1>2147483647:
            raise ValueError('IVP continuation exceeds the CUDA index limit')
        bars,stride = klines.shape
        retained = 0 if self.tail is None else len(self.tail)
        old_bins = 0 if self.previous_profile is None else self.previous_profile.numel()
        fixed_bytes = bars*(stride*8*2+13*8)+retained*stride*8+old_bins*8+64
        if fixed_bytes>self.max_bytes:
            raise ValueError('IVP preview input/output exceeds max_bytes')
        if bool(torch.isinf(klines).any()):
            raise ValueError('IVP infinite market values are unsupported; use NaN for missing data')
        if bool((klines[:,2:6]<0).any()) or bool((klines[:,4]>klines[:,3]).any()):
            raise ValueError('IVP requires nonnegative prices and low <= high')
        current = klines.contiguous()
        metadata = torch.empty((bars,3),dtype=torch.float64,device=self.device)
        self._preview_metadata((bars+127)//128,128,(current,metadata,self.metadata_state,
            *(ctypes.c_int(value) for value in (bars,stride,self.samples,self.digits)),ctypes.c_double(self.gamma)))
        counts = metadata[:,1].cpu().tolist()
        if min(counts)<0:
            raise ValueError('math domain error: IVP requires positive logarithm arguments')
        capacity = max(1,old_bins,int(max(counts)))
        row_work = capacity*(capacity+max(self.samples,85))
        row_bytes = (retained+1)*stride*8+capacity*(8 if self.dtype==torch.float64 else 4)
        tile_bars = min(256,max(1,8000000//row_work),(self.max_bytes-fixed_bytes)//row_bytes)
        if capacity>2048 or row_work>8000000 or tile_bars<1:
            del metadata,current
            return self._preview_serial(klines)
        output = torch.full((10,bars),float('nan'),dtype=torch.float64,device=self.device)
        error = torch.zeros(1,dtype=torch.int32,device=self.device)
        previous = self._empty if self.previous_profile is None else self.previous_profile
        for begin in range(0,bars,tile_bars):
            end = min(bars,begin+tile_bars)
            rows = current[begin:end,None,:]
            history = torch.cat((self.tail[None].expand(end-begin,-1,-1),rows),dim=1) if retained else rows.contiguous()
            profiles = torch.empty((end-begin,capacity),dtype=self.dtype,device=self.device)
            self._preview_profiles(end-begin,128,(history,metadata[begin:end],previous,profiles,output,error,
                *(ctypes.c_int(value) for value in (end-begin,bars,begin,retained+1,stride,self.samples,
                    self.digits,capacity,old_bins)),
                ctypes.c_double(self._division),ctypes.c_double(1-1/self.samples),ctypes.c_double(self.delta),
                ctypes.c_double(self.prominence),ctypes.c_int(self.distance),ctypes.c_double(self.height)))
            del history,profiles
        if bool(error.cpu()[0]):
            raise TypeError('IVP opening price is missing')
        return {f'NB{index}':output[index] for index in range(10)}

    def _advance_profiles(self, history, metadata, layouts, output, retained, fixed_bytes, previous_bytes):
        """Bounded launch fusion; None selects the original per-bar path."""
        counts = [int(layout[1]) for layout in layouts]
        old_bins = 0 if self.previous_profile is None else self.previous_profile.numel()
        capacity = max(1, old_bins, max(counts))
        # Keep oversized/error handling on the existing path. Scratch consists
        # of two profiles, smoothing, peak indices/mask and the final copy.
        work_per_bar = capacity * (capacity + max(self.samples, 85))
        if (min(counts) < 0 or capacity > 4096 or work_per_bar > 8000000 or
                fixed_bytes + previous_bytes + capacity * 37 + 16 > self.max_bytes):
            return None
        bars = len(layouts)
        profiles = torch.empty((2, capacity), dtype = self.dtype, device = self.device)
        state = torch.empty(4, dtype = torch.int32, device = self.device)
        # Bound each launch for Windows' display-driver watchdog. Independent
        # row processing uses bounded tiles; the profile recurrence stays in
        # its original chronological order with the same per-bin arithmetic.
        tile_bars = max(1, min(256, 8000000 // work_per_bar))
        available = self.max_bytes - fixed_bytes - previous_bytes - capacity * 24 - 16
        parallel_bars = min(tile_bars, available // (capacity * 8 + 4))
        staged = capacity <= 2048 and parallel_bars >= 2
        if staged:
            # The separate producer is bounded by actual grid changes, rather
            # than assuming every row redistributes a capacity-sized profile.
            tile_bars = min(256, available // (capacity * 8 + 4))
            tile_profiles = torch.empty((tile_bars, capacity), dtype = self.dtype, device = self.device)
            tile_bins = torch.empty(tile_bars, dtype = torch.int32, device = self.device)
            tiles = _profile_tiles(layouts,old_bins,self._division,capacity,self.samples,tile_bars)
        else:
            smooth = torch.empty(capacity, dtype = self.dtype, device = self.device)
            candidates = torch.empty(capacity, dtype = torch.int32, device = self.device)
            selected = torch.empty(capacity, dtype = torch.uint8, device = self.device)
            tiles = ((begin,min(bars,begin+tile_bars)) for begin in range(0,bars,tile_bars))
        for begin,end in tiles:
            common = (history, metadata, self._empty if self.previous_profile is None else self.previous_profile, profiles)
            scratch = (tile_profiles, tile_bins, state) if staged else (smooth, candidates, selected, output, state)
            kernel = self._profiles if staged else self._serial_profiles
            kernel(1, 128, common + scratch + (
                *(ctypes.c_int(value) for value in (bars, history.shape[1], retained, self.samples, self.digits,
                    capacity, begin, end, old_bins)),
                ctypes.c_double(self._division), ctypes.c_double(1 - 1 / self.samples), ctypes.c_double(self.delta),
                ctypes.c_double(self.prominence), ctypes.c_int(self.distance), ctypes.c_double(self.height)))
            if staged:
                self._finish(end - begin, 128, (tile_profiles, tile_bins, metadata, state, output,
                    *(ctypes.c_int(value) for value in (bars, begin, end, capacity, self.digits)),
                    ctypes.c_double(self.delta), ctypes.c_double(self.prominence), ctypes.c_int(self.distance), ctypes.c_double(self.height)))
        bins, last, error, slot = state.cpu().tolist()
        if error:
            raise TypeError('IVP opening price is missing')
        previous = profiles[slot, :bins].clone() if bins else None
        division = layouts[last][0] if last >= 0 else self._division
        profile_metadata = metadata[last, :2].clone() if bins and last >= 0 else None
        return previous, division, profile_metadata

    def advance(self, tables, *, commit = True):
        """Return NB0..NB9 vectors; commit=False performs an isolated preview."""
        klines = tables['kline']
        if (not isinstance(klines, torch.Tensor) or klines.device != self.device or
                klines.dtype != torch.float64 or klines.ndim != 2 or klines.shape[0] < 1 or klines.shape[1] < 11):
            raise ValueError('IVP klines must be CUDA float64 [bars, CPU market columns] on the selected device')
        if klines.numel() > 2147483647 or self.processed + klines.shape[0] > 2147483647:
            raise ValueError('IVP continuation exceeds the CUDA index limit')
        if bool(torch.isinf(klines).any()):
            raise ValueError('IVP infinite market values are unsupported; use NaN for missing data')
        if bool((klines[:, 2:6] < 0).any()) or bool((klines[:, 4] > klines[:, 3]).any()):
            raise ValueError('IVP requires nonnegative prices and low <= high')
        retained = 0 if self.tail is None else self.tail.shape[0]
        bars, stride = klines.shape
        # Input/tail copies, returned vectors and metadata share the same budget
        # with the old/new profiles and smoothing/peak workspace below.
        fixed_bytes = (bars + retained * 2) * stride * 8 * 2 + bars * 13 * 8 + 64
        previous_bytes = 0 if self.previous_profile is None else self.previous_profile.numel() * 8
        if fixed_bytes + previous_bytes > self.max_bytes:
            raise ValueError('IVP continuation input/output exceeds max_bytes')
        current_rows = klines.contiguous()
        history = torch.cat((self.tail, current_rows), dim = 0) if retained else current_rows
        if history.numel() > 2147483647:
            raise ValueError('IVP continuation warmup buffer exceeds the CUDA index limit')
        metadata_state = self.metadata_state.clone()
        metadata = torch.empty((bars, 3), dtype = torch.float64, device = self.device)
        self._prepare_metadata(current_rows,metadata,metadata_state)
        layouts = metadata.cpu().tolist()
        output = torch.full((10, bars), float('nan'), dtype = torch.float64, device = self.device)
        previous, old_height = self.previous_profile, self._division
        profile_metadata = self.profile_metadata
        fused = self._advance_profiles(history, metadata, layouts, output, retained, fixed_bytes, previous_bytes)
        if fused is not None:
            previous, old_height, profile_metadata = fused
        else:
            for index, (division, bin_count, opened) in enumerate(layouts):
                bins = int(bin_count)
                if bins < 0:
                    raise ValueError('math domain error: IVP requires positive logarithm arguments')
                if bins == 0:
                    previous, profile_metadata = None, None
                    continue
                if bins > 2147483647:
                    raise ValueError('IVP profile exceeds the CUDA index limit')
                # The committed profile stays alive during the whole transaction,
                # including previews and calls that resize it more than once.
                required = bins * (8 + 8 + 4 + 1) + previous_bytes
                if previous is not None and previous is not self.previous_profile:
                    required += previous.numel() * 8
                if fixed_bytes + required > self.max_bytes:
                    raise ValueError('IVP continuation profiles and peak workspace exceed max_bytes')
                row = retained + index
                if previous is None and bool(torch.isnan(history[row - self.samples + 1:row + 1][:, [7, 4, 3]]).any()):
                    continue
                mode = 0 if previous is None else 1 if previous.numel() == bins and old_height == division else 2
                current = torch.empty(bins, dtype = self.dtype, device = self.device)
                self._update((bins + 127) // 128, 128, (history, self._empty if previous is None else previous, current,
                    *(ctypes.c_int(value) for value in (row, stride, self.samples, bins, 0 if previous is None else previous.numel())),
                    ctypes.c_double(division), ctypes.c_double(old_height), ctypes.c_int(self.digits), ctypes.c_int(mode),
                    ctypes.c_double(1 - 1 / self.samples)))
                if opened != opened and bool(current.sum() != 0):
                    raise TypeError('IVP opening price is missing')
                smooth = torch.empty_like(current)
                candidates = torch.empty(bins, dtype = torch.int32, device = self.device)
                selected = torch.empty(bins, dtype = torch.uint8, device = self.device)
                self._filter((bins + 127) // 128, 128, (current, smooth, ctypes.c_int(bins), ctypes.c_double(self.delta)))
                self._boundaries(1, 1, (smooth, candidates, selected, output,
                    *(ctypes.c_int(value) for value in (bars, index, bins)), ctypes.c_double(division), ctypes.c_double(opened),
                    ctypes.c_int(self.digits), ctypes.c_double(self.prominence), ctypes.c_int(self.distance), ctypes.c_double(self.height)))
                previous, old_height = current, division
                profile_metadata = metadata[index, :2].clone()
                del current, smooth, candidates, selected
        if commit:
            self.tail = history[-self.lookback:].clone()
            self.metadata_state = metadata_state
            self.previous_profile, self._division = previous, old_height
            self.profile_metadata = profile_metadata
            self.processed += bars
        return {f'NB{index}': output[index] for index in range(10)}
