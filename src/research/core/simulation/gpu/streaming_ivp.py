"""Grouped IVP transactions, with one chronological producer per independent job.

All mutable state is private until every requested job succeeds. Global peak
scratch removes the old 2048/4096-bin shared-memory fallbacks. Tiles are bounded
by memory and ordered contribution work, never by issuing Python calls per bar.
"""
import ctypes
from collections import defaultdict
from pathlib import Path

import torch

from .runtime import compile_kernel
from .streaming_work import stage_values


def _descriptors(items):
    pointers, integers, values = [], [], []
    for item in items:
        engine, rows = item['engine'], item['rows']
        tensors = [rows, item['history'], item['metadata'], item['metadata_state'], item['output'],
            engine._empty if engine.previous_profile is None else engine.previous_profile]
        tensors += [item.get(name, engine._empty) for name in ('profiles', 'tile_profiles', 'smooth',
            'tile_bins', 'state', 'candidates', 'selected', 'eligible', 'prominent')]
        pointers.append([tensor.data_ptr() for tensor in tensors] + [0, 0])
        integers.append([len(rows), rows.shape[1], item['retained'], engine.samples, engine.digits,
            item.get('capacity', 0), 0 if engine.previous_profile is None else engine.previous_profile.numel(),
            item.get('tile', 0), engine.distance])
        values.append([engine.gamma, engine._division, 1-1/engine.samples, engine.delta,
            engine.prominence, engine.height, 0.])
    device = items[0]['engine'].device
    return (stage_values(pointers, dtype=torch.int64, device=device),
        stage_values(integers, dtype=torch.int32, device=device),
        stage_values(values, dtype=torch.float64, device=device))


def _prepare(engine, tables, preview):
    rows = tables['kline']
    if (not isinstance(rows, torch.Tensor) or rows.device != engine.device or rows.dtype != torch.float64
            or rows.ndim != 2 or len(rows) < 1 or rows.shape[1] < 11):
        raise ValueError('IVP klines must be CUDA float64 [bars, CPU market columns] on the selected device')
    if rows.numel() > 2147483647 or engine.processed + (1 if preview else len(rows)) > 2147483647:
        raise ValueError('IVP continuation exceeds the CUDA index limit')
    retained = 0 if engine.tail is None else len(engine.tail)
    old_bytes = 0 if engine.previous_profile is None else engine.previous_profile.numel()*engine.previous_profile.element_size()
    fixed = (len(rows)+retained*2)*rows.shape[1]*16 + len(rows)*104 + old_bytes + 512
    if fixed > engine.max_bytes:
        raise ValueError('IVP GPU memory budget is insufficient; reduce gpuWorkload.chunkBars and rerun. Original error: IVP continuation input/output exceeds max_bytes')
    # One host transfer validates all rows of this job; no bar-wise validation.
    invalid = torch.stack((torch.isinf(rows).any(), (rows[:, 2:6] < 0).any(), (rows[:, 4] > rows[:, 3]).any())).cpu().tolist()
    if invalid[0]:
        raise ValueError('IVP infinite market values are unsupported; use NaN for missing data')
    if invalid[1] or invalid[2]:
        raise ValueError('IVP requires nonnegative prices and low <= high')
    rows = rows.contiguous()
    history = (engine.tail if preview else torch.cat((engine.tail, rows), dim=0)) if retained else rows
    if history.numel() > 2147483647:
        raise ValueError('IVP continuation warmup buffer exceeds the CUDA index limit')
    return dict(engine=engine, rows=rows, history=history, retained=retained, fixed=fixed,
        metadata=torch.empty((len(rows), 3), dtype=torch.float64, device=engine.device),
        metadata_state=engine.metadata_state.clone(),
        output=torch.full((10, len(rows)), float('nan'), dtype=torch.float64, device=engine.device))


def _run_group(requests, preview, tile_limit):
    from .ivp import _source
    items = [_prepare(engine, tables, preview) for engine, tables, _ in requests]
    for item, (_, _, commit) in zip(items, requests):
        item['commit'] = commit and not preview
    source = _source(items[0]['engine'].precision)
    source += (Path(__file__).resolve().parents[5] / 'sys/data/common/market-analysis/interpreted_volume_profile/grouped.cu').read_text(encoding='utf-8')
    device = items[0]['engine'].device
    metadata = compile_kernel(source, 'ivp_group_preview_metadata' if preview else 'ivp_group_metadata', device=device)
    descriptors = _descriptors(items)
    metadata(len(items), 128 if preview else 1, descriptors+(ctypes.c_int(len(items)),))
    if not preview:
        metadata_rows = compile_kernel(source, 'ivp_group_metadata_rows', device=device)
        metadata_rows(len(items), 128, descriptors+(ctypes.c_int(len(items)),))
    # Only allocation metadata crosses to the host. Distributions stay on CUDA.
    layouts = torch.cat([item['metadata'][:, 1] for item in items]).cpu().tolist()
    position = 0
    buckets = defaultdict(list)
    for item in items:
        engine = item['engine']
        counts = layouts[position:position+len(item['rows'])]
        position += len(counts)
        if min(counts) < 0:
            raise ValueError('math domain error: IVP requires positive logarithm arguments')
        capacity = max(1, int(max(counts)), 0 if engine.previous_profile is None else engine.previous_profile.numel())
        if capacity > 2147483647:
            raise ValueError('IVP profile exceeds the CUDA index limit')
        size = 8 if engine.precision == 64 else 4
        # Source interval searches keep ordered redistribution bounded by the
        # intersecting bins rather than a dense capacity-squared scan.
        work = capacity*(max(engine.samples, 85)+64)
        if work > 134217728:
            raise ValueError('IVP single grid transition exceeds the 134217728 ordered-contribution work limit; reduce the price range or use a coarser grid')
        # Previous profile, private ping-pong, final copy, and per-row global
        # smoothing/peak scratch are all charged before allocating any scratch.
        available = engine.max_bytes-item['fixed']-capacity*size*3-16
        if hasattr(engine, '_profile_limit'):
            available = min(available, engine._profile_limit-capacity*size*3-16)
        row_bytes = capacity*(2*size+7)+4
        tile = min(tile_limit, max(1, 8000000//work), available//row_bytes, len(item['rows']))
        if tile < 1:
            if hasattr(engine, '_profile_limit') and engine._profile_limit < capacity*size*3+16+row_bytes:
                raise ValueError('IVP GPU memory budget is insufficient; reduce gpuWorkload.chunkBars and rerun. Original error: IVP CUDA profiles and peak workspace exceed max_profile_bytes')
            raise ValueError('IVP GPU memory budget is insufficient; reduce gpuWorkload.chunkBars and rerun. Original error: IVP continuation profiles and peak workspace exceed max_bytes')
        item.update(capacity=capacity, tile=tile)
        item['scratch_bytes'] = capacity*size*3+16+tile*row_bytes
        item['span'] = min(64, max(1, 8000000//work)) if tile == 1 else tile
        # Similar distributions execute together without padding to the largest.
        buckets[(capacity.bit_length(), tile)].append(item)
    prepare = compile_kernel(source, 'ivp_group_prepare', device=device)
    finish = compile_kernel(source, 'ivp_group_finish', device=device)
    batches = []
    for bucket in buckets.values():
        current, used, limit = [], 0, min(getattr(item['engine'], '_profile_limit', item['engine'].max_bytes) for item in bucket)
        for item in bucket:
            if current and used+item['scratch_bytes'] > limit:
                batches.append(current)
                current, used = [], 0
            current.append(item)
            used += item['scratch_bytes']
        if current:
            batches.append(current)
    for batch in batches:
        for item in batch:
            engine, capacity, tile = item['engine'], item['capacity'], item['tile']
            for name, shape, dtype in (
                    ('profiles', (2, capacity), engine.dtype), ('tile_profiles', (tile, capacity), engine.dtype),
                    ('smooth', (tile, capacity), engine.dtype), ('tile_bins', (tile,), torch.int32),
                    ('state', (4,), torch.int32), ('candidates', (tile, capacity), torch.int32),
                    ('selected', (tile, capacity), torch.uint8), ('eligible', (tile, capacity), torch.uint8),
                    ('prominent', (tile, capacity), torch.uint8)):
                item[name] = torch.empty(shape, dtype=dtype, device=device)
        descriptors = _descriptors(batch)
        tile = batch[0]['tile']
        turns = max((len(item['rows'])+item['span']-1)//item['span'] for item in batch)
        for turn in range(turns):
            args = descriptors+(ctypes.c_int(len(batch)), ctypes.c_int(turn))
            prepare(len(batch), 128, args+(ctypes.c_int(preview),))
            finish(len(batch)*tile, 128, args)
        states = torch.stack([item['state'] for item in batch]).cpu().tolist()
        for item, (bins, last, error, slot) in zip(batch, states):
            if error:
                raise TypeError('IVP opening price is missing')
            engine = item['engine']
            item['next_profile'] = item['profiles'][slot, :bins].clone() if bins and item['commit'] else None
            item['next_metadata'] = item['metadata'][last, :2].clone() if bins and last >= 0 and item['commit'] else None
            item['next_tail'] = item['history'][-engine.lookback:].clone() if item['commit'] else None
            for name in ('profiles', 'tile_profiles', 'smooth', 'tile_bins', 'state', 'candidates', 'selected', 'eligible', 'prominent'):
                del item[name]
    # Resolve division once for the entire group, before any public state commit.
    divisions = torch.stack([item['next_metadata'][0] if item['next_metadata'] is not None else
        torch.as_tensor(item['engine']._division, dtype=torch.float64, device=device) for item in items]).cpu().tolist()
    pending = []
    for item, division, (_, _, commit) in zip(items, divisions, requests):
        pending.append((item, division, commit and not preview))
    return pending


def advance_ivp_many(requests, *, commit=True, preview=False):
    """Evaluate (engine, tables[, commit]) requests and commit only on success.

    Requests may vary by symbol, timeframe, parameters, row count or precision.
    Preview rows are independent forming observations of one committed prefix.
    The same engine may appear repeatedly only for previews/noncommitting work.
    """
    normalized = [(request[0], request[1], request[2] if len(request) == 3 else commit) for request in requests]
    committed = [id(engine) for engine, _, flag in normalized if flag and not preview]
    if len(set(committed)) != len(committed):
        raise ValueError('IVP grouped commits require independent engine states')
    groups = defaultdict(list)
    for index, request in enumerate(normalized):
        engine = request[0]
        groups[(engine.device, engine.precision)].append((index, request))
    ordered = [None]*len(normalized)
    for entries in groups.values():
        pending = _run_bounded([request for _, request in entries], preview)
        for (index, _), result in zip(entries, pending):
            ordered[index] = result
    for item, division, flag in ordered:
        if flag:
            engine = item['engine']
            engine.previous_profile, engine.profile_metadata = item['next_profile'], item['next_metadata']
            engine._division, engine.tail = division, item['next_tail']
            engine.metadata_state = item['metadata_state']
            engine.processed += len(item['rows'])
    return [{f'NB{field}': item['output'][field] for field in range(10)} for item, _, _ in ordered]


def _run_bounded(requests, preview, tile_limit=64):
    try:
        return _run_group(requests, preview, tile_limit)
    except torch.cuda.OutOfMemoryError as error:
        # Release failed private allocations before reducing the job group. No
        # engine has committed, so retry starts at the same chronological state.
        error.__traceback__ = None
        if len(requests) == 1 and tile_limit == 1:
            raise RuntimeError('IVP CUDA memory is insufficient for one job and its minimum profile workspace; reduce gpuWorkload.chunkBars and rerun') from error
    if len(requests) == 1:
        return _run_bounded(requests, preview, max(1, tile_limit//2))
    middle = len(requests)//2
    return _run_bounded(requests[:middle], preview, tile_limit)+_run_bounded(requests[middle:], preview, tile_limit)


def compute_ivp_many(requests, *, max_profile_bytes, max_output_bytes, precision=64):
    """Full-history jobs use the identical grouped continuation recurrence."""
    from .ivp import StreamingIVP
    work = []
    for klines, precisions, parameters in requests:
        if len(klines)*80 > max_output_bytes:
            raise ValueError('IVP GPU memory budget is insufficient; reduce gpuWorkload.chunkBars and rerun. Original error: IVP output exceeds max_output_bytes')
        engine = StreamingIVP(parameters, precisions, precision=precision, device=klines.device,
            max_bytes=max_profile_bytes+max_output_bytes+klines.numel()*16+512)
        # Full-history input/output allocations have their own budget; profile
        # scratch must still obey the caller's separate profile ceiling.
        engine._profile_limit = max_profile_bytes
        work.append((engine, {'kline': klines}, False))
    return advance_ivp_many(work)
