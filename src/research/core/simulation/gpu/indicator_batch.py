"""Ragged, independent indicator recurrences on the current CUDA stream."""
import ctypes
from functools import lru_cache

import torch

from .plugins import get_plugin
from .runtime import compile_kernel
from .streaming_work import record_tensors, stage_values


_LEGACY_CODES = frozenset(('SMA', 'EMA', 'WMA', 'VOL', 'BOL'))
BATCH_CODES = _LEGACY_CODES | frozenset(('MFI', 'NES', 'WOI', 'DMIxADX', 'MMACD',
    'MST', 'STS', 'PSAR', 'SWING', 'TPD'))
_TABLES = ('kline', 'depth', 'aggTrade', 'metric')


def build_batch_source(code, path, *, parallel=False):
    """Reuse canonical recurrence arithmetic; adapt only the job entry ABI."""
    from .streaming import _continuation_source, _replace_anchor
    if parallel:
        plugin = get_plugin(code)
        builder = getattr(plugin, 'build_parallel_source', None)
        if builder is None:
            from .parallel_sources import build_source
            source = build_source(code, plugin.PATH / plugin.PARALLEL['source'])
        else:
            source = builder()
        for name in plugin.PARALLEL['stages']:
            source = _replace_anchor(source, 'extern "C" __global__ void ' + name + '(',
                '__device__ void ' + name + '(', code)
        source = _replace_anchor(source,
            'INPUTS, double *state, int start, int offset, real *scratch)',
            'INPUTS, double *state, int start, int offset, real *scratch, int batch_index)', code)
        source = source.replace('STREAM_INPUTS)', 'STREAM_INPUTS, int batch_index)')
        source = source.replace('if(blockIdx.x || threadIdx.x) return;', '')
        source = source.replace('blockIdx.x*blockDim.x+threadIdx.x', 'batch_index')
        return '#define ATM_BATCH_PARALLEL\n' + source + '\n' + path.read_text(encoding='utf-8')
    source = _continuation_source(code)
    source = _replace_anchor(source, 'extern "C" __global__ void generate_analysis(',
        '__device__ void batch_one(', code)
    source = _replace_anchor(source, 'INPUTS, double *state, int start, int offset)',
        'INPUTS, double *state, int start, int offset, int batch_field)', code)
    if code == 'VOL':
        source = _replace_anchor(source, 'blockIdx.x*blockDim.x+threadIdx.x', 'batch_field', code)
    else:
        source = _replace_anchor(source, 'if(blockIdx.x || threadIdx.x) return;', '', code)
    return source + '\n' + path.read_text(encoding='utf-8')


@lru_cache(maxsize=32)
def _batch_source(code, precision, parallel):
    plugin = get_plugin(code)
    source = 'typedef ' + ('double' if precision == 64 else 'float') + ' real;\n'
    builder = getattr(plugin, 'build_batch_source', None)
    if builder is not None:
        return source + builder(parallel=parallel)
    from .indicator_batch_sources import build_batch_source
    return source + build_batch_source(code, parallel=parallel)


def _scratch_rows(plugin, packed):
    metadata = plugin.PARALLEL
    if not metadata:
        return 0
    scratch = metadata.get('scratch', 0)
    if callable(scratch):
        return scratch(packed)
    return scratch if isinstance(scratch, int) else int(packed[int(scratch)])


def _resident_bytes(jobs):
    storages = {}
    for job in jobs:
        values = (*job.get('inputs', {'kline': job['input']}).values(),
            job['output'], job['state'], job['parameters'])
        for value in values:
            storage = value.untyped_storage()
            storages[(value.device, storage.data_ptr())] = storage.nbytes()
    return sum(storages.values())


def _metadata_bytes(code, job):
    total, count = job['input'].shape[0], job['input'].shape[0] - job['start']
    schedules = set(get_plugin(code).PARALLEL['launches'])
    tiles = 0
    for launch in schedules - {'serial'}:
        if launch in ('ten', 'four'):
            tiles += 10 if launch == 'ten' else 4
        else:
            bars = total if launch == 'allbars' else count * (4 if launch == 'fields' else 1)
            tiles += (bars + 127) // 128
    return (9 if code in _LEGACY_CODES else 15) * 8 + tiles * 16


@lru_cache(maxsize=16)
def _multiprocessors(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


def launch_batch_kernel(code, precision, device, jobs):
    """Execute len(jobs) logical jobs, retaining independent parallel stages.

    This named boundary is intentionally observable by launch-count tests.
    Each job owns its inputs/output/state/parameters and its local start/offset.
    Metadata contains CUDA addresses, so no rectangular history padding or
    copying unrelated histories into a largest-history tensor is required.
    """
    if not jobs:
        return
    if code not in BATCH_CODES or precision not in (32, 64):
        raise ValueError('Unsupported batch indicator or arithmetic precision')
    parallel, serial = [], []
    plugin = get_plugin(code)
    # Outputs and inputs for this group coexist. Only bounded partitions own
    # scratch at a time; never multiply a per-job allowance by the job count.
    budget = min(job['max_bytes'] for job in jobs)
    resident = max(_resident_bytes(jobs), max(job.get('resident_bytes', 0) for job in jobs))
    free, _ = torch.cuda.mem_get_info(device)
    reusable = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    available = max(0, min(budget - resident, free + reusable))
    used = 0
    for job in jobs:
        total = job['input'].shape[0]
        count = total - job['start']
        rows = _scratch_rows(plugin, job.get('packed', ()))
        workspace = rows * total * job['output'].element_size()
        working = workspace + _metadata_bytes(code, job) if plugin.PARALLEL else 0
        if plugin.PARALLEL and count >= 128 and working <= available:
            if parallel and used + working > available:
                _launch_parallel(code, precision, device, parallel)
                for previous in parallel:
                    previous.pop('scratch', None)
                parallel, used = [], 0
            job['scratch'] = job['output'].new_empty((rows, total))
            parallel.append(job)
            used += working
        else:
            serial.append(job)
    if serial:
        _launch_serial(code, precision, device, serial)
    if parallel:
        _launch_parallel(code, precision, device, parallel)
        for job in parallel:
            job.pop('scratch', None)


def _descriptors(jobs, device):
    metadata = []
    stream = torch.cuda.current_stream(device)
    for job in jobs:
        value = job['input']
        # The runtime sees only descriptors, not the tensors addressed by them.
        # Register their storage explicitly with this asynchronous launch stream.
        record_tensors(job, stream)
        inputs = job.get('inputs', {'kline': value})
        kline = inputs.get('kline')
        row = (kline.data_ptr() if kline is not None else 0, job['output'].data_ptr(), job['state'].data_ptr(),
            job['parameters'].data_ptr(), value.shape[0], kline.shape[1] if kline is not None else 0,
            job['start'], job['offset'], job['scratch'].data_ptr() if 'scratch' in job else 0)
        if job['code'] not in _LEGACY_CODES:
            row += tuple(inputs[name].data_ptr() if name in inputs else 0 for name in _TABLES[1:])
            row += tuple(inputs[name].shape[1] if name in inputs else 0 for name in _TABLES[1:])
        metadata.append(row)
    return stage_values(metadata, dtype=torch.int64, device=device)


def _recurrence_shape(code, device, count):
    # Keep at least one block per SM where the number of independent jobs
    # permits it, while packing larger groups into up to 32 jobs per block.
    jobs_per_block = 1
    target = min(32, count // max(1, _multiprocessors(device)))
    while jobs_per_block * 2 <= target:
        jobs_per_block *= 2
    return ((count + jobs_per_block - 1) // jobs_per_block,
        jobs_per_block * (4 if code == 'VOL' else 1))


def _launch_serial(code, precision, device, jobs):
    # Cache source text only. Let the runtime select its current PID/context
    # owner and validate callable ownership on every launch setup.
    kernel = compile_kernel(_batch_source(code, precision, False), 'indicator_batch', device=device)
    descriptors = _descriptors(jobs, device)
    grid, block = _recurrence_shape(code, device, len(jobs))
    kernel(grid=grid, block=block, args=(descriptors, ctypes.c_int(len(jobs))))


def _launch_parallel(code, precision, device, jobs):
    source = _batch_source(code, precision, True)
    descriptors = _descriptors(jobs, device)
    recurrence_grid, recurrence_block = _recurrence_shape(code, device, len(jobs))
    mappings = {}
    for name, launch in zip(get_plugin(code).PARALLEL['stages'], get_plugin(code).PARALLEL['launches']):
        kernel = compile_kernel(source, 'indicator_batch_' + name, device=device)
        if launch in ('serial',):
            grid, block, count = recurrence_grid, recurrence_block, len(jobs)
            mapping = descriptors
        else:
            if launch not in mappings:
                tiles = []
                for index, job in enumerate(jobs):
                    total = job['input'].shape[0]
                    if launch in ('ten', 'four'):
                        positions = range(10 if launch == 'ten' else 4)
                    else:
                        count = total if launch == 'allbars' else total - job['start']
                        positions = range(0, count * (4 if launch == 'fields' else 1), 128)
                    tiles.extend((index, position) for position in positions)
                mappings[launch] = (stage_values(tiles, dtype=torch.int64, device=device), len(tiles))
            mapping, count = mappings[launch]
            grid, block = count, 32 if launch in ('ten', 'four') else 128
        kernel(grid=grid, block=block, args=(descriptors, mapping, ctypes.c_int(count)))


def _launch_groups(jobs):
    groups = {}
    resident = _resident_bytes(jobs)
    for job in jobs:
        job['resident_bytes'] = resident
        groups.setdefault((job['code'], job['precision'], job['device']), []).append(job)
    for (code, precision, device), group in groups.items():
        launch_batch_kernel(code, precision, device, group)


def _input_key(tables):
    def version(value):
        try:
            return value._version
        except RuntimeError:
            # Inference tensors intentionally have no mutation counter. These
            # keys live only for this call, during which inputs are immutable.
            return None
    return tuple(sorted((name, value.data_ptr(), version(value), tuple(value.shape),
        tuple(value.stride()), value.dtype, value.device) for name, value in tables.items()))


def _validate_tables(code, tables, required, device):
    from .analysis import _TABLE_COLUMNS
    lengths = set()
    for name in required:
        if name not in tables:
            raise ValueError(code + ' requires the ' + name + ' table')
        value = tables[name]
        if (value.device != device or value.ndim != 2 or
            value.shape[1] < _TABLE_COLUMNS[name] or not value.is_floating_point()):
            raise ValueError('Batch indicators require aligned CUDA ' + name + ' tables')
        if value.numel() > 2147483647:
            raise ValueError(name + ' exceeds the CUDA index limit')
        lengths.add(value.shape[0])
    if len(lengths) != 1 or next(iter(lengths)) < 1:
        raise ValueError('Batch indicator tables require the same positive row count')
    if code == 'TPD' and bool((tables['kline'][:, 5] == 0).any()):
        raise ValueError('TPD cannot divide by a zero closing price')
    return next(iter(lengths))


def _continuation_job(engine, tables, commit):
    count = _validate_tables(engine.analysis, tables, engine.required, engine.state.device)
    retained = 0 if engine.output_tail is None else engine.output_tail.shape[1]
    total = retained + count
    current = engine.input_tables(tables)
    size = total * (sum(value.shape[1] * value.element_size() for value in current.values()) + len(engine.names) * engine.dtype.itemsize)
    if (size * 2 > engine.max_bytes or total * max(len(engine.names), 14) > 2147483647 or
        engine.processed + count > 2147483647):
        raise MemoryError('Streaming indicator chunk exceeds its memory budget or CUDA index limit')
    device = engine.state.device
    inputs = {name: torch.cat((engine.tail[name], current[name]), dim=0) if retained
        else current[name] for name in engine.required}
    value = next(iter(inputs.values()))
    output = torch.empty((len(engine.names), total), dtype=engine.dtype, device=device)
    if retained:
        output[:, :retained] = engine.output_tail
    return dict(code=engine.analysis, precision=engine.precision, device=device,
        input=value, inputs=inputs, output=output, state=engine.state if commit else engine.state.clone(),
        parameters=engine.parameters, start=retained, offset=engine.processed-retained,
        packed=engine.packed_parameters, engine=engine, commit=commit, count=count, max_bytes=engine.max_bytes)


def advance_many(requests):
    """Advance independent (engine, tables, commit) requests in original order.

    Identical requests at the same starting state share a result. Distinct
    commits for the same engine are scheduled in order, never in one launch.
    Preview requests clone state before the launch and leave all tails intact.
    """
    results, pending, seen, generations, last_commits = [None] * len(requests), [], {}, {}, {}
    for index, (engine, tables, commit) in enumerate(requests):
        if engine.analysis not in BATCH_CODES:
            raise NotImplementedError('Batch continuation is unsupported: ' + str(engine.analysis))
        if type(commit) is not bool:
            raise ValueError('commit must be a boolean')
        identity = (id(engine), _input_key(tables), commit)
        generation = generations.get(id(engine), 0)
        # Repeated consumers of the most recent commit share that exact job.
        if commit and last_commits.get(id(engine), (None,))[0] == identity:
            pending[last_commits[id(engine)][1]][3].append(index)
            continue
        key = (identity, generation)
        if key in seen:
            pending[seen[key]][3].append(index)
            continue
        seen[key] = len(pending)
        pending.append([engine, tables, commit, [index]])
        if commit:
            last_commits[id(engine)] = (identity, len(pending)-1)
            generations[id(engine)] = generation + 1
        else:
            last_commits.pop(id(engine), None)
    while pending:
        jobs, deferred, committed = [], [], set()
        for engine, tables, commit, indices in pending:
            if id(engine) in committed:
                deferred.append([engine, tables, commit, indices])
                continue
            job = _continuation_job(engine, tables, commit)
            job['indices'] = indices
            jobs.append(job)
            if commit:
                committed.add(id(engine))
        _launch_groups(jobs)
        for job in jobs:
            engine, output, retained = job['engine'], job['output'], job['start']
            result = {name: output[index, retained:] for index, name in enumerate(engine.names)}
            if job['commit']:
                keep = min(engine.lookback, output.shape[1])
                engine.tail = {name: value[-keep:].clone() for name, value in job['inputs'].items()}
                engine.output_tail = output[:, -keep:].clone()
                engine.processed += job['count']
            for index in job['indices']:
                results[index] = result
        pending = deferred
    return results


def get_many(requests):
    """Return ordered cache results, batching supported full-history misses."""
    from .analysis import _PACKAGES, _REQUIRED
    from .precision import effective_analysis_precision
    results, jobs, pending, accesses = [None] * len(requests), [], {}, []
    ivp_indices = [index for index, request in enumerate(requests) if request[2] == 'IVP']
    if ivp_indices:
        for index, result in zip(ivp_indices, _get_ivp_many([requests[index] for index in ivp_indices])):
            results[index] = result
    for index, (cache, interval, code, parameters) in enumerate(requests):
        if code == 'IVP':
            continue
        if code not in BATCH_CODES:
            accesses.append((index, cache, None, (interval, code, parameters)))
            continue
        precision = effective_analysis_precision(cache.precision)
        if interval not in cache.market:
            raise ValueError('Unknown market interval: ' + str(interval))
        if any(table._version != version for table, version in cache._versions):
            raise ValueError('Market inputs changed; create a new AnalysisCache for corrected data')
        normalized, packed = cache._parameters(code, parameters)
        limits = torch.finfo(cache.dtype)
        if any(abs(value) > limits.max or (value != 0 and abs(value) <= limits.tiny * limits.eps / 2) for value in packed):
            raise ValueError('Analysis parameters overflow or underflow the selected arithmetic precision')
        key = (interval, code, precision, normalized)
        shared_key = (id(cache), key)
        accesses.append((index, cache, key, shared_key))
        if key in cache._entries:
            results[index] = cache._entries[key][0]
            continue
        if shared_key in pending:
            continue
        from .tick_inputs import tick_tables
        tables = tick_tables(code, cache.market[interval], cache.precisions['price'], packed, cache.tick_market.get(interval))
        required = _REQUIRED.get(code, ('kline',))
        bars = _validate_tables(code, tables, required, cache.device)
        inputs = {name: tables[name] for name in required}
        value, fields = next(iter(inputs.values())), _PACKAGES[code][1]
        size = len(fields) * bars * cache.dtype.itemsize
        if len(fields) * bars > 2147483647:
            raise ValueError('Analysis history exceeds the CUDA index limit')
        if size > cache.max_bytes:
            raise ValueError(f'{code} history requires {size} bytes, exceeding max_bytes={cache.max_bytes}')
        output = torch.empty((len(fields), bars), dtype=cache.dtype, device=cache.device)
        job = dict(code=code, precision=precision, device=cache.device, input=value, inputs=inputs, packed=packed,
            output=output, parameters=stage_values(packed, dtype=cache.dtype, device=cache.device),
            state=torch.empty(get_plugin(code).STATE_SIZE, dtype=torch.float64, device=cache.device),
            start=0, offset=0, size=size, fields=fields, max_bytes=cache.max_bytes)
        pending[shared_key] = job
        jobs.append(job)
    _launch_groups(jobs)
    for index, cache, key, shared_key in accesses:
        if key is None:
            results[index] = cache.get(*shared_key)
            continue
        if results[index] is None:
            job = pending[shared_key]
            if 'result' not in job:
                job['result'] = {name: job['output'][field] for field, name in enumerate(job['fields'])}
            results[index] = job['result']
        if key in cache._entries:
            cache._entries.move_to_end(key)
        else:
            result = results[index]
            size = sum(value.numel() * value.element_size() for value in result.values())
            while cache._entries and (cache.nbytes + size > cache.max_bytes or len(cache._entries) >= cache.max_entries):
                _, (_, removed) = cache._entries.popitem(last=False)
                cache.nbytes -= removed
            cache._entries[key] = (result, size)
            cache.nbytes += size
    return results


def _get_ivp_many(requests):
    """Share canonical IVP histories while preserving FP64 boundary prices."""
    from .precision import effective_analysis_precision
    from .streaming_ivp import compute_ivp_many
    results, pending, groups = [None] * len(requests), {}, {}
    for index, (cache, interval, _, parameters) in enumerate(requests):
        if interval not in cache.market:
            raise ValueError('Unknown market interval: ' + str(interval))
        if any(table._version != version for table, version in cache._versions):
            raise ValueError('Market inputs changed; create a new AnalysisCache for corrected data')
        normalized, _ = cache._parameters('IVP', parameters)
        precision = effective_analysis_precision(cache.precision)
        key = (interval, 'IVP', precision, normalized)
        if key in cache._entries:
            cache._entries.move_to_end(key)
            results[index] = cache._entries[key][0]
            continue
        identity = (id(cache), key)
        if identity in pending:
            pending[identity]['indices'].append(index)
            continue
        if interval not in cache.ivp_market:
            raise ValueError('IVP requires the kline table')
        value = cache.ivp_market[interval].to(dtype=torch.float64)
        job = dict(cache=cache, key=key, value=value, parameters=dict(normalized), indices=[index])
        pending[identity] = job
        groups.setdefault((cache.device, precision), []).append(job)
    for (_, precision), jobs in groups.items():
        # Retained outputs and scratch share one allowance for the partition.
        begin = 0
        while begin < len(jobs):
            partition, output_bytes, budget = [], 0, jobs[begin]['cache'].max_bytes
            for job in jobs[begin:]:
                size = job['value'].shape[0] * 80
                next_budget = min(budget, job['cache'].max_bytes)
                if partition and output_bytes + size > next_budget // 2:
                    break
                partition.append(job)
                budget, output_bytes = next_budget, output_bytes + size
            generated = compute_ivp_many([(job['value'], job['cache'].precisions, job['parameters'])
                for job in partition], max_profile_bytes=budget // 2, max_output_bytes=budget // 2,
                precision=precision)
            for job, result in zip(partition, generated):
                cache, key = job['cache'], job['key']
                size = sum(value.numel() * value.element_size() for value in result.values())
                while cache._entries and (cache.nbytes + size > cache.max_bytes or len(cache._entries) >= cache.max_entries):
                    _, (_, removed) = cache._entries.popitem(last=False)
                    cache.nbytes -= removed
                cache._entries[key] = (result, size)
                cache.nbytes += size
                for index in job['indices']:
                    results[index] = result
            begin += len(partition)
    return results


def preview_many(requests):
    """Evaluate independent forming rows against immutable committed engines."""
    results, work, seen = [], [], {}
    for index, (engine, tables) in enumerate(requests):
        if engine.analysis not in BATCH_CODES:
            results.append(engine.preview(tables))
            continue
        key = (id(engine), _input_key(tables))
        if key in seen:
            results.append(seen[key])
            continue
        count = _validate_tables(engine.analysis, tables, engine.required, engine.state.device)
        tables = engine.input_tables(tables)
        retained = 0 if engine.output_tail is None else engine.output_tail.shape[1]
        total = retained + 1
        width, fields = sum(tables[name].shape[1] for name in engine.required), len(engine.names)
        if engine.processed + 1 > 2147483647:
            raise MemoryError('Forming indicator preview exceeds the CUDA index limit')
        per_row = total * (sum(value.shape[1] * value.element_size() for value in tables.values()) + fields * engine.dtype.itemsize) + engine.state.numel() * 8
        available = engine.max_bytes - count * fields * engine.dtype.itemsize
        capacity = min(256, available // max(1, per_row * 3), 2147483647 // max(1, total * max(width, fields)))
        if capacity < 1:
            raise MemoryError('Forming indicator preview exceeds its memory budget')
        output = torch.empty((fields, count), dtype=engine.dtype, device=engine.device)
        result = {name: output[field] for field, name in enumerate(engine.names)}
        seen[key] = result
        results.append(result)
        work.append((engine, tables, capacity, output))
    if work:
        # All destinations survive until return. Divide the remaining common
        # budget across independent preview windows instead of giving every
        # engine the entire allowance simultaneously.
        budget = min(engine.max_bytes for engine, _, _, _ in work)
        outputs = sum(output.numel() * output.element_size() for _, _, _, output in work)
        allowance = max(0, budget - outputs) // len(work)
        bounded = []
        for engine, tables, capacity, output in work:
            total = (0 if engine.output_tail is None else engine.output_tail.shape[1]) + 1
            width = sum(tables[name].shape[1] for name in engine.required)
            per_row = total * (sum(value.shape[1] * value.element_size() for value in tables.values()) + len(engine.names) * engine.dtype.itemsize) + engine.state.numel() * 8
            capacity = min(capacity, allowance // max(1, per_row * 3))
            if capacity < 1:
                raise MemoryError('Grouped forming indicator previews exceed their shared memory budget')
            bounded.append((engine, tables, capacity, output))
        work = bounded
    # Allocate a bounded rectangular block only within one engine's retained
    # window. Different engines/lengths remain separate ragged allocations.
    # Bulk copies avoid one CUDA allocation/copy for every preview row.
    positions = [0] * len(work)
    while any(position < next(iter(item[1].values())).shape[0] for position, item in zip(positions, work)):
        jobs, destinations = [], []
        for item_index, (engine, tables, capacity, output) in enumerate(work):
            start = positions[item_index]
            stop = min(next(iter(tables.values())).shape[0], start + capacity)
            if stop == start:
                continue
            retained = 0 if engine.output_tail is None else engine.output_tail.shape[1]
            total, rows, fields = retained + 1, stop - start, len(engine.names)
            inputs = {}
            for name in engine.required:
                current = tables[name][start:stop]
                inputs[name] = current.new_empty((rows, total, current.shape[1]))
                if retained:
                    inputs[name][:, :retained] = engine.tail[name]
                inputs[name][:, retained] = current
            values = output.new_empty((rows, fields, total))
            if retained:
                values[:, :, :retained] = engine.output_tail
            states = engine.state.repeat(rows, 1)
            for row in range(rows):
                row_inputs = {name: value[row] for name, value in inputs.items()}
                jobs.append(dict(code=engine.analysis, precision=engine.precision, device=engine.state.device,
                    input=next(iter(row_inputs.values())), inputs=row_inputs, packed=engine.packed_parameters,
                    output=values[row], state=states[row], parameters=engine.parameters,
                    start=retained, offset=engine.processed-retained, max_bytes=engine.max_bytes))
            destinations.append((output, start, stop, values, retained))
            positions[item_index] = stop
        _launch_groups(jobs)
        for output, start, stop, values, retained in destinations:
            output[:, start:stop] = values[:, :, retained].transpose(0, 1)
    return results
