"""Bounded CUDA work scheduling with explicit allocator ownership."""
import torch
import threading


def stage_values(values, *, dtype, device):
    """Copy host constants on the current CUDA stream without draining it.

    Pinned storage is tracked by PyTorch's host allocator until the asynchronous
    copy completes, even when the caller retains only the returned CUDA tensor.
    """
    return torch.as_tensor(values, dtype=dtype, device='cpu').pin_memory().to(device, non_blocking=True)


def record_tensors(value, stream):
    if isinstance(value, torch.Tensor):
        if value.is_cuda:
            value.record_stream(stream)
    elif isinstance(value, dict):
        for item in value.values():
            record_tensors(item, stream)
    elif isinstance(value, (tuple, list)):
        for item in value:
            record_tensors(item, stream)


def run_work(owner, work, inputs, state, *, pool_name = '_work_streams'):
    """Join all jobs before their parent packs outputs or reuses state."""
    nested = getattr(owner,'_work_depth',0)>0
    if nested and getattr(owner,'_work_thread',None) is not threading.current_thread():
        raise RuntimeError('Streaming work cannot share an active instance across threads')
    if len(work) < 2 or nested:
        # Outer interval/module workers already overlap. A second pool inside
        # their jobs multiplies allocator arenas and can create dependency cycles
        # if it borrows the outer workers. Keep nested work on its parent stream.
        for job in work:
            job()
        return
    target = min(4,len(work))
    streams = getattr(owner,pool_name,())
    if len(streams)<target:
        streams = streams+tuple(torch.cuda.Stream(device=owner.device) for _ in range(target-len(streams)))
        setattr(owner,pool_name,streams)
    caller = torch.cuda.current_stream(owner.device)
    used = streams[:min(len(work), len(streams))]
    owner._work_depth,owner._work_thread = 1,threading.current_thread()
    try:
        for stream in used:
            stream.wait_stream(caller)
            record_tensors(inputs, stream)
            # State can migrate between workers when the selected features change
            # interval grouping; the previous chunk's parent already joined it.
            for engine in state['engines'].values():
                record_tensors(vars(engine), stream)
            record_tensors(state['intervals'], stream)
        for index, job in enumerate(work):
            with torch.cuda.stream(used[index % len(used)]):
                job()
        for stream in used:
            caller.wait_stream(stream)
    except BaseException as error:
        for stream in used:
            try:
                stream.synchronize()
            except Exception as cleanup_error:
                if hasattr(error, 'add_note'):
                    error.add_note('Indicator CUDA stream cleanup failed: ' + str(cleanup_error))
        raise
    finally:
        owner._work_depth,owner._work_thread = 0,None


def grouped_work(work):
    """Suspend independent timelines together at each recurrence boundary.

    Child generators may submit several requests. Responses retain their exact
    positions, so dictionary/symbol/field ordering never affects state updates.
    """
    active = [(iter(job), None, False) for job in work]
    results = [None] * len(active)
    active = [(index, *entry) for index, entry in enumerate(active)]
    while active:
        pending, requests = [], []
        for index, job, response, started in active:
            try:
                batch = job.send(response) if started else next(job)
            except StopIteration as done:
                results[index] = done.value
                continue
            begin = len(requests)
            requests.extend(batch)
            pending.append((index, job, begin, len(requests)))
        if not pending:
            break
        responses = yield requests
        active = [(index, job, responses[begin:end], True)
                  for index, job, begin, end in pending]
    return results


def _ivp_results(requests, *, preview=False):
    """Share duplicate consumers and order commits to each IVP state."""
    from .indicator_batch import _input_key
    from .streaming_ivp import advance_ivp_many
    pending, seen, generations, last_commits = [], {}, {}, {}
    results = [None] * len(requests)
    for index, (engine, tables, commit) in enumerate(requests):
        if type(commit) is not bool:
            raise ValueError('commit must be a boolean')
        commit = commit and not preview
        identity = (id(engine), _input_key(tables), commit)
        generation = generations.get(id(engine), 0)
        if commit and last_commits.get(id(engine), (None,))[0] == identity:
            pending[last_commits[id(engine)][1]][3].append(index)
            continue
        key = (identity, generation)
        if key in seen:
            pending[seen[key]][3].append(index)
            continue
        seen[key] = len(pending)
        pending.append((engine, tables, commit, [index]))
        if commit:
            last_commits[id(engine)] = (identity, len(pending) - 1)
            generations[id(engine)] = generation + 1
        else:
            last_commits.pop(id(engine), None)
    while pending:
        ready, deferred, committed = [], [], set()
        for request in pending:
            engine, _, commit, _ = request
            if id(engine) in committed:
                deferred.append(request)
                continue
            ready.append(request)
            if commit:
                committed.add(id(engine))
        values = advance_ivp_many([(engine, tables, commit) for engine, tables, commit, _ in ready], preview=preview)
        for (_, _, _, indices), result in zip(ready, values):
            for index in indices:
                results[index] = result
        pending = deferred
    return results


def execute_grouped(owner, work, state):
    """Drain recurrence waves with bounded CUDA streams and no host barriers."""
    from .indicator_batch import BATCH_CODES, advance_many, preview_many
    from .ivp import StreamingIVP
    driver = grouped_work(work)
    try:
        requests = next(driver)
        while True:
            results = [None] * len(requests)
            advances, previews, ivp_advances, ivp_previews, fallback = [], [], [], [], []
            for index, (kind, engine, tables, commit) in enumerate(requests):
                if getattr(engine, 'analysis', None) in BATCH_CODES:
                    (previews if kind == 'preview' else advances).append((index, engine, tables, commit))
                elif isinstance(engine, StreamingIVP):
                    (ivp_previews if kind == 'preview' else ivp_advances).append((index, engine, tables, commit))
                else:
                    def compute(index=index, kind=kind, engine=engine, tables=tables, commit=commit):
                        results[index] = engine.preview(tables) if kind == 'preview' else engine.advance(tables, commit=commit)
                    fallback.append(compute)
            if advances:
                values = advance_many([(engine, tables, commit) for _, engine, tables, commit in advances])
                for (index, _, _, _), value in zip(advances, values):
                    results[index] = value
            if previews:
                values = preview_many([(engine, tables) for _, engine, tables, _ in previews])
                for (index, _, _, _), value in zip(previews, values):
                    results[index] = value
            for selected, preview in ((ivp_advances, False), (ivp_previews, True)):
                if selected:
                    values = _ivp_results([(engine, tables, commit) for _, engine, tables, commit in selected], preview=preview)
                    for (index, _, _, _), value in zip(selected, values):
                        results[index] = value
            # Preserve overlap for modules outside the grouped moving averages.
            # Engines are created lazily when a timeline first reaches them.
            state['engines'] = {(symbol, key): engine for symbol, item in owner.states.items()
                                for key, engine in item['engines'].items()}
            run_work(owner, fallback, [request[2] for request in requests], state)
            record_tensors(results, torch.cuda.current_stream(owner.device))
            requests = driver.send(results)
    except StopIteration as done:
        return done.value
