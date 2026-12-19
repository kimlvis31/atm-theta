"""Bounded CUDA work scheduling with explicit allocator ownership."""
import torch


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
    if len(work) < 2:
        for job in work:
            job()
        return
    if not hasattr(owner, pool_name):
        setattr(owner, pool_name, tuple(torch.cuda.Stream(device=owner.device) for _ in range(4)))
    caller = torch.cuda.current_stream(owner.device)
    streams = getattr(owner, pool_name)
    used = streams[:min(len(work), len(streams))]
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
