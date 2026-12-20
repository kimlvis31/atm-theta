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
