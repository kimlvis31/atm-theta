"""Bounded inference batches of independent, already causal CUDA windows."""

import torch


def infer_window_jobs(jobs, *, should_stop=None, infer=None, infer_legacy=None):
    """Gather compatible jobs lazily, infer once and scatter to their owners.

    A job supplies model/count/capacity/device/dtype, gather(start, stop), and
    consume(start, stop, predictions, valid, zero). Legacy gather returns both
    windows and the local row counts. Model object identity keeps distinct
    weights, network state, precision and input contracts in separate groups.
    """
    from .nna import infer_windows, infer_legacy_windows
    infer = infer_windows if infer is None else infer
    infer_legacy = infer_legacy_windows if infer_legacy is None else infer_legacy
    groups = {}
    for job in jobs:
        model = job['model']
        key = (id(model), str(job['device']), job['dtype'], model.getNKlines(),
               6 if model.getInputs() is None else len(model.getInputs()),
               getattr(model, 'inference_precision', None))
        groups.setdefault(key, []).append(job)
    for group in groups.values():
        capacity = min(job['capacity'] for job in group)
        if capacity < 1:
            raise MemoryError('Grouped NNA requires room for one inference window')
        positions = [0] * len(group)
        while any(position < job['count'] for position, job in zip(positions, group)):
            if should_stop is not None and should_stop():
                from ...optimization.parameter_optimizer import OptimizationCancelled
                raise OptimizationCancelled()
            active = [index for index, job in enumerate(group) if positions[index] < job['count']]
            remaining = capacity
            pieces = []
            full = next((index for index in active if group[index]['count']-positions[index]>=capacity), None)
            # Keep each existing full inference batch intact. Pool only whole
            # tails that fit together, so grouping never adds gather/score calls
            # by splitting a symbol's otherwise contiguous final batch.
            for index in (active if full is None else (full,)):
                job, start = group[index], positions[index]
                count = min(capacity, job['count'] - start)
                if count > remaining:
                    continue
                pieces.append((job, start, start + count))
                positions[index] += count
                remaining -= count
            rows = capacity - remaining
            model = group[0]['model']
            legacy = model.getInputs() is None
            window = model.getNKlines()
            fields = 6 if legacy else len(model.getInputs())
            windows = (torch.empty((rows, window, fields), dtype=group[0]['dtype'], device=group[0]['device'])
                       if len(pieces) > 1 else None)
            counts = torch.empty(rows, dtype=torch.int64, device=windows.device) if legacy and windows is not None else None
            offset = 0
            for job, start, stop in pieces:
                gathered = job['gather'](start, stop)
                values, selected = gathered if legacy else (gathered, None)
                if windows is None:
                    windows, counts = values, selected
                else:
                    windows[offset:offset+stop-start].copy_(values)
                    if legacy:
                        counts[offset:offset+stop-start].copy_(selected)
                offset += stop-start
                del gathered, values, selected
            if legacy:
                predictions, valid, zero = infer_legacy(model, windows, counts, 0)
            else:
                predictions, valid = infer(model, windows)
                zero = None
            offset = 0
            for job, start, stop in pieces:
                end = offset + stop-start
                job['consume'](start, stop, predictions[offset:end], valid[offset:end],
                               zero[offset:end] if legacy else None)
                offset = end
            del windows, counts, predictions, valid, zero
