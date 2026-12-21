"""Independent forming-candle previews using the canonical continuation body."""
import ctypes

import torch

from .plugins import get_plugin
from .runtime import compile_kernel


def preview(engine, tables):
    """Evaluate rows against one immutable committed state, without future rows."""
    from .streaming import _continuation_source, _replace_anchor
    tables = engine.input_tables(tables)
    count = next(iter(tables.values())).shape[0]
    retained = 0 if engine.output_tail is None else engine.output_tail.shape[1]
    total = retained + 1
    fields = len(engine.names)
    # Inputs, output, state and their staging copies must fit the engine budget.
    width = sum(tables[name].shape[1] for name in engine.required)
    item_bytes = 8 if engine.precision==64 else 4
    per_row = total * (sum(tables[name].shape[1]*tables[name].element_size() for name in engine.required) + fields*item_bytes)
    per_row += engine.state.numel() * 8
    available = engine.max_bytes - count * fields * item_bytes
    capacity = min(256, available // max(1, per_row * 3),
                   2147483647 // max(1, total * max(width, fields)))
    if capacity < 1:
        raise MemoryError('Forming indicator preview exceeds its memory budget')
    if not hasattr(engine, '_preview_kernel'):
        plugin = get_plugin(engine.analysis)
        builder = getattr(plugin, 'build_preview_source', None)
        if builder is not None:
            source = builder()
        else:
            source = _continuation_source(engine.analysis)
            source = _replace_anchor(source, 'extern "C" __global__ void generate_analysis(',
                '__device__ void preview_one(', engine.analysis)
            anchor = 'INPUTS, double *state, int ' + ('start' if get_plugin(engine.analysis).MOVING_AVERAGE else 'stream_start') + ', int offset)'
            source = _replace_anchor(source, anchor, anchor[:-1] + ', int preview_field)', engine.analysis)
            source = source.replace('if(blockIdx.x || threadIdx.x) return;', '')
            source = source.replace('blockIdx.x*blockDim.x+threadIdx.x', 'preview_field')
            source += '''
    extern "C" __global__ void preview_batch(INPUTS, double *state, int start,
                                             int offset, int count) {
        int row=blockIdx.x*blockDim.x+threadIdx.x;
        if(row>=count) return;
        for(int field=0;field<PREVIEW_FIELDS;++field)
            preview_one(k+row*N*KS,d+row*N*DS,a+row*N*AS,m+row*N*MS,
                        out+row*N*OUTPUT_FIELDS,N,KS,DS,AS,MS,p,
                        state+row*STATE_SIZE,start,offset,field);
    }
    '''.replace('PREVIEW_FIELDS', str(plugin.PREVIEW_FIELDS)).replace('OUTPUT_FIELDS', str(fields)).replace('STATE_SIZE', str(plugin.STATE_SIZE))
        source = 'typedef ' + ('double' if engine.precision == 64 else 'float') + ' real;\n' + source
        if engine.precision==16:
            from .analysis_fp16 import apply_fp16_source
            source = apply_fp16_source(source,engine.analysis,kind='preview')
        engine._preview_kernel = compile_kernel(source, 'preview_batch', device = engine.device)
    result = torch.empty((fields, count), dtype = engine.dtype, device = engine.device)
    for start in range(0, count, capacity):
        stop = min(count, start + capacity)
        rows = stop - start
        inputs = {}
        for name in engine.required:
            current = tables[name][start:stop]
            value = current.new_empty((rows, total, current.shape[1]))
            if retained:
                value[:, :retained] = engine.tail[name]
            value[:, retained] = current
            inputs[name] = value
        output = result.new_empty((rows, fields, total))
        if retained:
            output[:, :, :retained] = engine.output_tail
        state = engine.state.repeat(rows, 1)
        empty = result.new_empty(0)
        args = tuple(inputs.get(name, empty) for name in ('kline', 'depth', 'aggTrade', 'metric'))
        strides = tuple(ctypes.c_int(inputs[name].shape[2] if name in inputs else 0)
                        for name in ('kline', 'depth', 'aggTrade', 'metric'))
        engine._preview_kernel((rows + 31) // 32, 32,
            (*args, output, ctypes.c_int(total), *strides, engine.parameters, state,
             ctypes.c_int(retained), ctypes.c_int(engine.processed - retained), ctypes.c_int(rows)))
        result[:, start:stop] = output[:, :, retained].transpose(0, 1)
    if engine.precision==16:
        from .analysis_fp16 import validate_fp16_result
        validate_fp16_result(result,engine.analysis)
    return {name: result[index] for index, name in enumerate(engine.names)}
