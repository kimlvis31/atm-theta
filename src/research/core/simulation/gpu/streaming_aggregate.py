"""Linear-time prefix aggregation with the canonical ordered arithmetic."""
import ctypes

import torch

from .analysis import _HEADER
from .pipeline import _AGGREGATE
from .runtime import compile_kernel


def forming_tables(owner, groups, prefix, inputs, sources, precisions, *, row_start = 0, row_stop = None,
                   group_number = None, arithmetic_dtype=None):
    from common import constants
    from .streaming import _replace_anchor
    if any(value.shape[1] < 2 or value.shape[1] > 16 for value in inputs.values()):
        raise ValueError('Forming market tables require between 2 and 16 columns')
    row_stop = groups[-1][1] if row_stop is None else row_stop
    if not 0 <= row_start < row_stop <= groups[-1][1]:
        raise ValueError('Invalid forming prefix output range')
    source = _AGGREGATE.replace('void aggregate(', 'void aggregate_prefix(')
    source = _replace_anchor(source, 'bounds+group*4', 'bounds+group*6', 'forming aggregate')
    source = _replace_anchor(source, 'real *row=out+group*width;', 'real row[16];', 'forming aggregate')
    source = _replace_anchor(source,
        'if(sources[index]==empty_source || sources[index]==dummy_source) continue;',
        'if(sources[index]!=empty_source && sources[index]!=dummy_source) {', 'forming aggregate')
    source = _replace_anchor(source, '    }\n}\n', '''        }
        if(index-b[0]>=b[5]) {
            real *destination=out+(b[4]+index-b[0]-b[5])*width;
            for(int c=0;c<width;++c) destination[c]=row[c];
        }
    }
}
''', 'forming aggregate')
    body = source
    # A tile still scans the candle's full earlier prefix in the original order;
    # only its requested rows are written. No rounded prefix is summed twice.
    selected_groups = enumerate(groups) if group_number is None else ((group_number, groups[group_number]),)
    selected = [[start + (prefix if number else 0), min(stop, row_stop) + prefix,
        opening, ending - 1, max(start, row_start) - row_start,
        (prefix if number == 0 else 0) + max(0, row_start - start)]
        for number, (start, stop, opening, ending) in selected_groups
        if start < row_stop and stop > row_start]
    bounds = owner._device_values(selected, dtype = torch.int64)
    outputs = {}
    for name, value in inputs.items():
        source = 'typedef ' + ('double' if value.dtype == torch.float64 else 'float') + ' real;\n' + _HEADER + body
        kernel = compile_kernel(source, 'aggregate_prefix', device = owner.device)
        output = value.new_empty((row_stop - row_start, value.shape[1]))
        kernel((len(selected) + 127) // 128, 128,
            (value, sources[name], bounds, output, ctypes.c_int(value.shape[1]), ctypes.c_int(len(selected)),
             ctypes.c_int(('kline', 'depth', 'aggTrade', 'metric').index(name)),
             ctypes.c_int(precisions['quantity']), ctypes.c_int(precisions['quote']),
             ctypes.c_int(constants.FORMATTEDDATATYPE_EMPTY), ctypes.c_int(constants.FORMATTEDDATATYPE_DUMMY)))
        outputs[name] = output
    if arithmetic_dtype is not None and inputs['kline'].dtype!=arithmetic_dtype:
        ordinary = forming_tables(owner,groups,prefix,{'kline':inputs['kline'].to(dtype=arithmetic_dtype)},
            {'kline':sources['kline']},precisions,row_start=row_start,row_stop=row_stop,group_number=group_number)
        carrier = ordinary['kline'].to(dtype=torch.float64)
        carrier[:,2:6] = outputs['kline'][:,2:6]
        outputs['kline'] = carrier
    return outputs
