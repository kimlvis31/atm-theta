"""Group canonical continuation kernels without copying indicator arithmetic.

The first nine descriptor slots retain the original batch ABI. Slots 9..14
hold depth, aggTrade, metric pointers followed by their respective strides.
Each descriptor addresses a disjoint output/state/scratch allocation.
"""

from .plugins import get_plugin


BATCH_CODES = frozenset(('MFI', 'NES', 'WOI', 'DMIxADX', 'MMACD', 'MST',
                         'STS', 'PSAR', 'SWING', 'TPD'))


_LOAD_JOB = '''
    const long long *info=jobs+job*15;
    const KREAL *k=reinterpret_cast<const KREAL *>(info[0]);
    real *out=reinterpret_cast<real *>(info[1]);
    double *state=reinterpret_cast<double *>(info[2]);
    const real *parameters=reinterpret_cast<const real *>(info[3]);
    int bars=(int)info[4],stride=(int)info[5];
    real *scratch=reinterpret_cast<real *>(info[8]);
    const real *d=reinterpret_cast<const real *>(info[9]);
    const real *a=reinterpret_cast<const real *>(info[10]);
    const real *m=reinterpret_cast<const real *>(info[11]);
'''

_CALL_INPUTS = ('k,d,a,m,out,bars,stride,(int)info[12],(int)info[13],'
                '(int)info[14],parameters,state,(int)info[6],(int)info[7]')


def _parallel_source(code, plugin):
    builder = getattr(plugin, 'build_parallel_source', None)
    if builder is not None:
        return builder()
    path = plugin.PATH / plugin.PARALLEL['source']
    if code in ('MFI', 'STS'):
        # Match ParallelIndicatorKernel's standalone source assembly. Only
        # the continuation helper ABI/warmup offset changes in this header.
        from .tick_inputs import indicator_header
        header = indicator_header(code).replace('int i,int samples)', 'int i,int samples,int offset=0)')
        header = header.replace('real previous,bool *ready)', 'real previous,bool *ready,int offset=0)')
        header = header.replace('if(i<samples)', 'if(i+offset<samples)').replace('if(i<samples-1)', 'if(i+offset<samples-1)')
        return header + path.read_text(encoding='utf-8')
    from .parallel_sources import build_source
    return build_source(code, path)


def _device_stage(source, name, code, launch=None):
    """Adapt one guarded entry point, leaving all arithmetic text intact."""
    from .streaming import _replace_anchor
    marker = 'extern "C" __global__ void ' + name + '('
    source = _replace_anchor(source, marker, '__device__ void ' + name + '(', code)
    begin = source.index('__device__ void ' + name + '(')
    opening = source.index('{', begin)
    # Preprocessor alternatives can both open the same logical block (SWING).
    # Bound this entry by the next kernel rather than parsing inactive braces.
    end = source.find('extern "C" __global__ void ', opening)
    if end < 0:
        end = len(source)
    function = source[begin:end]
    signature, body = function[:opening-begin], function[opening-begin:]
    if 'STREAM_INPUTS)' not in signature:
        signature = _replace_anchor(signature, ')', ', int batch_index)', code)
    if launch in (None, 'serial'):
        body = _replace_anchor(body, 'if(blockIdx.x || threadIdx.x) return;', '', code)
    elif launch in ('ten', 'four'):
        body = _replace_anchor(body, 'if(threadIdx.x) return;', '', code)
        body = _replace_anchor(body, 'blockIdx.x', 'batch_index', code)
    elif launch in ('bars', 'allbars', 'fields'):
        body = _replace_anchor(body, 'blockIdx.x*blockDim.x+threadIdx.x', 'batch_index', code)
    else:
        raise ValueError('Unknown batch stage schedule: ' + str(launch))
    return source[:begin] + signature + body + source[end:]


def _wrapper(name, launch=None):
    if launch is None:
        signature = 'const long long *jobs, int count'
    else:
        signature = 'const long long *jobs, const long long *tiles, int count'
    if launch in (None, 'serial'):
        select = '''
    int job=blockIdx.x*blockDim.x+threadIdx.x,index=0;
    if(job>=count) return;
'''
    else:
        select = '''
    if(blockIdx.x>=count) return;
    int job=(int)tiles[blockIdx.x*2];
    int index=(int)tiles[blockIdx.x*2+1];
'''
        if launch in ('ten', 'four'):
            select += '    if(threadIdx.x) return;\n'
        else:
            select += '    index+=threadIdx.x;\n'
    kernel = 'indicator_batch' if launch is None else 'indicator_batch_' + name
    arguments = _CALL_INPUTS + (',index' if launch is None else ',scratch,index')
    return ('\nextern "C" __global__ void ' + kernel + '(' + signature + ') {' +
            select + _LOAD_JOB + '    ' + name + '(' + arguments + ');\n}\n')


def build_batch_source(code, *, parallel=False):
    """Return a dedicated grouped kernel using canonical serial/parallel math.

    Bar tile indices are start-relative, allbars indices are absolute, and
    ten/four indices select an independent MA/component within one job. Serial
    stages consume one descriptor per thread and do not read the tile mapping.
    """
    if code not in BATCH_CODES:
        raise ValueError('Unsupported grouped indicator source: ' + str(code))
    plugin = get_plugin(code)
    if not parallel:
        from .streaming import _continuation_source, _replace_anchor
        source = _continuation_source(code)
        source = _replace_anchor(source, 'extern "C" __global__ void generate_analysis(',
                                 'extern "C" __global__ void batch_one(', code)
        return _device_stage(source, 'batch_one', code) + _wrapper('batch_one')
    from .streaming import _replace_anchor
    source = _parallel_source(code, plugin)
    source = _replace_anchor(source,
        '#define STREAM_INPUTS INPUTS, double *state, int stream_start, int offset, real *scratch',
        '#define STREAM_INPUTS INPUTS, double *state, int stream_start, int offset, real *scratch, int batch_index', code)
    wrappers = []
    for name, launch in zip(plugin.PARALLEL['stages'], plugin.PARALLEL['launches']):
        source = _device_stage(source, name, code, launch)
        wrappers.append(_wrapper(name, launch))
    return source + ''.join(wrappers)
