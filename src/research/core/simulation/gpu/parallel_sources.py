"""Split independent work out of canonical simulation continuation sources.

Every replacement is guarded by an exact source anchor. Stateful arithmetic is
reused from the scalar implementation, rather than maintained as another copy.
"""


def build_source(analysis, path):
    from .streaming import _continuation_source, _replace_anchor
    source = _continuation_source(analysis)

    def replace(before, after):
        nonlocal source
        source = _replace_anchor(source, before, after, analysis)

    replace('void generate_analysis(', 'void parallel_recurrence(')
    start = 'start' if analysis in ('BOL', 'SMA', 'EMA', 'WMA', 'VOL') else 'stream_start'
    replace(f'INPUTS, double *state, int {start}, int offset)',
            f'INPUTS, double *state, int {start}, int offset, real *scratch)')
    if analysis in ('NES', 'WOI'):
        raw = ('        real buy=a[i*AS+6],sell=a[i*AS+7];\n'
               '        real value=isnan(buy)||isnan(sell) ? NA : buy-sell;\n'
               '        out[i]=value;') if analysis == 'NES' else (
               '        real value=imbalance(d,DS,i,false);\n        out[i]=value;')
        replace(raw, '        real value=out[i];')
        replace('out[3*N+i]=relative(average,absolute);', '')
    elif analysis == 'DMIxADX':
        replace('real plus,minus,range;directional_ticks(k,KS,i,&plus,&minus,&range,(int)p[2]);',
                'real plus=scratch[i],minus=scratch[N+i],range=scratch[2*N+i];')
        replace('real jp,jm,jr;directional_ticks(k,KS,i-j,&jp,&jm,&jr,(int)p[2]);',
                'real jp=scratch[i-j],jm=scratch[N+i-j],jr=scratch[2*N+i-j];')
        replace('out[4*N+i]=relative(value,absolute);', '')
    elif analysis == 'MMACD':
        replace('        for(int j=0;j<nMAs;++j) values[j]=close_ema(k,KS,i,(int)p[5+j],digits,values[j],&ready[j],offset);', '')
        begin = source.index('        real mmacd=NA;')
        end = source.index('        if((i+offset)<maxSamples+signalSamples-1)', begin)
        replace(source[begin:end], '        real mmacd=out[i];\n')
        # The independent MA stage owns these state slots. Signal/absolute
        # recurrence owns only slots 0..2, including on the first warmup call.
        for index in range(10):
            for name, slot in ((f'values[{index}]', 3 + index), (f'ready[{index}]', 13 + index)):
                replace(f'{name}=state[{slot}];', '')
                replace(f'state[{slot}]={name};', '')
        replace('out[4*N+i]=relative(delta,absolute);', '')
    elif analysis == 'BOL':
        replace('real width, double *state, int start, int offset)',
                'real width, double *state, int start, int offset, real *flags)')
        begin = source.index('        if (low!=0) {')
        end = source.index('\n    }\n', begin)
        replace(source[begin:end], '        if (low!=0) flags[i]=ready ? (real)1 : (real)0;')
        replace('p[5],state,start,offset);', 'p[5],state,start,offset,scratch);')
    else:
        raise ValueError('Unknown legacy parallel continuation: ' + str(analysis))
    return source + '\n' + path.read_text(encoding = 'utf-8')


def build_hook_source(analysis, path):
    """Enable module-owned compile-time hooks with the common continuation ABI.

    These two replacements adapt the entry-point ABI only. Indicator arithmetic
    and stage implementations stay in the indicator's own CUDA files. A plugin
    can also return standalone CUDA in build_parallel_source(), bypassing this
    helper and the legacy source assembly entirely.
    """
    from .streaming import _continuation_source, _replace_anchor
    source = _continuation_source(analysis)
    source = _replace_anchor(source, 'void generate_analysis(', 'void parallel_recurrence(', analysis)
    source = _replace_anchor(source, 'INPUTS, double *state, int stream_start, int offset)',
        'INPUTS, double *state, int stream_start, int offset, real *scratch)', analysis)
    return '#define ATM_RESEARCH_PARALLEL\n' + source + '\n' + path.read_text(encoding = 'utf-8')


def build_moving_average_source(analysis, path, *, fields = 1, feedback = False):
    """Legacy adapter for the common moving_average helper in _HEADER.

    This shared helper predates plugin-owned source builders. Its guarded
    substitutions preserve the original window sums and rounded EMA feedback.
    New plugins may supply standalone CUDA instead of using this adapter.
    """
    from .streaming import _continuation_source, _replace_anchor
    from .parallel_remaining import adapt_moving_average
    source = _continuation_source(analysis)
    source = _replace_anchor(source, 'void generate_analysis(', 'void parallel_recurrence(', analysis)
    source = _replace_anchor(source, 'INPUTS, double *state, int start, int offset)',
        'INPUTS, double *state, int start, int offset, real *scratch)', analysis)
    source = adapt_moving_average(analysis, source, fields = fields, feedback = feedback)
    return source + '\n' + path.read_text(encoding = 'utf-8')
