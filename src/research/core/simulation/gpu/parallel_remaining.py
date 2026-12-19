"""Exact source splits for indicators with inherently ordered state updates.

Only independent arithmetic moves between launches. Floating point additions,
rounded feedback and branch-dependent state transitions keep their serial order.
"""


def adapt_moving_average(analysis, source, *, fields = 1, feedback = False):
    from .streaming import _replace_anchor

    def replace(before, after):
        nonlocal source
        source = _replace_anchor(source, before, after, analysis)

    replace('real width, double *state, int start, int offset)',
            'real width, double *state, int start, int offset, real *scratch)')
    begin = source.index('            bool complete=i+offset>=samples-1;')
    end = source.index('            if (complete) {', begin)
    replace(source[begin:end],
            '            bool complete=scratch[2*N+i]!=0;\n'
            '            real sum=complete?scratch[i]:(real)0,wsum=complete?scratch[N+i]:(real)0;\n')
    if not feedback:
        # Rounding feeds back only for the exponential kind. SMA/WMA sums
        # retain every original operation; round independent outputs later.
        seed = 'average=rounded(kind==1 ? weighted/((real)samples*(samples+1)/2) : simple/samples,digits);'
        if source.count(seed) != 2:
            raise RuntimeError('Moving average CUDA rounding anchors changed: ' + str(analysis))
        source = source.replace(seed, 'average=kind==1 ? weighted/((real)samples*(samples+1)/2) : simple/samples; if(kind==2) average=rounded(average,digits);')
        replace('state[0]=average;', 'state[0]=rounded(average,digits);')
    # Each VOL field owns three scratch vectors and six state scalars.
    suffix = 'state+field*6,start,offset);' if fields > 1 else 'state,start,offset);'
    replace(suffix, suffix[:-2] + (',scratch+field*3*N);' if fields > 1 else ',scratch);'))
    return source
