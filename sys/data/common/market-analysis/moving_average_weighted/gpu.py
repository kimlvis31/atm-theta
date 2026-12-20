"""Research CUDA registration; canonical indicator arithmetic stays in analysis.cu."""

CODE = 'WMA'

def _fp16_source(source, *, kind):
    from research.core.simulation.gpu.analysis_fp16_sources import fp16_source
    source=_direct_window_source(source,kind)
    return fp16_source(source,kind=kind)

FP16_SOURCE = _fp16_source


_FP16_WINDOW = r'''
// Each window starts from zero: no rounded subtract/add recurrence can drift
// across bars. real arithmetic is the selected scaled native-half wrapper.
__device__ bool theta_wma_fp16_sum(const real* data,int stride,int column,
    int i,int samples,int global_index,real* simple,real* weighted) {
    *simple=NA;*weighted=NA;
    if(global_index<samples-1||i<samples-1) return false;
    real sum=0,wsum=0;
    for(int j=0;j<samples;++j) {
        real value=data[(i-j)*stride+column];
        if(isnan(value)) return false;
        sum+=value;
        wsum+=value*(samples-j);
    }
    *simple=sum;*weighted=wsum;
    return true;
}
__device__ real theta_wma_fp16_window(const real* data,int stride,int column,
    int i,int samples,int global_index,int digits,real* simple,real* weighted,bool* ready) {
    *ready=theta_wma_fp16_sum(data,stride,column,i,samples,global_index,simple,weighted);
    if(*ready) return rounded(*weighted/((real)samples*(samples+1)/2),digits);
    // Canonical WMA retains the preceding average for the first missing bar
    // after a complete window, then waits for a complete new window.
    if(i>=samples&&global_index>=samples&&isnan(data[i*stride+column])) {
        real previous_sum=NA,previous_weighted=NA;
        if(theta_wma_fp16_sum(data,stride,column,i-1,samples,global_index-1,
                             &previous_sum,&previous_weighted))
            return rounded(previous_weighted/((real)samples*(samples+1)/2),digits);
    }
    return NA;
}
'''


def _replace_function_body(source,name,body):
    import re
    mask=re.sub(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"',
                lambda match:' '*len(match.group()),source)
    matches=list(re.finditer(r'\bvoid\s+'+re.escape(name)+r'\s*\(',mask))
    if len(matches)!=1:
        raise ValueError('WMA FP16 source requires one '+name+' function')
    begin=mask.find('{',matches[0].end())
    if begin<0:
        raise ValueError('WMA FP16 function body is missing: '+name)
    depth=1
    end=begin+1
    while end<len(mask) and depth:
        depth+=(mask[end]=='{')-(mask[end]=='}')
        end+=1
    if depth:
        raise ValueError('WMA FP16 function body is unbalanced: '+name)
    return source[:begin]+'{\n'+body+'\n}'+source[end:]


def _direct_window_source(source,kind):
    anchor='__device__ void moving_average('
    if source.count(anchor)!=1:
        raise ValueError('WMA FP16 moving-average source layout changed')
    signature=source[source.index(anchor):source.index('{',source.index(anchor))]
    stateful='double *state' in signature
    if kind=='parallel':
        if not stateful or 'real *scratch' not in signature:
            raise ValueError('WMA FP16 parallel source requires its original scratch/state ABI')
        # Independent windows execute across bars in prepare. The recurrence
        # only preserves the same six final state fields; finalize does not
        # round again, so every execution path applies decimal rounding once.
        source=_replace_function_body(source,'parallel_prepare',r'''
    int i=stream_start+blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N) return;
    real simple=NA,weighted=NA;bool ready=false;
    out[i]=theta_wma_fp16_window(k,KS,5,i,(int)p[0],i+offset,(int)p[2],
                                &simple,&weighted,&ready);
    scratch[i]=simple;scratch[N+i]=weighted;scratch[2*N+i]=(real)ready;
''')
        source=_replace_function_body(source,'parallel_finalize','')
        body=r'''
    if(N>start) {
        state[0]=output[N-1];state[1]=scratch[N-1];state[2]=scratch[2*N-1];
        state[3]=NA;state[4]=NA;state[5]=scratch[3*N-1];
    }
'''
    else:
        begin='start' if stateful else '0'
        origin='offset' if stateful else '0'
        body='''
    real average=NA,simple=NA,weighted=NA;bool ready=false;
    for(int i=BEGIN;i<N;++i) {
        average=theta_wma_fp16_window(data,stride,column,i,samples,i+ORIGIN,digits,
                                     &simple,&weighted,&ready);
        output[i]=average;
    }
'''.replace('BEGIN',begin).replace('ORIGIN',origin)
        if stateful:
            body+='''
    if(N>start) {
        state[0]=average;state[1]=simple;state[2]=weighted;
        state[3]=NA;state[4]=NA;state[5]=ready;
    }
'''
    source=_replace_function_body(source,'moving_average',body)
    return source.replace(anchor,_FP16_WINDOW+'\n'+anchor,1)

FIELDS = ('WMA',)
REQUIRED = ('kline',)
STATE = ()
MOVING_AVERAGE = True
STATE_SIZE = 6
PARALLEL = {'source': 'simulation_parallel.cu', 'scratch': 3, 'stages': ('parallel_prepare', 'parallel_recurrence', 'parallel_finalize'), 'launches': ('bars', 'serial', 'bars')}
SOURCE_REPLACEMENTS = ()


def lookback(parameters):
    return parameters.get('nSamples', 2) + 1

PREVIEW_FIELDS = 1


def build_parallel_source():
    from research.core.simulation.gpu.parallel_sources import build_moving_average_source
    return build_moving_average_source(CODE, PATH / PARALLEL['source'])
