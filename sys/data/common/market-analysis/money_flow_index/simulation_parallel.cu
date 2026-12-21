// Simulation continuation only. Independent raw windows and output ratios run
// in parallel; absolute moving-average arithmetic retains analysis.cu order.
#define STREAM_INPUTS INPUTS, double *state, int stream_start, int offset, real *scratch

extern "C" __global__ void mfi_prepare(STREAM_INPUTS) {
    int i=stream_start+blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N) return;
    int samples=(int)p[0];
    real tp=typical_price(k,KS,i),flow=tp*(real)k[i*KS+7];
    real value=money_flow_ticks(k,KS,i,samples,(int)p[2],offset);
    out[i]=tp;out[N+i]=flow;out[2*N+i]=value;
}

extern "C" __global__ void mfi_recurrence(STREAM_INPUTS) {
    if(blockIdx.x || threadIdx.x) return;
    int samples=(int)p[0];
    real absAlpha=(real)2/(samples*10+1),previous=NA,absolute=NA;
    if(stream_start+offset) {previous=state[0];absolute=state[1];}
    for(int i=stream_start;i<N;++i) {
        real value=out[2*N+i];
        absolute=absolute_ma(isnan(value)?NA:value-(real)0.5,isnan(previous)?NA:previous-(real)0.5,absolute,absAlpha);
        out[3*N+i]=absolute;
        previous=value;
    }
    state[0]=previous;state[1]=absolute;
}

extern "C" __global__ void mfi_finalize(STREAM_INPUTS) {
    int i=stream_start+blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N) return;
    real value=out[2*N+i],absolute=out[3*N+i];
    out[4*N+i]=relative(isnan(value)?NA:value-(real)0.5,absolute);
}
