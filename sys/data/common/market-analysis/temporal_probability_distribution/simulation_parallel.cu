#define STREAM_INPUTS INPUTS, double *state, int stream_start, int offset, real *scratch
extern "C" __global__ void parallel_prepare(STREAM_INPUTS) {
    int i=stream_start+blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N) return;
    int view=(int)p[0];
    real current=k[i*KS+5],before=i+offset>=view?k[(i-view)*KS+5]:NA;
    out[i]=isnan(current)||isnan(before)?NA:current/before-(real)1;
}
extern "C" __global__ void parallel_finalize(STREAM_INPUTS) {
    int i=stream_start+blockIdx.x*blockDim.x+threadIdx.x;
    if(i<N) out[6*N+i]=relative(out[4*N+i],out[5*N+i]);
}
