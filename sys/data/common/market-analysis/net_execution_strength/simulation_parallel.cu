#define STREAM_INPUTS INPUTS, double *state, int stream_start, int offset, real *scratch
extern "C" __global__ void parallel_prepare(STREAM_INPUTS) {
    int i=stream_start+blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N) return;
    real buy=a[i*AS+6],sell=a[i*AS+7];
    out[i]=isnan(buy)||isnan(sell) ? NA : buy-sell;
}
extern "C" __global__ void parallel_finalize(STREAM_INPUTS) {
    int i=stream_start+blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N) return;
    out[3*N+i]=relative(out[N+i],out[2*N+i]);
}
