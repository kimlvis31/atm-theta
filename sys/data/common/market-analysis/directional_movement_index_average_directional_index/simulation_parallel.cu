#define STREAM_INPUTS INPUTS, double *state, int stream_start, int offset, real *scratch
extern "C" __global__ void parallel_prepare(STREAM_INPUTS) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N) return;
    real plus,minus,range;directional_ticks(k,KS,i,&plus,&minus,&range,(int)p[2]);
    scratch[i]=plus;scratch[N+i]=minus;scratch[2*N+i]=range;
}
extern "C" __global__ void parallel_finalize(STREAM_INPUTS) {
    int i=stream_start+blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N) return;
    out[4*N+i]=relative(out[2*N+i],out[3*N+i]);
}
