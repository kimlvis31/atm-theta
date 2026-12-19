// Candidate thresholds depend on raw extrema only. The chronological pivot
// machine continues to select extrema and to emit the last confirmed pivot.
#define STREAM_INPUTS INPUTS, double *state, int stream_start, int offset, real *scratch
extern "C" __global__ void parallel_prepare(STREAM_INPUTS) {
    int i=stream_start+blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N) return;
    scratch[i]=k[i*KS+4]*((real)1+p[0]);
    scratch[N+i]=k[i*KS+3]*((real)1-p[0]);
}
