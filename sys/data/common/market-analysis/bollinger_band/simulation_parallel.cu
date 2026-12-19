// MA and ready flags come from the canonical moving-average continuation.
// Each window sums squares in its original order; missing windows preserve the
// previous lower/upper values in the short final recurrence, including NaNs.
#define STREAM_INPUTS INPUTS, double *state, int stream_start, int offset, real *scratch
extern "C" __global__ void parallel_deviation(STREAM_INPUTS) {
    int i=stream_start+blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N || scratch[i]==0) return;
    int samples=(int)p[0],digits=(int)p[2];
    real average=out[i],width=p[5],squares=0,squareCorrection=0;
    for(int j=0;j<samples;++j) {real delta=k[(i-j)*KS+5]-average;python_sum_add(&squares,&squareCorrection,pow(delta,(real)2));}
    squares=python_sum_result(squares,squareCorrection);
    real deviation=sqrt(squares/samples);
    out[N+i]=rounded(average-deviation*width,digits);out[2*N+i]=rounded(average+deviation*width,digits);
}
extern "C" __global__ void parallel_fill(STREAM_INPUTS) {
    if(blockIdx.x || threadIdx.x) return;
    real lower=state[3],upper=state[4];
    for(int i=stream_start;i<N;++i) {
        if(scratch[i]!=0) {lower=out[N+i];upper=out[2*N+i];}
        out[N+i]=lower;out[2*N+i]=upper;
    }
    state[3]=lower;state[4]=upper;
}
