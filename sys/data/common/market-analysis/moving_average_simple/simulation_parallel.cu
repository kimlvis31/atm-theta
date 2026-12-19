// Only possible initialization/recovery windows are scanned. Each candidate
// retains the canonical newest-to-oldest sum order, including weighted sums.
#define STREAM_INPUTS INPUTS, double *state, int stream_start, int offset, real *scratch
extern "C" __global__ void parallel_prepare(STREAM_INPUTS) {
    int i=stream_start+blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N) return;
    int samples=(int)p[0];
    scratch[2*N+i]=0;
    if(i+offset<samples-1) return;
    bool candidate=(i==stream_start && !state[5]) || i+offset==samples-1;
    if(i>0 && isnan(k[(i-1)*KS+5])) candidate=true;
    if(i>=samples && isnan(k[(i-samples)*KS+5])) candidate=true;
    if(i>samples && isnan(k[(i-samples-1)*KS+5])) candidate=true;
    if(!candidate) return;
    real sum=0,wsum=0,sumCorrection=0,weightedCorrection=0;
    for(int j=0;j<samples;++j) {
        real value=k[(i-j)*KS+5];
        if(isnan(value)) return;
        python_sum_add(&sum,&sumCorrection,value);
        python_sum_add(&wsum,&weightedCorrection,value*(samples-j));
    }
    scratch[i]=python_sum_result(sum,sumCorrection);
    scratch[N+i]=python_sum_result(wsum,weightedCorrection);scratch[2*N+i]=1;
}
extern "C" __global__ void parallel_finalize(STREAM_INPUTS) {
    int i=stream_start+blockIdx.x*blockDim.x+threadIdx.x;
    if(i<N) out[i]=rounded(out[i],(int)p[2]);
}
