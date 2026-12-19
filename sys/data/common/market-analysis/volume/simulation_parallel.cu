// Candidate seeds keep serial summation order, independently for each field.
#define STREAM_INPUTS INPUTS, double *state, int stream_start, int offset, real *scratch
extern "C" __global__ void parallel_prepare(STREAM_INPUTS) {
    int index=blockIdx.x*blockDim.x+threadIdx.x,count=N-stream_start;
    int i=stream_start+index%count,field=index/count;
    if(i>=N || field>=4) return;
    scratch+=field*3*N;state+=field*6;
    int samples=(int)p[0],column=7+field;
    scratch[2*N+i]=0;
    if(i+offset<samples-1) return;
    bool candidate=(i==stream_start && !state[5]) || i+offset==samples-1;
    if(i>0 && isnan(k[(i-1)*KS+column])) candidate=true;
    if(i>=samples && isnan(k[(i-samples)*KS+column])) candidate=true;
    if(i>samples && isnan(k[(i-samples-1)*KS+column])) candidate=true;
    if(!candidate) return;
    real sum=0,wsum=0,sumCorrection=0,weightedCorrection=0;
    for(int j=0;j<samples;++j) {
        real value=k[(i-j)*KS+column];
        if(isnan(value)) return;
        python_sum_add(&sum,&sumCorrection,value);
        python_sum_add(&wsum,&weightedCorrection,value*(samples-j));
    }
    scratch[i]=python_sum_result(sum,sumCorrection);
    scratch[N+i]=python_sum_result(wsum,weightedCorrection);scratch[2*N+i]=1;
}
extern "C" __global__ void parallel_finalize(STREAM_INPUTS) {
    int index=blockIdx.x*blockDim.x+threadIdx.x,count=N-stream_start;
    int i=stream_start+index%count,field=index/count;
    if(i>=N || field>=4 || (int)p[1]==2) return;
    int digits=(field==0 || field==2) ? (int)p[3] : (int)p[4];
    out[field*N+i]=rounded(out[field*N+i],digits);
}
