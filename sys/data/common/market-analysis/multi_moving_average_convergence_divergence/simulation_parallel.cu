// Simulation-only independent MA recurrences and per-bar pair/ratio work.
// Signal/absolute recurrence is reused from the canonical continuation source.
#define STREAM_INPUTS INPUTS, double *state, int stream_start, int offset, real *scratch
extern "C" __global__ void parallel_prepare(STREAM_INPUTS) {
    if(threadIdx.x) return;
    int j=blockIdx.x,nMAs=(int)p[1];
    if(j>=10) return;
    real value=NA;bool ready=false;
    if(j>=nMAs) {
        if(!(stream_start+offset)) {state[3+j]=0;state[13+j]=0;}
        return;
    }
    if(stream_start+offset) {value=state[3+j];ready=state[13+j];}
    for(int i=stream_start;i<N;++i) {
        value=close_ema(k,KS,i,(int)p[5+j],(int)p[4],value,&ready,offset);
        scratch[j*N+i]=value;
    }
    state[3+j]=value;state[13+j]=ready;
}
extern "C" __global__ void parallel_pairs(STREAM_INPUTS) {
    int i=stream_start+blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N) return;
    real mmacd=NA;
    if(i+offset>=(int)p[3]-1) {
        mmacd=0;real correction=0;
        for(int j=0;j<(int)p[2];++j) python_sum_add(&mmacd,&correction,scratch[(int)p[15+j*2]*N+i]-scratch[(int)p[16+j*2]*N+i]);
        mmacd=python_sum_result(mmacd,correction);
    }
    out[i]=mmacd;
}
extern "C" __global__ void parallel_finalize(STREAM_INPUTS) {
    int i=stream_start+blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N) return;
    out[4*N+i]=relative(out[2*N+i],out[3*N+i]);
}
