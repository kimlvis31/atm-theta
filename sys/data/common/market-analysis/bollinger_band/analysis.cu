extern "C" __global__ void generate_analysis(INPUTS) {
    if(blockIdx.x || threadIdx.x) return;
    moving_average(k,N,KS,5,(int)p[0],(int)p[1],(int)p[2],true,out,out+N,out+2*N,p[5]);
}
