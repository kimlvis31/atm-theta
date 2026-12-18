extern "C" __global__ void generate_analysis(INPUTS) {
    if(blockIdx.x || threadIdx.x) return;
    moving_average(k,N,KS,5,(int)p[0],1,(int)p[2],false,out,0,0,0);
}
