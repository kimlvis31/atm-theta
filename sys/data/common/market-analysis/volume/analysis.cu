extern "C" __global__ void generate_analysis(INPUTS) {
    int field=blockIdx.x*blockDim.x+threadIdx.x;
    if(field>=4) return;
    int digits=(field==0 || field==2) ? (int)p[3] : (int)p[4];
    moving_average(k,N,KS,7+field,(int)p[0],(int)p[1],digits,true,out+field*N,0,0,0);
}
