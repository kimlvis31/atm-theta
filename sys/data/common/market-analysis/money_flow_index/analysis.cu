extern "C" __global__ void generate_analysis(INPUTS) {
    if(blockIdx.x || threadIdx.x) return;
    int samples=(int)p[0];
    real absAlpha=(real)2/(samples*10+1),previous=NA,absolute=NA;
    for(int i=0;i<N;++i) {
        real tp=typical_price(k,KS,i),flow=tp*k[i*KS+7];
        real value=money_flow(k,KS,i,samples);
        absolute=absolute_ma(isnan(value)?NA:value-(real)0.5,isnan(previous)?NA:previous-(real)0.5,absolute,absAlpha);
        out[i]=tp; out[N+i]=flow; out[2*N+i]=value; out[3*N+i]=absolute;
        out[4*N+i]=relative(isnan(value)?NA:value-(real)0.5,absolute);
        previous=value;
    }
}
