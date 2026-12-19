// Select CPython's FP64 seed summation without affecting other EMA users.
#define close_ema close_ema_python_sum
extern "C" __global__ void generate_analysis(INPUTS) {
    if(blockIdx.x || threadIdx.x) return;
    int signalSamples=(int)p[0],nMAs=(int)p[1],nPairs=(int)p[2],maxSamples=(int)p[3],digits=(int)p[4];
    real values[10];bool ready[10];
    for(int j=0;j<nMAs;++j) {values[j]=NA;ready[j]=false;}
    real signal=NA,previous=NA,absolute=NA,alpha=(real)2/(signalSamples+1),absAlpha=(real)2/(maxSamples+1);
    for(int i=0;i<N;++i) {
        for(int j=0;j<nMAs;++j) values[j]=close_ema(k,KS,i,(int)p[5+j],digits,values[j],&ready[j]);
        real mmacd=NA;
        if(i>=maxSamples-1) {
            mmacd=0;real correction=0;
            for(int j=0;j<nPairs;++j) python_sum_add(&mmacd,&correction,values[(int)p[15+j*2]]-values[(int)p[16+j*2]]);
            mmacd=python_sum_result(mmacd,correction);
        }
        if(i<maxSamples+signalSamples-1) signal=NA;
        else signal=isnan(signal) ? mmacd : mmacd*alpha+signal*((real)1-alpha);
        real delta=isnan(signal) ? NA : mmacd-signal;
        absolute=absolute_ma(delta,previous,absolute,absAlpha);previous=delta;
        out[i]=mmacd;out[N+i]=signal;out[2*N+i]=delta;out[3*N+i]=absolute;out[4*N+i]=relative(delta,absolute);
    }
}
