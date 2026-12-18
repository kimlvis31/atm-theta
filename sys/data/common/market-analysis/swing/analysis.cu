extern "C" __global__ void generate_analysis(INPUTS) {
    if(blockIdx.x || threadIdx.x) return;
    real range=p[0],maximum=NA,minimum=NA,maxTime=NA,minTime=NA,lastTime=NA,lastPrice=NA,lastType=NA;
    bool ready=false,lastHigh=true;
    for(int i=0;i<N;++i) {
        real high=k[i*KS+3],low=k[i*KS+4],timestamp=k[i*KS];
        if(!ready) {
            if(!isnan(high)&&!isnan(low)) {maximum=high;minimum=low;maxTime=timestamp;minTime=timestamp;ready=true;}
        } else if(!isnan(high)&&!isnan(low)) {
            if(lastHigh) {
                if(low<minimum) {minimum=low;minTime=timestamp;}
                else if(minimum*((real)1+range)<high) {lastTime=minTime;lastPrice=minimum;lastType=-1;lastHigh=false;maximum=high;maxTime=timestamp;}
            } else {
                if(maximum<high) {maximum=high;maxTime=timestamp;}
                else if(low<maximum*((real)1-range)) {lastTime=maxTime;lastPrice=maximum;lastType=1;lastHigh=true;minimum=low;minTime=timestamp;}
            }
        }
        out[i]=lastTime;out[N+i]=lastPrice;out[2*N+i]=lastType;
    }
}
