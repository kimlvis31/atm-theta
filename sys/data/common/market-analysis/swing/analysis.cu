extern "C" __global__ void generate_analysis(INPUTS) {
    if(blockIdx.x || threadIdx.x) return;
    real range=p[0],maximum=NA,minimum=NA,maxTime=NA,minTime=NA,lastTime=NA,lastPrice=NA,lastType=NA;
    bool ready=false,lastHigh=true;
#ifdef ATM_RESEARCH_PARALLEL
    real minThreshold=NA,maxThreshold=NA;
#endif
    for(int i=0;i<N;++i) {
#ifdef ATM_RESEARCH_PARALLEL
        if(stream_start==i) {minThreshold=minimum*((real)1+range);maxThreshold=maximum*((real)1-range);}
#endif
        real high=k[i*KS+3],low=k[i*KS+4],timestamp=k[i*KS];
        if(!ready) {
            if(!isnan(high)&&!isnan(low)) {maximum=high;minimum=low;maxTime=timestamp;minTime=timestamp;ready=true;
#ifdef ATM_RESEARCH_PARALLEL
                minThreshold=scratch[i];maxThreshold=scratch[N+i];
#endif
            }
        } else if(!isnan(high)&&!isnan(low)) {
            if(lastHigh) {
                if(low<minimum) {minimum=low;minTime=timestamp;
#ifdef ATM_RESEARCH_PARALLEL
                    minThreshold=scratch[i];
#endif
                }
#ifdef ATM_RESEARCH_PARALLEL
                else if(minThreshold<high) {
#else
                else if(minimum*((real)1+range)<high) {
#endif
                    lastTime=minTime;lastPrice=minimum;lastType=-1;lastHigh=false;maximum=high;maxTime=timestamp;
#ifdef ATM_RESEARCH_PARALLEL
                    maxThreshold=scratch[N+i];
#endif
                }
            } else {
                if(maximum<high) {maximum=high;maxTime=timestamp;
#ifdef ATM_RESEARCH_PARALLEL
                    maxThreshold=scratch[N+i];
#endif
                }
#ifdef ATM_RESEARCH_PARALLEL
                else if(low<maxThreshold) {
#else
                else if(low<maximum*((real)1-range)) {
#endif
                    lastTime=maxTime;lastPrice=maximum;lastType=1;lastHigh=true;minimum=low;minTime=timestamp;
#ifdef ATM_RESEARCH_PARALLEL
                    minThreshold=scratch[i];
#endif
                }
            }
        }
        out[i]=lastTime;out[N+i]=lastPrice;out[2*N+i]=lastType;
    }
}
