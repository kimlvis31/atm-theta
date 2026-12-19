extern "C" __global__ void generate_analysis(INPUTS) {
    if(blockIdx.x || threadIdx.x) return;
    real start=p[0],acceleration=p[1],maximum=p[2],direction=NA,af=NA,ep=NA,psar=NA;
    int digits=(int)p[3],mode=0,dcc=0;
    for(int i=0;i<N;++i) {
        real high=k[i*KS+3],low=k[i*KS+4];
        bool reversed=false;
        if(mode==0) {
#ifdef ATM_RESEARCH_PARALLEL
            bool valid=scratch[2*N+i]!=0;
#else
            bool valid=i>=1&&!isnan(high)&&!isnan(low)&&!isnan(k[(i-1)*KS+3])&&!isnan(k[(i-1)*KS+4]);
#endif
            if(!valid) {direction=NA;af=NA;ep=NA;dcc=i==0?0:dcc+1;}
            else {
#ifdef ATM_RESEARCH_PARALLEL
                direction=scratch[3*N+i];af=NA;ep=NA;dcc=0;mode=1;
#else
                real ph=k[(i-1)*KS+3],pl=k[(i-1)*KS+4];
                real up=ph<=high?high-ph:(real)0,down=low<=pl?pl-low:(real)0;
                direction=down<=up?(real)1:(real)0;af=NA;ep=NA;dcc=0;mode=1;
#endif
            }
        } else {
            real ph=k[(i-1)*KS+3],pl=k[(i-1)*KS+4],ph2=k[(i-2)*KS+3],pl2=k[(i-2)*KS+4];
#ifdef ATM_RESEARCH_PARALLEL
            real priorHigh=scratch[i],priorLow=scratch[N+i];
            bool valid=scratch[4*N+i]!=0;
#else
            real priorHigh=fmax(ph,ph2),priorLow=fmin(pl,pl2);
            bool valid=!(isnan(high)||isnan(low)||isnan(ph)||isnan(pl)||isnan(ph2)||isnan(pl2));
#endif
            if(!valid) {
                direction=NA;af=NA;ep=NA;++dcc;mode=0;
            } else if(mode==1) {
                af=start;ep=direction!=0?priorHigh:priorLow;
                psar=direction!=0?priorLow:priorHigh;dcc=0;mode=2;
            } else {
                real oldEP=ep;
                psar=rounded(psar+af*(ep-psar),digits);
                if(direction!=0) {
                    psar=fmin(psar,priorLow);reversed=low<psar;
                    if(ep<high) {ep=high;af=fmin(af+acceleration,maximum);}
                } else {
                    psar=fmax(psar,priorHigh);reversed=psar<high;
                    if(low<ep) {ep=low;af=fmin(af+acceleration,maximum);}
                }
                if(reversed) {direction=direction!=0?(real)0:(real)1;af=start;ep=direction!=0?high:low;dcc=0;psar=oldEP;}
                else ++dcc;
            }
        }
        out[i]=direction;out[N+i]=reversed?(real)1:(real)0;out[2*N+i]=af;out[3*N+i]=ep;out[4*N+i]=psar;out[5*N+i]=(real)dcc;
    }
}
