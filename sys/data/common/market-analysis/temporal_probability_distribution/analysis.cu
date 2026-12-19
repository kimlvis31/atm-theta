extern "C" __global__ void generate_analysis(INPUTS) {
    if(blockIdx.x || threadIdx.x) return;
    int view=(int)p[0],samples=(int)p[1],maSamples=(int)p[2];
    int seed=view+samples+maSamples-2;
    real increase=0,decrease=0,value=NA,absolute=NA,alpha=(real)2/(maSamples+1),absAlpha=(real)2/(maSamples*10+1);
    for(int i=0;i<N;++i) {
#ifdef ATM_RESEARCH_PARALLEL
        real delta=out[i];
#else
        real current=k[i*KS+5],before=i>=view?k[(i-view)*KS+5]:NA;
        real delta=isnan(current)||isnan(before)?NA:current/before-(real)1;
        out[i]=delta;
#endif
        if(!isnan(delta)) {if(delta<0) decrease+=fabs(delta);else if(delta>0) increase+=fabs(delta);}
        real expired=i>=samples?out[i-samples]:NA;
        if(!isnan(expired)) {if(expired<0) decrease-=fabs(expired);else if(expired>0) increase-=fabs(expired);}
        real bias=i<view+samples-1?NA:(increase-decrease)/samples;
        out[N+i]=increase;out[2*N+i]=decrease;out[3*N+i]=bias;
        real previous=value;
        if(i==seed) {
            real sum=0;
            for(int j=1;j<maSamples;++j) sum+=out[3*N+i-j];
            value=rounded((sum+bias)/maSamples,5);
        } else if(i>seed) value=rounded(bias*alpha+previous*((real)1-alpha),5);
        absolute=absolute_ma(value,previous,absolute,absAlpha);
        out[4*N+i]=value;out[5*N+i]=absolute;
#ifndef ATM_RESEARCH_PARALLEL
        out[6*N+i]=relative(value,absolute);
#endif
    }
}
