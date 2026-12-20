extern "C" __global__ void generate_analysis(INPUTS) {
    if(blockIdx.x || threadIdx.x) return;
    int samples=(int)p[0];
    real alpha=(real)2/(samples+1),absAlpha=(real)2/(samples*10+1);
    real average=NA,absolute=NA;
    bool ready=false;
    for(int i=0;i<N;++i) {
        real value=imbalance(d,DS,i,false);
        out[i]=value;
        real previous=average;
        if(!ready) {
            bool complete=i>=samples-1;
            real sum=0,correction=0;
            if(complete) for(int j=0;j<samples;++j) {
                real raw=out[i-j];
                if(isnan(raw)) {complete=false;break;}
                python_sum_add(&sum,&correction,raw);
            }
            average=complete ? rounded(python_sum_result(sum,correction)/samples,(int)p[4]) : NA;
            if(complete) ready=true;
        } else if(!isnan(value)) average=rounded(value*alpha+previous*((real)1-alpha),(int)p[4]);
        absolute=absolute_ma(average,previous,absolute,absAlpha);
        out[N+i]=average; out[2*N+i]=absolute; out[3*N+i]=relative(average,absolute);
    }
}
