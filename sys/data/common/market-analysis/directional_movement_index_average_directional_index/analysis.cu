extern "C" __global__ void generate_analysis(INPUTS) {
    if(blockIdx.x || threadIdx.x) return;
    int samples=(int)p[0];
    real alpha=(real)2/(samples*10+1),plusSum=NA,minusSum=NA,rangeSum=NA,adx=NA,previous=NA,absolute=NA;
    for(int i=0;i<N;++i) {
        real plus,minus,range;directional_ticks(k,KS,i,&plus,&minus,&range,(int)p[2]);
        if(i==samples) {
            plusSum=0;minusSum=0;rangeSum=0;
            for(int j=0;j<samples;++j) {
                real jp,jm,jr;directional_ticks(k,KS,i-j,&jp,&jm,&jr,(int)p[2]);
                if(!isnan(jr)) {plusSum+=jp;minusSum+=jm;rangeSum+=jr;}
            }
        } else if(i>samples) {
            plusSum=plusSum-plusSum/samples;minusSum=minusSum-minusSum/samples;rangeSum=rangeSum-rangeSum/samples;
            if(!isnan(range)) {plusSum+=plus;minusSum+=minus;rangeSum+=range;}
        }
        real diPlus=NA,diMinus=NA,dx=NA;
        if(i>=samples) {
            diPlus=rangeSum==0 ? (real)0 : plusSum/rangeSum;
            diMinus=rangeSum==0 ? (real)0 : minusSum/rangeSum;
            dx=diPlus+diMinus==0 ? (real)0 : fabs(diPlus-diMinus)/(diPlus+diMinus);
        }
        out[i]=dx;
        if(i==samples*2-1) {
            real sum=0,correction=0;
            for(int j=1;j<samples;++j) python_sum_add(&sum,&correction,out[i-j]);
            adx=(dx+python_sum_result(sum,correction))/samples;
        } else if(i>samples*2-1) adx=(adx*(samples-1)+dx)/samples;
        real value=isnan(adx)||isnan(diPlus)||isnan(diMinus) ? NA : (diPlus-diMinus)*adx;
        absolute=absolute_ma(value,previous,absolute,alpha);previous=value;
        out[N+i]=adx;out[2*N+i]=value;out[3*N+i]=absolute;out[4*N+i]=relative(value,absolute);
    }
}
