extern "C" __global__ void prepare_nna(const real *features,float *prepared,unsigned char *valid,
                                      int count,int fields,int window,int start,const int *normalizations) {
    int row=blockIdx.x*blockDim.x+threadIdx.x;
    if(row>=count) return;
    int first=start+row-window+1;
    bool complete=true;
    for(int field=0;field<fields;++field) {
        double minimum=0,maximum=0,sum=0,absolute=0;
        bool finite=true;
        for(int t=0;t<window;++t) {
            double value=(double)features[(first+t)*fields+field];
            if(isnan(value)||isinf(value)) {finite=false;break;}
            if(t==0) {minimum=value;maximum=value;}
            minimum=fmin(minimum,value);maximum=fmax(maximum,value);sum+=value;absolute=fmax(absolute,fabs(value));
        }
        double offset=0,scale=1;
        int kind=normalizations[field];
        if(kind==1) {offset=minimum;scale=maximum-minimum;}
        else if(kind==2) {
            offset=sum/window;
            double squares=0;
            if(finite) for(int t=0;t<window;++t) {double delta=(double)features[(first+t)*fields+field]-offset;squares+=delta*delta;}
            scale=sqrt(squares/window);
        } else if(kind==3) scale=absolute;
        if(!finite) complete=false;
        for(int t=0;t<window;++t) {
            double raw=(double)features[(first+t)*fields+field];
            float value=!finite||scale==0 ? 0.0f : (float)((raw-offset)/scale);
            if(isnan(value)||isinf(value)) {complete=false;value=0.0f;}
            prepared[(row*window+t)*fields+field]=value;
        }
    }
    valid[row]=complete?1:0;
    // Existing inference rejects nonfinite inputs. Invalid windows use zeros;
    // their model result is discarded by score_nna rather than inventing a score.
    if(!complete) for(int j=0;j<window*fields;++j) prepared[row*window*fields+j]=0.0f;
}
__device__ double nna_score_unrounded(double value,double alpha,int beta) {
    // Python float_pow converts an integer exponent to double before libm pow.
    // Avoid CUDA's integer-exponent overload and its different multiply order.
    return atan(pow(value/alpha,(double)beta))*2.0/3.14159265358979323846;
}
extern "C" __global__ void score_nna(const float *predictions,const unsigned char *valid,score_type *output,
                                    int count,int start,double alpha,int beta) {
    int row=blockIdx.x*blockDim.x+threadIdx.x;
    if(row>=count) return;
    double value=(double)predictions[row]*2.0-1.0;
    if(!valid[row]||isnan(value)||isinf(value)) {output[start+row]=(score_type)nan("");return;}
    double score=fabs(decimal_round(nna_score_unrounded(value,alpha,beta),5));
    output[start+row]=(score_type)(value>=0?score:-score);
}
