// Each bin receives contributions in precisely the CPU source order. No atomic
// additions reorder the profile arithmetic. Filtering/peaks remain SciPy CPU.
__device__ double profile_add(double value,int bin,int bins,double weight,double low,double high,double height,int digits) {
    int floorIndex=(int)(low/height),ceilingIndex=(int)(high/height);
    if(floorIndex==ceilingIndex) {
        if(bin==floorIndex && floorIndex<bins) value+=weight;
    } else if(ceilingIndex==floorIndex+1) {
        double density=weight/(high-low),center=decimal_round(ceilingIndex*height,digits);
        if(bin==floorIndex && floorIndex<bins) value+=density*(center-low);
        if(bin==ceilingIndex && ceilingIndex<bins) value+=density*(high-center);
    } else {
        double density=weight/(high-low);
        if(bin==floorIndex) value+=density*(decimal_round((floorIndex+1)*height,digits)-low);
        if(floorIndex+1<=bin && bin<ceilingIndex && bin<bins) value+=density*height;
        if(bin==ceilingIndex && ceilingIndex<bins) value+=density*(high-decimal_round(ceilingIndex*height,digits));
    }
    return value<0?0:value;
}
extern "C" __global__ void update_ivp_profile(const double *klines,const double *previous,double *output,
                                              int index,int stride,int samples,int bins,int previousBins,
                                              double height,double oldHeight,int digits,int mode,double decay) {
    int bin=blockIdx.x*blockDim.x+threadIdx.x;
    if(bin>=bins) return;
    double value=0;
    if(mode==0) {
        for(int j=0;j<samples;++j) {
            int row=(index-j)*stride;
            value=profile_add(value,bin,bins,klines[row+7],klines[row+4],klines[row+3],height,digits);
        }
    } else {
        if(mode==1) value=previous[bin];
        else for(int j=0;j<previousBins;++j) {
            double low=decimal_round(oldHeight*j,digits),high=decimal_round(oldHeight*(j+1),digits);
            value=profile_add(value,bin,bins,previous[j],low,high,height,digits);
        }
        value*=decay;
        int row=index*stride;
        double volume=klines[row+7],low=klines[row+4],high=klines[row+3];
        if(!isnan(volume)&&!isnan(low)&&!isnan(high)) value=profile_add(value,bin,bins,volume,low,high,height,digits);
    }
    output[bin]=value;
}
