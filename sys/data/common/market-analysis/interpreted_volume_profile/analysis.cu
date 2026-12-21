// Low precision changes profile arithmetic only; exchange prices remain FP64.
#ifndef IVP_PRECISION
#define IVP_PRECISION 64
#endif
#if IVP_PRECISION == 64
typedef double profile_real;
__device__ double ivp_factor(double x) {return x;}
#else
typedef float profile_real;
__device__ float ivp_factor(double x) {
#if IVP_PRECISION == 16
    return theta_half((float)x);
#else
    return (float)x;
#endif
}
#endif
__device__ profile_real ivp_weight(int j,double sigma) {
#if IVP_PRECISION == 16
    float ratio=theta_half((float)(j/sigma));
    float square=theta_half_mul(ratio,ratio);
    return theta_half(expf(theta_half_mul(-.5f,square)));
#elif IVP_PRECISION == 32
    float ratio=(float)j/(float)sigma;
    return expf(-.5f*ratio*ratio);
#else
    return (profile_real)exp(-.5*(j/sigma)*(j/sigma));
#endif
}
#if IVP_PRECISION == 64
#define IVP_CONTRIBUTION(original,weight,fraction) (original)
#else
#define IVP_CONTRIBUTION(original,weight,fraction) ((weight)*ivp_factor(fraction))
#endif
// Each bin receives contributions in precisely the CPU source order. No atomic
// additions reorder the profile arithmetic. Metadata, filtering and peaks run on CUDA.
__device__ double ivp_floor_divide(double opened,double division) {
    // CPU boundary classification uses float //, whose remainder-based
    // quotient can differ from floor(opened/division) at decimal bin edges.
    // Preserve CPython's quotient reconstruction and integer correction.
    double remainder=fmod(opened,division);
    double quotient=(opened-remainder)/division;
    if(remainder!=0 && ((division<0)!=(remainder<0))) quotient-=1.0;
    if(quotient==0) return copysign(0.0,opened/division);
    double integral=floor(quotient);
    return quotient-integral>0.5?integral+1.0:integral;
}
__device__ profile_real profile_add(profile_real value,int bin,int bins,profile_real weight,double low,double high,double height,int digits) {
    int floorIndex=(int)(low/height),ceilingIndex=(int)(high/height);
    if(floorIndex==ceilingIndex) {
        if(bin==floorIndex && floorIndex<bins) value+=weight;
    } else if(ceilingIndex==floorIndex+1) {
#if IVP_PRECISION == 64
        profile_real density=weight/(profile_real)(high-low);
#endif
        double center=decimal_round(ceilingIndex*height,digits);
        if(bin==floorIndex && floorIndex<bins) value+=IVP_CONTRIBUTION(density*(center-low),weight,(center-low)/(high-low));
        if(bin==ceilingIndex && ceilingIndex<bins) value+=IVP_CONTRIBUTION(density*(high-center),weight,(high-center)/(high-low));
    } else {
#if IVP_PRECISION == 64
        profile_real density=weight/(profile_real)(high-low);
#endif
        if(bin==floorIndex) value+=IVP_CONTRIBUTION(density*(decimal_round((floorIndex+1)*height,digits)-low),weight,(decimal_round((floorIndex+1)*height,digits)-low)/(high-low));
        if(floorIndex+1<=bin && bin<ceilingIndex && bin<bins) value+=IVP_CONTRIBUTION(density*height,weight,height/(high-low));
        if(bin==ceilingIndex && ceilingIndex<bins) value+=IVP_CONTRIBUTION(density*(high-decimal_round(ceilingIndex*height,digits)),weight,(high-decimal_round(ceilingIndex*height,digits))/(high-low));
    }
    return value<0?0:value;
}
// Geometry and contribution expressions depend on the source interval, not
// the destination bin. Share their exact results without reordering a bin's
// source additions or its per-addition nonnegative clamp.
struct IVPContribution {
    int first,last;
    profile_real weight,lower,middle,upper;
};
__device__ IVPContribution ivp_contribution(profile_real weight,double low,double high,double height,int digits) {
    IVPContribution value;
    value.first=(int)(low/height);value.last=(int)(high/height);
    value.weight=weight;value.lower=0;value.middle=0;value.upper=0;
    if(value.first!=value.last) {
#if IVP_PRECISION == 64
        profile_real density=weight/(profile_real)(high-low);
#endif
        if(value.last==value.first+1) {
            double center=decimal_round(value.last*height,digits);
            value.lower=IVP_CONTRIBUTION(density*(center-low),weight,(center-low)/(high-low));
            value.upper=IVP_CONTRIBUTION(density*(high-center),weight,(high-center)/(high-low));
        } else {
            value.lower=IVP_CONTRIBUTION(density*(decimal_round((value.first+1)*height,digits)-low),weight,(decimal_round((value.first+1)*height,digits)-low)/(high-low));
            value.middle=IVP_CONTRIBUTION(density*height,weight,height/(high-low));
            value.upper=IVP_CONTRIBUTION(density*(high-decimal_round(value.last*height,digits)),weight,(high-decimal_round(value.last*height,digits))/(high-low));
        }
    }
    return value;
}
__device__ profile_real ivp_add_contribution(profile_real value,int bin,int bins,const IVPContribution &source) {
    int first=source.first,last=source.last;
    if(first==last) {
        if(bin==first&&first<bins)value+=source.weight;
    } else if(last==first+1) {
        if(bin==first&&first<bins)value+=source.lower;
        if(bin==last&&last<bins)value+=source.upper;
    } else {
        if(bin==first)value+=source.lower;
        if(first+1<=bin&&bin<last&&bin<bins)value+=source.middle;
        if(bin==last&&last<bins)value+=source.upper;
    }
    return value<0?0:value;
}
__device__ void ivp_fill_profile(const double *history,const profile_real *previous,profile_real *current,
    int row,int stride,int samples,int bins,int previous_bins,double division,double old_height,
    int digits,int mode,double decay,IVPContribution *pieces,IVPContribution *addition) {
    if(threadIdx.x==0&&mode!=0) {
        int offset=row*stride;
        double volume=history[offset+7],low=history[offset+4],high=history[offset+3];
        if(!isnan(volume)&&!isnan(low)&&!isnan(high))
            *addition=ivp_contribution(volume,low,high,division,digits);
    }
    if(mode!=1)for(int bin=threadIdx.x;bin<bins;bin+=blockDim.x)current[bin]=0;
    if(mode==1)__syncthreads();
    int count=mode==0?samples:(mode==2?previous_bins:0);
    for(int begin=0;begin<count;begin+=128) {
        int length=min(128,count-begin),source=begin+threadIdx.x;
        if(threadIdx.x<length) {
            if(mode==0) {
                int offset=(row-source)*stride;
                pieces[threadIdx.x]=ivp_contribution(history[offset+7],history[offset+4],history[offset+3],division,digits);
            } else {
                double low=decimal_round(old_height*source,digits),high=decimal_round(old_height*(source+1),digits);
                pieces[threadIdx.x]=ivp_contribution(previous[source],low,high,division,digits);
            }
        }
        __syncthreads();
        for(int bin=threadIdx.x;bin<bins;bin+=blockDim.x) {
            profile_real value=current[bin];
            for(int source=0;source<length;source++)value=ivp_add_contribution(value,bin,bins,pieces[source]);
            current[bin]=value;
        }
        __syncthreads();
    }
    if(mode!=0) {
        int offset=row*stride;
        bool valid=!isnan(history[offset+7])&&!isnan(history[offset+4])&&!isnan(history[offset+3]);
        for(int bin=threadIdx.x;bin<bins;bin+=blockDim.x) {
            profile_real value=(mode==1?previous[bin]:current[bin])*ivp_factor(decay);
            if(valid)value=ivp_add_contribution(value,bin,bins,*addition);
            current[bin]=value;
        }
    }
}
extern "C" __global__ void update_ivp_profile(const double *klines,const profile_real *previous,profile_real *output,
                                              int index,int stride,int samples,int bins,int previousBins,
                                              double height,double oldHeight,int digits,int mode,double decay) {
    int bin=blockIdx.x*blockDim.x+threadIdx.x;
    if(bin>=bins) return;
    profile_real value=0;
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
        value*=ivp_factor(decay);
        int row=index*stride;
        double volume=klines[row+7],low=klines[row+4],high=klines[row+3];
        if(!isnan(volume)&&!isnan(low)&&!isnan(high)) value=profile_add(value,bin,bins,volume,low,high,height,digits);
    }
    output[bin]=value;
}


extern "C" __global__ void ivp_metadata(const double *k, double *meta, int bars, int stride, int samples, int digits, double gamma) {
    if(blockIdx.x || threadIdx.x) return;
    double high=NA,opened=NA,closed=NA,unit=pow(10.,-digits);
    for(int i=0;i<bars;i++) {
        if(!isnan(k[i*stride+2])) opened=k[i*stride+2];
        if(!isnan(k[i*stride+5])) closed=k[i*stride+5];
        if(!isnan(k[i*stride+3]) && (isnan(high)||high<k[i*stride+3])) high=k[i*stride+3];
        meta[i*3]=0;meta[i*3+1]=0;meta[i*3+2]=opened;
        if(i<samples-1 || isnan(high)||isnan(closed)) continue;
        if(high<=0 || closed<=0){meta[i*3+1]=-1;continue;}
        double beta=decimal_round(closed*gamma,digits);
        if(beta<=0){meta[i*3+1]=-1;continue;}
        int oom=(int)floor(log10(high)); int msd=(int)(high/pow(10.,oom));
        if(msd==10){msd=1;oom++;}
        int ceiling=msd+1;if(ceiling==10){ceiling=1;oom++;}
        double top=ceiling*pow(10.,oom);
        double minimum=beta/10.;int lowoom=(int)floor(log10(minimum));int lowmsd=(int)(minimum/pow(10.,lowoom));
        if(lowmsd==10){lowmsd=1;lowoom++;}if(lowmsd==0)lowmsd=1;
        long long units=(long long)(lowmsd*pow(10.,lowoom)/unit);
        double division=decimal_round(unit*(units==0?1:units),digits);
        meta[i*3]=division;meta[i*3+1]=ceil(top/division);
    }
}
// Research continuation only. The existing ivp_metadata entry point above is
// unchanged. Running price metadata must outlive the finite warmup-row tail.
__device__ void ivp_metadata_values(const double *k, double *meta, double *state,
    int bars, int stride, int samples, int digits, double gamma) {

    double high=state[0],opened=state[1],closed=state[2],unit=pow(10.,-digits);
    long long processed=(long long)state[3];
    for(int i=0;i<bars;i++) {
        if(!isnan(k[i*stride+2])) opened=k[i*stride+2];
        if(!isnan(k[i*stride+5])) closed=k[i*stride+5];
        if(!isnan(k[i*stride+3]) && (isnan(high)||high<k[i*stride+3])) high=k[i*stride+3];
        meta[i*3]=0;meta[i*3+1]=0;meta[i*3+2]=opened;
        if(processed+i<samples-1 || isnan(high)||isnan(closed)) continue;
        if(high<=0 || closed<=0){meta[i*3+1]=-1;continue;}
        double beta=decimal_round(closed*gamma,digits);
        if(beta<=0){meta[i*3+1]=-1;continue;}
        int oom=(int)floor(log10(high)); int msd=(int)(high/pow(10.,oom));
        if(msd==10){msd=1;oom++;}
        int ceiling=msd+1;if(ceiling==10){ceiling=1;oom++;}
        double top=ceiling*pow(10.,oom);
        double minimum=beta/10.;int lowoom=(int)floor(log10(minimum));int lowmsd=(int)(minimum/pow(10.,lowoom));
        if(lowmsd==10){lowmsd=1;lowoom++;}if(lowmsd==0)lowmsd=1;
        long long units=(long long)(lowmsd*pow(10.,lowoom)/unit);
        double division=decimal_round(unit*(units==0?1:units),digits);
        meta[i*3]=division;meta[i*3+1]=ceil(top/division);
    }
    state[0]=high;state[1]=opened;state[2]=closed;state[3]=(double)(processed+bars);
}
extern "C" __global__ void ivp_stream_metadata(const double *k,double *meta,double *state,
    int bars,int stride,int samples,int digits,double gamma) {
    if(blockIdx.x||threadIdx.x)return;
    ivp_metadata_values(k,meta,state,bars,stride,samples,digits,gamma);
}
// Keep only the ordered prefix updates on one thread. The three existing
// metadata columns temporarily hold high/closed/opened, then each row computes
// its own logarithms, decimal grid and bin count independently in place.
extern "C" __global__ void ivp_stream_metadata_scan(const double *k,double *meta,double *state,
    int bars,int stride) {
    if(blockIdx.x||threadIdx.x)return;
    double high=state[0],opened=state[1],closed=state[2];
    long long processed=(long long)state[3];
    for(int i=0;i<bars;i++) {
        if(!isnan(k[i*stride+2]))opened=k[i*stride+2];
        if(!isnan(k[i*stride+5]))closed=k[i*stride+5];
        if(!isnan(k[i*stride+3])&&(isnan(high)||high<k[i*stride+3]))high=k[i*stride+3];
        meta[i*3]=high;meta[i*3+1]=closed;meta[i*3+2]=opened;
    }
    state[0]=high;state[1]=opened;state[2]=closed;state[3]=(double)(processed+bars);
}
extern "C" __global__ void ivp_stream_metadata_rows(double *meta,const double *state,
    int bars,int samples,int digits,double gamma) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=bars)return;
    double high=meta[i*3],closed=meta[i*3+1],unit=pow(10.,-digits);
    long long processed=(long long)state[3]-bars;
    meta[i*3]=0;meta[i*3+1]=0;
    if(processed+i<samples-1||isnan(high)||isnan(closed))return;
    if(high<=0||closed<=0){meta[i*3+1]=-1;return;}
    double beta=decimal_round(closed*gamma,digits);
    if(beta<=0){meta[i*3+1]=-1;return;}
    int oom=(int)floor(log10(high));int msd=(int)(high/pow(10.,oom));
    if(msd==10){msd=1;oom++;}
    int ceiling=msd+1;if(ceiling==10){ceiling=1;oom++;}
    double top=ceiling*pow(10.,oom);
    double minimum=beta/10.;int lowoom=(int)floor(log10(minimum));int lowmsd=(int)(minimum/pow(10.,lowoom));
    if(lowmsd==10){lowmsd=1;lowoom++;}if(lowmsd==0)lowmsd=1;
    long long units=(long long)(lowmsd*pow(10.,lowoom)/unit);
    double division=decimal_round(unit*(units==0?1:units),digits);
    meta[i*3]=division;meta[i*3+1]=ceil(top/division);
}
extern "C" __global__ void ivp_filter(const profile_real *profile, profile_real *smooth, int bins, double sigma) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=bins)return;
    int radius=(int)(4.*sigma+.5);profile_real total=0,weight_sum=0;
    for(int j=-radius;j<=radius;j++) {
        profile_real weight=ivp_weight(j,sigma);int source=i+j;
        while(source<0||source>=bins){if(source<0)source=-source-1;else source=2*bins-source-1;}
        total+=profile[source]*weight;weight_sum+=weight;
    }
    smooth[i]=total/weight_sum;
}
extern "C" __global__ void ivp_boundaries(const profile_real *smooth, int *candidates, unsigned char *selected,
    double *output,int bars,int index,int bins,double division,double opened,int digits,
    double prominence,int distance,double height) {
    if(blockIdx.x||threadIdx.x)return;
    double maximum=0;for(int i=0;i<bins;i++)maximum=fmax(maximum,(double)smooth[i]);
    for(int i=0;i<bins;i++)selected[i]=0;
    for(int direction=1;direction>=-1;direction-=2) {
        int count=0;
        for(int i=1;i<bins-1;i++) {
            double value=direction*smooth[i];
            if(value<=direction*smooth[i-1])continue;
            int last=i;while(last+1<bins&&smooth[last+1]==smooth[i])last++;
            if(last==bins-1||value<=direction*smooth[last+1]){i=last;continue;}
            int peak=(i+last)/2;i=last;
            double threshold=direction==1?maximum*height:-maximum*(1.-height);
            if(value>=threshold)candidates[count++]=peak;
        }
        // Greedy peak distance suppression precedes prominence, as in SciPy.
        for(int left=0;left<count;left++) {
            int best=left;
            for(int right=left+1;right<count;right++) {
                if(candidates[right]<0)continue;
                if(candidates[best]<0 || direction*smooth[candidates[right]]>direction*smooth[candidates[best]] ||
                    (smooth[candidates[right]]==smooth[candidates[best]]&&candidates[right]>candidates[best]))best=right;
            }
            int temp=candidates[left];candidates[left]=candidates[best];candidates[best]=temp;
            int peak=candidates[left];if(peak<0)continue;
            for(int right=left+1;right<count;right++)if(candidates[right]>=0&&abs(candidates[right]-peak)<distance)candidates[right]=-1;
            double value=direction*smooth[peak],lowleft=value,lowright=value;
            for(int j=peak-1;j>=0;j--){double v=direction*smooth[j];if(v>value)break;lowleft=fmin(lowleft,v);}
            for(int j=peak+1;j<bins;j++){double v=direction*smooth[j];if(v>value)break;lowright=fmin(lowright,v);}
            double required=maximum*prominence*(direction==1?1.:.5);
            if(value-fmax(lowleft,lowright)>=required)selected[peak]=1;
        }
    }
    int total=0,nearest=-1;double opening_bin=ivp_floor_divide(opened,division);
    for(int i=0;i<bins;i++)if(selected[i]){if(nearest<0&&opening_bin<=i)nearest=total;total++;}
    int upper=nearest<0?total:nearest,lower=upper-5,position=0;
    for(int i=0;i<bins;i++)if(selected[i]) {
        if(position>=lower&&position<lower+5)output[(position-lower)*bars+index]=decimal_round((i+.5)*division,digits);
        if(position>=upper&&position<upper+5)output[(5+position-upper)*bars+index]=decimal_round((i+.5)*division,digits);
        position++;
    }
}

// Streaming helpers mirror the existing entry-point arithmetic verbatim.
__device__ profile_real ivp_profile_value(const double *klines,const profile_real *previous,profile_real *output,
                                              int index,int stride,int samples,int bins,int previousBins,
                                              double height,double oldHeight,int digits,int mode,double decay,int bin) {
    profile_real value=0;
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
        value*=ivp_factor(decay);
        int row=index*stride;
        double volume=klines[row+7],low=klines[row+4],high=klines[row+3];
        if(!isnan(volume)&&!isnan(low)&&!isnan(high)) value=profile_add(value,bin,bins,volume,low,high,height,digits);
    }
    return value;
}
__device__ profile_real ivp_filter_value(const profile_real *profile,int bins,double sigma,int i) {
    int radius=(int)(4.*sigma+.5);profile_real total=0,weight_sum=0;
    for(int j=-radius;j<=radius;j++) {
        profile_real weight=ivp_weight(j,sigma);int source=i+j;
        while(source<0||source>=bins){if(source<0)source=-source-1;else source=2*bins-source-1;}
        total+=profile[source]*weight;weight_sum+=weight;
    }
    return total/weight_sum;
}
// Sigma is fixed throughout a streaming call. Cache the identical FP64
// Gaussian expressions in their original j order, keeping each bin's ordered
// accumulation and final division unchanged.
__device__ profile_real ivp_filter_cached(const profile_real *profile,int bins,int radius,
    const profile_real *weights,profile_real weight_sum,int i) {
    profile_real total=0;
    for(int j=-radius;j<=radius;j++) {
        profile_real weight=weights[j+radius];int source=i+j;
        while(source<0||source>=bins){if(source<0)source=-source-1;else source=2*bins-source-1;}
        total+=profile[source]*weight;
    }
    return total/weight_sum;
}
__device__ void ivp_boundary_values(const profile_real *smooth, int *candidates, unsigned char *selected,
    double *output,int bars,int index,int bins,double division,double opened,int digits,
    double prominence,int distance,double height) {
    double maximum=0;for(int i=0;i<bins;i++)maximum=fmax(maximum,(double)smooth[i]);
    for(int i=0;i<bins;i++)selected[i]=0;
    for(int direction=1;direction>=-1;direction-=2) {
        int count=0;
        for(int i=1;i<bins-1;i++) {
            double value=direction*smooth[i];
            if(value<=direction*smooth[i-1])continue;
            int last=i;while(last+1<bins&&smooth[last+1]==smooth[i])last++;
            if(last==bins-1||value<=direction*smooth[last+1]){i=last;continue;}
            int peak=(i+last)/2;i=last;
            double threshold=direction==1?maximum*height:-maximum*(1.-height);
            if(value>=threshold)candidates[count++]=peak;
        }
        // Greedy peak distance suppression precedes prominence, as in SciPy.
        for(int left=0;left<count;left++) {
            int best=left;
            for(int right=left+1;right<count;right++) {
                if(candidates[right]<0)continue;
                if(candidates[best]<0 || direction*smooth[candidates[right]]>direction*smooth[candidates[best]] ||
                    (smooth[candidates[right]]==smooth[candidates[best]]&&candidates[right]>candidates[best]))best=right;
            }
            int temp=candidates[left];candidates[left]=candidates[best];candidates[best]=temp;
            int peak=candidates[left];if(peak<0)continue;
            for(int right=left+1;right<count;right++)if(candidates[right]>=0&&abs(candidates[right]-peak)<distance)candidates[right]=-1;
            double value=direction*smooth[peak],lowleft=value,lowright=value;
            for(int j=peak-1;j>=0;j--){double v=direction*smooth[j];if(v>value)break;lowleft=fmin(lowleft,v);}
            for(int j=peak+1;j<bins;j++){double v=direction*smooth[j];if(v>value)break;lowright=fmin(lowright,v);}
            double required=maximum*prominence*(direction==1?1.:.5);
            if(value-fmax(lowleft,lowright)>=required)selected[peak]=1;
        }
    }
    int total=0,nearest=-1;double opening_bin=ivp_floor_divide(opened,division);
    for(int i=0;i<bins;i++)if(selected[i]){if(nearest<0&&opening_bin<=i)nearest=total;total++;}
    int upper=nearest<0?total:nearest,lower=upper-5,position=0;
    for(int i=0;i<bins;i++)if(selected[i]) {
        if(position>=lower&&position<lower+5)output[(position-lower)*bars+index]=decimal_round((i+.5)*division,digits);
        if(position>=upper&&position<upper+5)output[(5+position-upper)*bars+index]=decimal_round((i+.5)*division,digits);
        position++;
    }
}

// Research streaming only: one block preserves bar recurrence and serial peak
// selection, while independent bins use the same arithmetic as the entry points.
extern "C" __global__ void ivp_stream_profiles(const double *history,const double *metadata,
    const profile_real *previous,profile_real *profiles,profile_real *smooth,int *candidates,unsigned char *selected,
    double *output,int *state,int bars,int stride,int retained,int samples,int digits,int capacity,
    int begin,int end,int previous_bins,double previous_height,double decay,double delta,double prominence,int distance,double height) {
    if(blockIdx.x)return;
    if(begin&&state[2])return;
    __shared__ int old_bins,slot,valid,nonzero,last_index;
    __shared__ double old_height;
    __shared__ profile_real weights[81],weight_sum;
    __shared__ IVPContribution pieces[128],addition;
    int radius=(int)(4.*delta+.5);
    if(threadIdx.x==0) {
        weight_sum=0;
        for(int j=-radius;j<=radius;j++) {
            profile_real weight=ivp_weight(j,delta);
            weights[j+radius]=weight;weight_sum+=weight;
        }
        old_bins=begin?state[0]:previous_bins;slot=begin?state[3]:0;last_index=begin?state[1]:-1;
        old_height=last_index>=0?metadata[last_index*3]:previous_height;
        if(!begin) {state[0]=0;state[1]=-1;state[2]=0;state[3]=0;}
    }
    if(!begin) for(int bin=threadIdx.x;bin<previous_bins;bin+=blockDim.x) profiles[bin]=previous[bin];
    __syncthreads();
    for(int index=begin;index<end;index++) {
        int bins=(int)metadata[index*3+1],row=retained+index;
        double division=metadata[index*3],opened=metadata[index*3+2];
        if(threadIdx.x==0) {
            valid=bins>0;nonzero=0;
            if(bins==0) old_bins=0;
            if(valid&&old_bins==0) {
                for(int j=0;j<samples;j++) {
                    int offset=(row-j)*stride;
                    if(isnan(history[offset+7])||isnan(history[offset+4])||isnan(history[offset+3])) {valid=0;break;}
                }
            }
        }
        __syncthreads();
        if(valid) {
            const profile_real *prior=profiles+(long long)slot*capacity;
            profile_real *current=profiles+(long long)(slot^1)*capacity;
            int mode=old_bins==0?0:(old_bins==bins&&old_height==division?1:2);
            ivp_fill_profile(history,prior,current,row,stride,samples,bins,old_bins,
                division,old_height,digits,mode,decay,pieces,&addition);
            for(int bin=threadIdx.x;bin<bins;bin+=blockDim.x) {
                profile_real value=current[bin];
                // profile_add clamps every contribution to a nonnegative
                // profile and decay is positive. Therefore sum()!=0 is true
                // exactly when any value is nonzero (including NaN), without
                // changing or reducing any profile arithmetic.
                if(isnan(opened)&&value!=0) atomicOr(&nonzero,1);
            }
            __syncthreads();
            if(nonzero) {
                if(threadIdx.x==0) {state[2]=1;state[3]=index;}
                return;
            }
            for(int bin=threadIdx.x;bin<bins;bin+=blockDim.x)
                smooth[bin]=ivp_filter_cached(current,bins,radius,weights,weight_sum,bin);
            __syncthreads();
            if(threadIdx.x==0) {
                ivp_boundary_values(smooth,candidates,selected,output,bars,index,bins,division,opened,
                    digits,prominence,distance,height);
                slot^=1;old_bins=bins;old_height=division;last_index=index;
            }
        }
        __syncthreads();
    }
    if(threadIdx.x==0) {state[0]=old_bins;state[1]=last_index;state[3]=slot;}
}

// Only the recurrence is sequential in time. Independent rows in the bounded
// tile are smoothed and interpreted by separate blocks after this producer.
extern "C" __global__ void ivp_stream_prepare(const double *history,const double *metadata,
    const profile_real *previous,profile_real *profiles,profile_real *tile_profiles,int *tile_bins,int *state,int bars,int stride,int retained,int samples,int digits,int capacity,
    int begin,int end,int previous_bins,double previous_height,double decay,double delta,double prominence,int distance,double height) {
    if(blockIdx.x)return;
    if(begin&&state[2])return;
    __shared__ int old_bins,slot,valid,nonzero,last_index;
    __shared__ double old_height;
    __shared__ IVPContribution pieces[128],addition;
    if(threadIdx.x==0) {
        old_bins=begin?state[0]:previous_bins;slot=begin?state[3]:0;last_index=begin?state[1]:-1;
        old_height=last_index>=0?metadata[last_index*3]:previous_height;
        if(!begin) {state[0]=0;state[1]=-1;state[2]=0;state[3]=0;}
    }
    if(!begin) for(int bin=threadIdx.x;bin<previous_bins;bin+=blockDim.x) profiles[bin]=previous[bin];
    __syncthreads();
    for(int index=begin;index<end;index++) {
        int bins=(int)metadata[index*3+1],row=retained+index;
        double division=metadata[index*3],opened=metadata[index*3+2];
        if(threadIdx.x==0) {
            valid=bins>0;nonzero=0;tile_bins[index-begin]=0;
            if(bins==0) old_bins=0;
            if(valid&&old_bins==0) {
                for(int j=0;j<samples;j++) {
                    int offset=(row-j)*stride;
                    if(isnan(history[offset+7])||isnan(history[offset+4])||isnan(history[offset+3])) {valid=0;break;}
                }
            }
        }
        __syncthreads();
        if(valid) {
            const profile_real *prior=profiles+(long long)slot*capacity;
            profile_real *current=profiles+(long long)(slot^1)*capacity;
            int mode=old_bins==0?0:(old_bins==bins&&old_height==division?1:2);
            ivp_fill_profile(history,prior,current,row,stride,samples,bins,old_bins,
                division,old_height,digits,mode,decay,pieces,&addition);
            for(int bin=threadIdx.x;bin<bins;bin+=blockDim.x) {
                profile_real value=current[bin];
                tile_profiles[(long long)(index-begin)*capacity+bin]=value;
                // profile_add clamps every contribution to a nonnegative
                // profile and decay is positive. Therefore sum()!=0 is true
                // exactly when any value is nonzero (including NaN), without
                // changing or reducing any profile arithmetic.
                if(isnan(opened)&&value!=0) atomicOr(&nonzero,1);
            }
            __syncthreads();
            if(nonzero) {
                if(threadIdx.x==0) {state[2]=1;state[3]=index;}
                return;
            }
            if(threadIdx.x==0) {
                tile_bins[index-begin]=bins;
                slot^=1;old_bins=bins;old_height=division;last_index=index;
            }
        }
        __syncthreads();
    }
    if(threadIdx.x==0) {state[0]=old_bins;state[1]=last_index;state[3]=slot;}
}

extern "C" __global__ void ivp_stream_finish(const profile_real *tile_profiles,const int *tile_bins,
    const double *metadata,const int *state,double *output,int bars,int begin,int end,int capacity,
    int digits,double delta,double prominence,int distance,double height) {
    int local=blockIdx.x,index=begin+local;
    if(index>=end||state[2])return;
    int bins=tile_bins[local];
    if(bins<=0)return;
    // Host admits this path only for <=2048 bins. All per-row scratch stays
    // under the ordinary 48 KiB block shared-memory limit.
    __shared__ profile_real smooth[2048],weights[81],weight_sum;
    __shared__ int candidates[2048];
    __shared__ unsigned char selected[2048];
    int radius=(int)(4.*delta+.5);
    if(threadIdx.x==0) {
        weight_sum=0;
        for(int j=-radius;j<=radius;j++) {
            profile_real weight=ivp_weight(j,delta);
            weights[j+radius]=weight;weight_sum+=weight;
        }
    }
    __syncthreads();
    const profile_real *profile=tile_profiles+(long long)local*capacity;
    for(int bin=threadIdx.x;bin<bins;bin+=blockDim.x)
        smooth[bin]=ivp_filter_cached(profile,bins,radius,weights,weight_sum,bin);
    __syncthreads();
    if(threadIdx.x==0)
        ivp_boundary_values(smooth,candidates,selected,output,bars,index,bins,metadata[index*3],
            metadata[index*3+2],digits,prominence,distance,height);
}

// Every row is one independent forming observation of the same committed
// metadata. This is the one-row stream_metadata arithmetic, without committing.
extern "C" __global__ void ivp_preview_metadata(const double *k,double *meta,const double *state,
    int bars,int stride,int samples,int digits,double gamma) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=bars)return;
    double high=state[0],opened=state[1],closed=state[2],unit=pow(10.,-digits);
    long long processed=(long long)state[3];
    if(!isnan(k[i*stride+2])) opened=k[i*stride+2];
    if(!isnan(k[i*stride+5])) closed=k[i*stride+5];
    if(!isnan(k[i*stride+3])&&(isnan(high)||high<k[i*stride+3])) high=k[i*stride+3];
    meta[i*3]=0;meta[i*3+1]=0;meta[i*3+2]=opened;
    if(processed<samples-1||isnan(high)||isnan(closed))return;
    if(high<=0||closed<=0){meta[i*3+1]=-1;return;}
    double beta=decimal_round(closed*gamma,digits);
    if(beta<=0){meta[i*3+1]=-1;return;}
    int oom=(int)floor(log10(high));int msd=(int)(high/pow(10.,oom));
    if(msd==10){msd=1;oom++;}
    int ceiling=msd+1;if(ceiling==10){ceiling=1;oom++;}
    double top=ceiling*pow(10.,oom);
    double minimum=beta/10.;int lowoom=(int)floor(log10(minimum));int lowmsd=(int)(minimum/pow(10.,lowoom));
    if(lowmsd==10){lowmsd=1;lowoom++;}if(lowmsd==0)lowmsd=1;
    long long units=(long long)(lowmsd*pow(10.,lowoom)/unit);
    double division=decimal_round(unit*(units==0?1:units),digits);
    meta[i*3]=division;meta[i*3+1]=ceil(top/division);
}

// Row-private profile/scratch, shared committed inputs, unchanged bin arithmetic.
extern "C" __global__ void ivp_preview_profiles(const double *histories,const double *metadata,
    const profile_real *previous,profile_real *profiles,double *output,int *error,
    int bars,int output_bars,int output_offset,int history_rows,int stride,int samples,int digits,int capacity,int previous_bins,
    double previous_height,double decay,double delta,double prominence,int distance,double height) {
    int index=blockIdx.x;if(index>=bars)return;
    int bins=(int)metadata[index*3+1];if(bins<=0)return;
    const double *history=histories+(long long)index*history_rows*stride;
    int row=history_rows-1;
    __shared__ int valid,nonzero;
    __shared__ profile_real smooth[2048],weights[81],weight_sum;
    __shared__ int candidates[2048];
    __shared__ unsigned char selected[2048];
    __shared__ IVPContribution pieces[128],addition;
    double division=metadata[index*3],opened=metadata[index*3+2];
    int radius=(int)(4.*delta+.5);
    if(threadIdx.x==0) {
        valid=1;nonzero=0;weight_sum=0;
        if(previous_bins==0) for(int j=0;j<samples;j++) {
            int offset=(row-j)*stride;
            if(isnan(history[offset+7])||isnan(history[offset+4])||isnan(history[offset+3])) {valid=0;break;}
        }
        for(int j=-radius;j<=radius;j++) {
            profile_real weight=ivp_weight(j,delta);
            weights[j+radius]=weight;weight_sum+=weight;
        }
    }
    __syncthreads();if(!valid)return;
    profile_real *current=profiles+(long long)index*capacity;
    int mode=previous_bins==0?0:(previous_bins==bins&&previous_height==division?1:2);
    ivp_fill_profile(history,previous,current,row,stride,samples,bins,previous_bins,
        division,previous_height,digits,mode,decay,pieces,&addition);
    for(int bin=threadIdx.x;bin<bins;bin+=blockDim.x) {
        profile_real value=current[bin];
        if(isnan(opened)&&value!=0) atomicOr(&nonzero,1);
    }
    __syncthreads();
    if(nonzero) {if(threadIdx.x==0)atomicOr(error,1);return;}
    for(int bin=threadIdx.x;bin<bins;bin+=blockDim.x)
        smooth[bin]=ivp_filter_cached(current,bins,radius,weights,weight_sum,bin);
    __syncthreads();
    if(threadIdx.x==0)
        ivp_boundary_values(smooth,candidates,selected,output,output_bars,output_offset+index,bins,division,opened,
            digits,prominence,distance,height);
}
