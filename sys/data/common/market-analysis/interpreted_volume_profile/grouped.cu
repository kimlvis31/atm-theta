// Pointer descriptors retain independent symbol/timeframe/parameter histories.
// No profile arithmetic is shared between jobs; only the launch is shared.
struct IVPJob {
    const double *input,*history;
    double *metadata,*metadata_state,*output;
    const profile_real *previous;
    profile_real *profiles,*tile_profiles,*smooth;
    int *tile_bins,*state,*candidates;
    unsigned char *selected,*eligible,*prominent;
    int bars,stride,retained,samples,digits,capacity,previous_bins,tile;
    double gamma,previous_height,decay,delta,prominence,height;
    int distance;
};
__device__ IVPJob ivp_job(const long long *p,const int *n,const double *v,int job) {
    p+=job*17;n+=job*9;v+=job*7;
    IVPJob j;
    j.input=(const double *)p[0];j.history=(const double *)p[1];j.metadata=(double *)p[2];
    j.metadata_state=(double *)p[3];j.output=(double *)p[4];j.previous=(const profile_real *)p[5];
    j.profiles=(profile_real *)p[6];j.tile_profiles=(profile_real *)p[7];j.smooth=(profile_real *)p[8];
    j.tile_bins=(int *)p[9];j.state=(int *)p[10];j.candidates=(int *)p[11];
    j.selected=(unsigned char *)p[12];j.eligible=(unsigned char *)p[13];j.prominent=(unsigned char *)p[14];
    j.bars=n[0];j.stride=n[1];j.retained=n[2];j.samples=n[3];j.digits=n[4];
    j.capacity=n[5];j.previous_bins=n[6];j.tile=n[7];j.distance=n[8];
    j.gamma=v[0];j.previous_height=v[1];j.decay=v[2];j.delta=v[3];j.prominence=v[4];j.height=v[5];
    return j;
}
extern "C" __global__ void ivp_group_metadata(const long long *p,const int *n,const double *v,int jobs) {
    int job=blockIdx.x;if(job>=jobs||threadIdx.x)return;
    IVPJob j=ivp_job(p,n,v,job);
    double high=j.metadata_state[0],opened=j.metadata_state[1],closed=j.metadata_state[2];
    for(int row=0;row<j.bars;row++) {
        const double *source=j.input+(long long)row*j.stride;
        if(!isnan(source[2]))opened=source[2];if(!isnan(source[5]))closed=source[5];
        if(!isnan(source[3])&&(isnan(high)||high<source[3]))high=source[3];
        j.metadata[row*3]=high;j.metadata[row*3+1]=closed;j.metadata[row*3+2]=opened;
    }
    j.metadata_state[0]=high;j.metadata_state[1]=opened;j.metadata_state[2]=closed;j.metadata_state[3]+=j.bars;
}
extern "C" __global__ void ivp_group_metadata_rows(const long long *p,const int *n,const double *v,int jobs) {
    int job=blockIdx.x;if(job>=jobs)return;IVPJob j=ivp_job(p,n,v,job);
    for(int row=threadIdx.x;row<j.bars;row+=blockDim.x) {
        double state[4]={j.metadata[row*3],j.metadata[row*3+2],j.metadata[row*3+1],j.metadata_state[3]-j.bars+row};
        ivp_metadata_values(j.input+(long long)row*j.stride,j.metadata+row*3,state,1,j.stride,j.samples,j.digits,j.gamma);
    }
}
// Independent forming snapshots read exactly one committed prefix, without a
// replicated warmup history or modifications to the committed metadata/profile.
extern "C" __global__ void ivp_group_preview_metadata(const long long *p,const int *n,const double *v,int jobs) {
    int job=blockIdx.x;if(job>=jobs)return;IVPJob j=ivp_job(p,n,v,job);
    for(int row=threadIdx.x;row<j.bars;row+=blockDim.x) {
        double state[4]={j.metadata_state[0],j.metadata_state[1],j.metadata_state[2],j.metadata_state[3]};
        ivp_metadata_values(j.input+(long long)row*j.stride,j.metadata+row*3,state,1,j.stride,j.samples,j.digits,j.gamma);
    }
}
// Old intervals are ordered in price. A destination only receives additions
// from the contiguous intersecting source range. Binary searches exclude only
// sources for which profile_add makes no addition; every contributing source
// retains its original ascending index and per-addition nonnegative clamp.
__device__ profile_real ivp_group_redistribute(const profile_real *previous,int old_bins,
    int bin,int bins,double old_height,double division,int digits) {
    int left=0,right=old_bins;
    while(left<right) {
        int middle=left+(right-left)/2;
        int last=(int)(decimal_round(old_height*(middle+1),digits)/division);
        if(last<bin)left=middle+1;else right=middle;
    }
    int first=left;left=first;right=old_bins;
    while(left<right) {
        int middle=left+(right-left)/2;
        int start=(int)(decimal_round(old_height*middle,digits)/division);
        if(start<=bin)left=middle+1;else right=middle;
    }
    profile_real value=0;
    for(int source=first;source<left;source++)
        value=profile_add(value,bin,bins,previous[source],decimal_round(old_height*source,digits),
            decimal_round(old_height*(source+1),digits),division,digits);
    return value;
}
__device__ void ivp_group_interpret(IVPJob j,int index,int local);
extern "C" __global__ void ivp_group_prepare(const long long *p,const int *n,const double *v,int jobs,int turn,int preview) {
    int job=blockIdx.x;if(job>=jobs)return;IVPJob j=ivp_job(p,n,v,job);
    int span=j.tile==1?min(64,max(1,8000000/(j.capacity*(max(j.samples,85)+64)))):j.tile;
    int begin=turn*span,end=min(j.bars,begin+span);if(begin>=end)return;
    if(begin&&j.state[2])return;
    __shared__ int old_bins,slot,last_index,valid,nonzero;
    __shared__ double old_height;
    __shared__ IVPContribution pieces[128],addition;
    if(threadIdx.x==0) {
        old_bins=begin&&!preview?j.state[0]:j.previous_bins;
        slot=begin&&!preview?j.state[3]:0;last_index=begin&&!preview?j.state[1]:-1;
        old_height=last_index>=0?j.metadata[last_index*3]:j.previous_height;
        if(!begin){j.state[0]=old_bins;j.state[1]=-1;j.state[2]=0;j.state[3]=0;}
    }
    if(!begin||preview)for(int bin=threadIdx.x;bin<j.previous_bins;bin+=blockDim.x)j.profiles[bin]=j.previous[bin];
    __syncthreads();
    for(int index=begin;index<end;index++) {
        int local=j.tile==1?0:index-begin,bins=(int)j.metadata[index*3+1];
        double division=j.metadata[index*3],opened=j.metadata[index*3+2];
        int row=j.retained+(preview?0:index);
        if(threadIdx.x==0) {
            if(preview){old_bins=j.previous_bins;old_height=j.previous_height;slot=0;}
            valid=bins>0;nonzero=0;j.tile_bins[local]=0;
            if(!bins)old_bins=0;
            if(valid&&!old_bins)for(int age=0;age<j.samples;age++) {
                const double *source=preview&&age==0?j.input+(long long)index*j.stride:j.history+(long long)(row-age)*j.stride;
                if(isnan(source[7])||isnan(source[4])||isnan(source[3])){valid=0;break;}
            }
        }
        __syncthreads();
        if(valid) {
            const profile_real *prior=j.profiles+(long long)slot*j.capacity;
            profile_real *current=j.profiles+(long long)(slot^1)*j.capacity;
            int mode=!old_bins?0:(old_bins==bins&&old_height==division?1:2);
            if(!preview&&mode!=2)ivp_fill_profile(j.history,prior,current,row,j.stride,j.samples,bins,old_bins,
                division,old_height,j.digits,mode,j.decay,pieces,&addition);
            else {
                // Initialization reads tail rows newest-first and this row once.
                // Recurrence and redistribution use the canonical ordered adds.
                for(int bin=threadIdx.x;bin<bins;bin+=blockDim.x) {
                    profile_real value=0;
                    if(mode==0)for(int age=0;age<j.samples;age++) {
                        const double *source=age==0?j.input+(long long)index*j.stride:j.history+(long long)(row-age)*j.stride;
                        value=profile_add(value,bin,bins,source[7],source[4],source[3],division,j.digits);
                    } else {
                        if(mode==1)value=prior[bin];
                        else value=ivp_group_redistribute(prior,old_bins,bin,bins,old_height,division,j.digits);
                        value*=ivp_factor(j.decay);
                        const double *source=j.input+(long long)index*j.stride;
                        if(!isnan(source[7])&&!isnan(source[4])&&!isnan(source[3]))
                            value=profile_add(value,bin,bins,source[7],source[4],source[3],division,j.digits);
                    }
                    current[bin]=value;
                }
            }
            __syncthreads();
            for(int bin=threadIdx.x;bin<bins;bin+=blockDim.x) {
                profile_real value=current[bin];j.tile_profiles[(long long)local*j.capacity+bin]=value;
                if(isnan(opened)&&value!=0)atomicOr(&nonzero,1);
            }
            __syncthreads();
            if(nonzero){if(threadIdx.x==0)j.state[2]=1;return;}
            if(threadIdx.x==0){j.tile_bins[local]=bins;slot^=1;old_bins=bins;old_height=division;last_index=index;}
        }
        __syncthreads();
        // Minimum-memory mode reuses one global scratch row across the bounded
        // chronological tile, instead of returning to host launches per bar.
        if(j.tile==1)ivp_group_interpret(j,index,0);
        __syncthreads();
    }
    if(threadIdx.x==0){j.state[0]=old_bins;j.state[1]=last_index;j.state[3]=slot;}
}
// Smooth bins, maximum reduction, plateau candidates and left/right prominence
// searches are parallel. Greedy distance suppression retains the reference's
// descending height/rightmost tie order, including rejected prominence peaks.
__device__ void ivp_group_interpret(IVPJob j,int index,int local) {
    int bins=j.tile_bins[local];if(bins<=0)return;
    long long offset=(long long)local*j.capacity;
    profile_real *smooth=j.smooth+offset;
    int *candidates=j.candidates+offset;
    unsigned char *selected=j.selected+offset,*eligible=j.eligible+offset,*prominent=j.prominent+offset;
    __shared__ profile_real weights[81],weight_sum;
    __shared__ double maxima[128],maximum;
    int radius=(int)(4.*j.delta+.5);
    if(threadIdx.x==0){weight_sum=0;for(int r=-radius;r<=radius;r++){profile_real w=ivp_weight(r,j.delta);weights[r+radius]=w;weight_sum+=w;}}
    __syncthreads();
    double own=0;
    for(int bin=threadIdx.x;bin<bins;bin+=blockDim.x) {
        smooth[bin]=ivp_filter_cached(j.tile_profiles+offset,bins,radius,weights,weight_sum,bin);
        own=fmax(own,(double)smooth[bin]);selected[bin]=0;
    }
    maxima[threadIdx.x]=own;__syncthreads();
    for(int size=64;size;size>>=1){if(threadIdx.x<size)maxima[threadIdx.x]=fmax(maxima[threadIdx.x],maxima[threadIdx.x+size]);__syncthreads();}
    if(threadIdx.x==0)maximum=maxima[0];__syncthreads();
    for(int direction=1;direction>=-1;direction-=2) {
        for(int bin=threadIdx.x;bin<bins;bin+=blockDim.x){eligible[bin]=0;prominent[bin]=0;}
        __syncthreads();
        for(int bin=1+threadIdx.x;bin<bins-1;bin+=blockDim.x) {
            double value=direction*smooth[bin];if(value<=direction*smooth[bin-1])continue;
            int last=bin;while(last+1<bins&&smooth[last+1]==smooth[bin])last++;
            if(last==bins-1||value<=direction*smooth[last+1])continue;
            double threshold=direction==1?maximum*j.height:-maximum*(1.-j.height);
            if(!(value>=threshold))continue;
            int peak=(bin+last)/2;eligible[peak]=1;
            double lowleft=value,lowright=value;
            for(int r=peak-1;r>=0;r--){double x=direction*smooth[r];if(x>value)break;lowleft=fmin(lowleft,x);}
            for(int r=peak+1;r<bins;r++){double x=direction*smooth[r];if(x>value)break;lowright=fmin(lowright,x);}
            double required=maximum*j.prominence*(direction==1?1.:.5);
            prominent[peak]=value-fmax(lowleft,lowright)>=required;
        }
        __syncthreads();
        if(threadIdx.x==0) {
            int count=0;for(int bin=0;bin<bins;bin++)if(eligible[bin])candidates[count++]=bin;
            for(int left=0;left<count;left++) {
                int best=left;
                for(int right=left+1;right<count;right++) {
                    int a=candidates[best],b=candidates[right];if(b<0)continue;
                    if(a<0||direction*smooth[b]>direction*smooth[a]||(smooth[b]==smooth[a]&&b>a))best=right;
                }
                int swap=candidates[left];candidates[left]=candidates[best];candidates[best]=swap;
                int peak=candidates[left];if(peak<0)continue;
                for(int right=left+1;right<count;right++)if(candidates[right]>=0&&abs(candidates[right]-peak)<j.distance)candidates[right]=-1;
                if(prominent[peak])selected[peak]=1;
            }
        }
        __syncthreads();
    }
    if(threadIdx.x==0) {
        int total=0,nearest=-1;double opening=ivp_floor_divide(j.metadata[index*3+2],j.metadata[index*3]);
        for(int bin=0;bin<bins;bin++)if(selected[bin]){if(nearest<0&&opening<=bin)nearest=total;total++;}
        int upper=nearest<0?total:nearest,lower=upper-5,position=0;
        for(int bin=0;bin<bins;bin++)if(selected[bin]) {
            double value=decimal_round((bin+.5)*j.metadata[index*3],j.digits);
            if(position>=lower&&position<lower+5)j.output[(position-lower)*j.bars+index]=value;
            if(position>=upper&&position<upper+5)j.output[(5+position-upper)*j.bars+index]=value;
            position++;
        }
    }
}
extern "C" __global__ void ivp_group_finish(const long long *p,const int *n,const double *v,int jobs,int turn) {
    int job=blockIdx.x%jobs,local=blockIdx.x/jobs;IVPJob j=ivp_job(p,n,v,job);
    int index=turn*j.tile+local;if(j.tile==1||local>=j.tile||index>=j.bars||j.state[2])return;
    ivp_group_interpret(j,index,local);
}
