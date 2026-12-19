// Reporting is deliberately sequential within one account: sums and decimal
// rounding follow the original chronological ledger, without parallel reduction.
// Only independent per-bar slot bounds and logarithms are prepared in parallel.
#define REPORT_TILE 256
__device__ double report_round(double x, double scale) {
    double product=x*scale;
    if(fabs(product)>=9007199254740992.0) return x;
    double rounded=nearbyint(product),lower=floor(product);
    if(product-lower==0.5) {
        double residual=fma(x,scale,-product);
        if(residual>0) rounded=lower+1;
        else if(residual<0) rounded=lower;
    }
    return rounded/scale;
}
__device__ void report_counts(double* row,int side,int logic,double profit) {
    row[0]+=1;
    row[side>0?1:2]+=1;
    const int slots[6]={3,5,4,6,7,8};
    if(logic>=0&&logic<6) row[slots[logic]]+=1;
    if(profit>0) row[11]+=1;
    else if(profit<0) row[12]+=1;
}
extern "C" __global__ void theta_reports(const double* events,const double* history,
 const long long* timestamps,double* reports,double* summary,long long* report_count,
 int bars,int symbols,int event_slots,int event_columns,double initial,double quote_scale,long long simulation_end,
 double* carry,long long* carry_times,int resumed,int start_bar) {
    if(blockIdx.x) return;
    __shared__ int first_slot[REPORT_TILE],last_slot[REPORT_TILE];
    __shared__ double log_wallet[REPORT_TILE];
    if(threadIdx.x==0) {
        for(int i=0;i<22;i++) summary[i]=0;
        summary[15]=initial;summary[16]=initial;summary[17]=initial;summary[18]=initial;
        summary[19]=nan("");summary[20]=nan("");summary[21]=60;
    }
    double totalCounts[13]={0};
    double previous[4]={initial,initial,0,0};
    double sx=0,sxx=0,sy=0,syy=0,sxy=0,count=0;
    long long firstUpdated=-1,firstTrade=-1,lastHour=-1;
    int reportIndex=-1;
    if(resumed && threadIdx.x==0) {
        for(int i=0;i<22;i++) summary[i]=carry[i];
        for(int i=0;i<13;i++) totalCounts[i]=carry[22+i];
        for(int i=0;i<4;i++) previous[i]=carry[35+i];
        sx=carry[39];sxx=carry[40];sy=carry[41];syy=carry[42];sxy=carry[43];count=carry[44];
        firstUpdated=carry_times[0];firstTrade=carry_times[1];lastHour=carry_times[2];
        reportIndex=0;
        for(int i=0;i<30;i++) reports[i]=carry[45+i];
    }
    // One fixed shared-memory tile avoids history-sized temporary allocations.
    // Every lane participates in both barriers, including the final partial tile.
    for(int tile=start_bar;tile<bars;tile+=REPORT_TILE) {
        int tile_end=bars-tile<REPORT_TILE?bars:tile+REPORT_TILE;
        for(int t=tile+threadIdx.x;t<tile_end;t+=blockDim.x) {
            int local=t-tile,first=-1,last=-1;
            for(int s=0;s<symbols;s++) for(int p=0;p<event_slots;p++) {
                int slot=s*event_slots+p;
                if(events[((long long)t*symbols*event_slots+slot)*event_columns]!=0) {
                    if(first<0) first=slot;
                    last=slot;
                }
            }
            first_slot[local]=first;last_slot[local]=last;
            double wallet=history[(long long)t*4];
            log_wallet[local]=wallet>0?log(wallet):0;
        }
        __syncthreads();
        if(threadIdx.x==0) {
            for(int t=tile;t<tile_end;t++) {
                int local=t-tile;
                long long timestamp=timestamps[t],hour=(timestamp/3600)*3600;
                bool hasTrade=first_slot[local]>=0;
                if(hour!=lastHour) {
                    double* prior=reportIndex>=0?reports+(long long)reportIndex*30:nullptr;
                    reportIndex++;
                    double* row=reports+(long long)reportIndex*30;
                    for(int j=0;j<30;j++) row[j]=0;
                    row[0]=(double)hour;
                    for(int j=0;j<4;j++) {
                        double current=hasTrade?previous[j]:history[(long long)t*4+j];
                        if(isnan(current)) current=0;
                        double open=prior&&lastHour==hour-3600?prior[1+13+j*4+3]:current;
                        row[1+13+j*4]=open;
                        row[1+13+j*4+1]=current;
                        row[1+13+j*4+2]=current;
                        row[1+13+j*4+3]=current;
                    }
                    lastHour=hour;
                }
                double* row=reports+(long long)reportIndex*30;
                for(int slot=first_slot[local];slot>=0 && slot<=last_slot[local];slot++) {
                    const double* event=events+((long long)t*symbols*event_slots+slot)*event_columns;
                    if(event[0]==0) continue;
                    if(firstTrade<0) firstTrade=timestamp;
                    int side=(int)event[4],logic=(int)event[9];double profit=event[10];
                    report_counts(row+1,side,logic,profit);
                    report_counts(totalCounts,side,logic,profit);
                    if(profit>0) summary[12]+=profit;
                    else if(profit<0) summary[13]+=fabs(profit);
                    summary[14]+=event[11];
                    summary[12]=report_round(summary[12],quote_scale);
                    summary[13]=report_round(summary[13],quote_scale);
                    summary[14]=report_round(summary[14],quote_scale);
                    double wallet=event[14];
                    row[15]=fmin(row[15],wallet);row[16]=fmax(row[16],wallet);row[17]=wallet;
                }
                for(int j=0;j<4;j++) {
                    double current=history[(long long)t*4+j];
                    if(isnan(current)) current=0;
                    int offset=1+13+j*4;
                    row[offset+1]=fmin(row[offset+1],current);
                    row[offset+2]=fmax(row[offset+2],current);
                    row[offset+3]=current;previous[j]=current;
                }
                double wallet=history[(long long)t*4];
                if(firstUpdated<0&&wallet!=initial) firstUpdated=timestamp;
                if(firstUpdated>=0) {
                    double x=(double)(timestamp-firstUpdated)/60;
                    double y=log_wallet[local];
                    count+=1;sx+=x;sxx+=x*x;sy+=y;syy+=y*y;sxy+=x*y;
                    summary[16]=fmin(summary[16],wallet);summary[17]=fmax(summary[17],wallet);summary[18]=wallet;
                }
            }
        }
        __syncthreads();
    }
    if(threadIdx.x) return;
    for(int i=0;i<13;i++) carry[22+i]=totalCounts[i];
    for(int i=0;i<4;i++) carry[35+i]=previous[i];
    carry[39]=sx;carry[40]=sxx;carry[41]=sy;carry[42]=syy;carry[43]=sxy;carry[44]=count;
    carry_times[0]=firstUpdated;carry_times[1]=firstTrade;carry_times[2]=lastHour;
    for(int i=0;i<30;i++) carry[45+i]=reports[(long long)reportIndex*30+i];
    *report_count=reportIndex+1;
    summary[0]=firstTrade<0?0:(double)((simulation_end-(firstTrade/86400)*86400)/86400+1);
    summary[1]=totalCounts[0];summary[2]=totalCounts[1];summary[3]=totalCounts[2];
    for(int j=0;j<6;j++) summary[4+j]=totalCounts[3+j];
    summary[10]=totalCounts[11];summary[11]=totalCounts[12];
    summary[19]=nan("");summary[20]=nan("");
    if(count>1) {
        double numerator=count*sxy-sx*sy,denominator=count*sxx-sx*sx;
        if(denominator>0) {
            double growth=numerator/denominator,mx=sx/count,my=sy/count;
            double vx=sxx/count-mx*mx,vy=syy/count-my*my;
            summary[19]=growth;summary[20]=sqrt(fmax(vy-growth*growth*vx,0.0));
        }
    }
    for(int i=0;i<22;i++) carry[i]=summary[i];
}
