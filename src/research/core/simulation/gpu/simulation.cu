// Values are supplied from validated settings, never candidate/model parameters.
#if THETA_SPECIALIZED
#define THETA_CONFIG(pointer,index) THETA_CONFIG_##index
__device__ __constant__ real theta_specialized_tiers[FIXED_TIERS*4]={THETA_TIER_VALUES};
#elif THETA_MULTI_SPECIALIZED
#define THETA_CONFIG(pointer,index) THETA_MULTI_CONFIG(pointer,index)
#elif THETA_UNIT_MARKET
#define THETA_CONFIG(pointer,index) \
    (((index)==0 || (index)==1) ? (real)1 : \
     (index)==9 ? (real)0 : \
     ((index)==11 || (index)==12) ? (real)-1 : ((pointer)[index]))
#else
#define THETA_CONFIG(pointer,index) ((pointer)[index])
#endif
#if THETA_MULTI_TIERS
__device__ __constant__ real theta_multi_tiers[FIXED_SYMBOLS*FIXED_TIERS*4]={THETA_MULTI_TIER_VALUES};
#endif
// One candidate per thread. Market history is shared; state is O(C*S).
// Exact-integer range is a property of real's mantissa, not a different
// simulation algorithm. Both supported types use the same rounding steps.
template<typename Number> struct RealRoundLimits;
template<> struct RealRoundLimits<float> {
    static constexpr unsigned long long integer_limit=1ULL<<24;
};
template<> struct RealRoundLimits<double> {
    static constexpr unsigned long long integer_limit=1ULL<<53;
};
__device__ __forceinline__ real rnd(real x, real scale) {
    real product=x*scale;
    if(fabs(product)>=(real)RealRoundLimits<real>::integer_limit) return x;
    real rounded=nearbyint(product),lower=floor(product);
    // Decimal scaling can hide a binary residual at an apparent half-way tie.
    // This explicit FMA preserves only that residual for either real type.
    if(product-lower==(real)0.5) {
        real residual=fma(x,scale,-product);
        if(residual>0) rounded=lower+1;
        else if(residual<0) rounded=lower;
    }
    return rounded/scale;
}
__device__ __forceinline__ real lot(real x, real scale) {
    real scaled=fmax((real)0,x)*scale;
    // Valid quantity scales are positive and finite. Below one whole lot,
    // floor(scaled)/scale is exactly zero; preserve its sign without division.
    if(scaled<(real)1) return copysign((real)0,scaled);
    return floor(scaled)/scale;
}
__device__ __forceinline__ real quantity_unit(real scale) {
#if THETA_MULTI_SPECIALIZED
    return THETA_MULTI_QUANTITY_UNIT(scale);
#else
    // Match Python pow(10, -precision), including its binary representation.
    // Single-symbol settings fold this selection to one literal at compile time.
    if(scale==(real)1) return (real)1;
    if(scale==(real)10) return (real)0.1;
    if(scale==(real)100) return (real)0.01;
    if(scale==(real)1000) return (real)0.001;
    if(scale==(real)10000) return (real)0.0001;
    if(scale==(real)100000) return (real)0.00001;
    if(scale==(real)1000000) return (real)0.000001;
    if(scale==(real)10000000) return (real)0.0000001;
    if(scale==(real)100000000) return (real)0.00000001;
    if(scale==(real)1000000000) return (real)0.000000001;
    if(scale==(real)10000000000) return (real)0.0000000001;
    if(scale==(real)100000000000) return (real)0.00000000001;
    return (real)0.000000000001;
#endif
}
__device__ __forceinline__ real target_lot(real x,real scale) {
    real unit=quantity_unit(scale),scaled=fmax((real)0,x)/unit;
    if(scaled<(real)1) return (real)0;
    return rnd(floor(scaled)*unit,scale);
}
__device__ __forceinline__ int side(real q) { return (q>0)-(q<0); }
__device__ __forceinline__ real wallet(real cross,real isolated) {
    return cross+isolated;
}
// Python 3.12 sum(float) uses Neumaier compensation. Apply the same operations
// in real for both precisions; explicit CPU += loops remain ordinary additions.
struct AccountSum {
    real value,correction;
    __device__ __forceinline__ AccountSum():value(0),correction(0) {}
    __device__ __forceinline__ void add(real x) {
        real total=value+x;
        correction+=fabs(value)>=fabs(x)?(value-total)+x:(x-total)+value;
        value=total;
    }
    __device__ __forceinline__ real result() const {
        return correction!=0 && isfinite(correction)?value+correction:value;
    }
};
__device__ __forceinline__ real allocation_ratio(const real* cfg,int symbols) {
    AccountSum ratio;
#if THETA_MULTI_SPECIALIZED
#pragma unroll
#endif
    for(int s=0;s<symbols;s++) ratio.add(THETA_CONFIG(cfg+s*14,2));
    return ratio.result();
}
__device__ __forceinline__ real allocation_limit(real balance,real ratio) {
    return fmax((real)0,rnd(balance*(real)0.95*ratio,(real)100000000));
}
__device__ __forceinline__ bool allocations(real cross,real isolated,real* pos,const real* cfg,
                                           int symbols,real* limit,real* allocated_total) {
    AccountSum allocated;
    for(int s=0;s<symbols;s++) {
        real* p=pos+s*8;
        if(p[0]==0) p[3]=0;
        allocated.add(p[3]);
    }
    *limit=allocation_limit(wallet(cross,isolated),allocation_ratio(cfg,symbols));
    *allocated_total=allocated.result();
    if(*allocated_total>*limit) {
        real reduction=*limit / *allocated_total,total=0;
        for(int s=0;s<symbols;s++) if(pos[s*8+3]>0) {
            pos[s*8+3]=rnd(pos[s*8+3]*reduction,THETA_CONFIG(cfg+s*14,6));
            total+=pos[s*8+3];
        }
        *allocated_total=total;
        // On an idle next bar CPU __updateAccount sums the reduced values
        // again and can reduce once more. Stable idle updates are pure no-ops.
        return true;
    }
    return false;
}
__device__ __forceinline__ real allocate(real limit,real allocated_total,real* pos,
                                        const real* cfg,int symbols,int s) {
    real* p=pos+s*8; const real* c=cfg+s*14;
    if(p[3]>0) return p[3];
    real ratio=allocation_ratio(cfg,symbols);
    real expected=ratio>0?limit*(THETA_CONFIG(c,2)/ratio):(real)0;
    return rnd(fmax((real)0,fmin(fmin(limit-allocated_total,expected),THETA_CONFIG(c,3))),THETA_CONFIG(c,6));
}
#if FIXED_SYMBOLS == 1
__device__ __forceinline__ bool bounded_position(real q,real entry,real cp) {
    return q>=(real)0.0000152587890625 && q<=(real)65536 &&
           entry>=(real)0.0000152587890625 && entry<=(real)65536 &&
           cp>=(real)0.0000152587890625 && cp<=(real)65536;
}
__device__ __forceinline__ bool liquidation_impossible(const real* p,const real* c,const real* tiers,
                            real q,real n,real cp,real low,real high,bool bounded) {
    real entry=p[1],isolated_wb=p[2],first_rate=tiers[2];
    // Conservative IEEE bounds shared by float/double. These power-of-two
    // limits keep intermediates normal/finite; the minimum decimal sizes
    // bound each rounding error by <0.011 of q*entry or entry, respectively.
    // Then mm<0.12*q*entry. Before division, the long numerator is
    // >-0.24*q*entry and |denominator|>0.94*q; the short numerator is
    // >1.76*q*entry and denominator<1.06*q. Including division and decimal
    // rounding, a positive long LP is <0.28*entry and short LP>1.64*entry.
    // Neither can touch the guarded bar. mm is unused unless liquidation
    // fires, so the sentinel represents the same false liquidation result.
    if(bounded && THETA_CONFIG(c,1)!=0 && tiers[0]<=n && n<tiers[1] && tiers[3]==0 &&
       (first_rate==0 || first_rate>=(real)0.0000152587890625) && first_rate<=(real)0.05 &&
       isolated_wb>=(real)0.0000152587890625 && isolated_wb<=(real)65536) {
        real notional=q*entry;
        if(isolated_wb>=(real)0.90*notional && cp<=(real)2*entry &&
           notional>=(real)100/THETA_CONFIG(c,6) && entry>=(real)100/THETA_CONFIG(c,4) &&
           (p[0]>0 ? low>=(real)0.5*entry : high<=(real)1.5*entry)) {
            return true;
        }
    }
    return false;
}
#endif
__device__ __forceinline__ real liquidation(real cross,const real* p,const real* c,const real* tiers,
                            int nt,real cp,real low,real high,real* mm) {
    if(p[0]==0) { *mm=0; return -1; }
    real q=fabs(p[0]),n=q*cp;
#if FIXED_SYMBOLS == 1
    if(liquidation_impossible(p,c,tiers,q,n,cp,low,high,bounded_position(q,p[1],cp))) {
        *mm=0;return -1;
    }
#endif
    real rate=tiers[(nt-1)*4+2],amount=tiers[(nt-1)*4+3];
#if THETA_SPECIALIZED
#pragma unroll
#endif
    for(int k=0;k<nt;k++) if(tiers[k*4]<=n && n<tiers[k*4+1]) {
        rate=tiers[k*4+2]; amount=tiers[k*4+3]; break;
    }
    *mm=rnd(n*rate-amount,THETA_CONFIG(c,6));
    real wb=THETA_CONFIG(c,1)!=0?p[2]:cross;
    real price=(wb-*mm+fabs(p[0])*(cp*rate-p[1]*side(p[0])))/(fabs(p[0])*(rate-side(p[0])));
    return price>0 ? rnd(price,THETA_CONFIG(c,4)) : (real)-1;
}
__device__ __forceinline__ void trade(real* cross,real* isolated,real* p,const real* c,real quantity,int direction,
                      real price,bool limit,double* volume,double* trades) {
    if(quantity<=0) return;
    real old=p[0], next=rnd(old+quantity*direction,THETA_CONFIG(c,5));
    real delta=rnd(fabs(next)-fabs(old),THETA_CONFIG(c,5)),profit=0;
    if(delta>0) p[1]=rnd((fabs(old)*p[1]+delta*price)/fabs(next),THETA_CONFIG(c,4));
    else profit=rnd(quantity*(direction>0?p[1]-price:price-p[1]),THETA_CONFIG(c,6));
    real fee=rnd(quantity*price*(limit?THETA_CONFIG(c,8):THETA_CONFIG(c,7)),THETA_CONFIG(c,6));
    *cross=rnd(*cross+profit-fee,THETA_CONFIG(c,6));
    if(THETA_CONFIG(c,1)!=0) {
        real transfer=delta>0 ? rnd(quantity*price*((real)1/THETA_CONFIG(c,0)+(real)0.0015),THETA_CONFIG(c,6)) :
                      (next==0 ? -p[2] : -rnd(quantity*p[1]/THETA_CONFIG(c,0),THETA_CONFIG(c,6)));
        p[2]=rnd(p[2]+transfer,THETA_CONFIG(c,6)); *cross=rnd(*cross-transfer,THETA_CONFIG(c,6));
        *isolated=rnd(*isolated+transfer,THETA_CONFIG(c,6));
    }
    p[0]=next; if(next==0) p[1]=0;
    *volume+=(double)quantity; *trades+=1;
}
#if THETA_PIPELINED
#define THETA_CHUNK_BARS 128
// Only lane zero of a symbol's warp calls this producer. State and the previous
// clamped target persist across chunks exactly as in the serial decision loop.
__device__ __forceinline__ void produce_targets(
    const real* prices,const real* analysis,const real* params,real* state,
    real* direction,real* target,real* output,int symbol,int begin,int bars,
    int features,int parameters,int parameter_symbols) {
    const real* parameter=params+(parameter_symbols==1?0:symbol)*parameters;
    int end=begin+THETA_CHUNK_BARS<bars?begin+THETA_CHUNK_BARS:bars;
    for(int t=begin;t<end;t++) {
        strategy_step(prices,analysis,parameter,state,symbol,t,bars,features,direction,target);
        *target=fmin((real)1,fmax((real)-1,*target));
        output[(t-begin)*2]=*direction;output[(t-begin)*2+1]=*target;
    }
}
#endif
extern "C" __global__
#if FIXED_SYMBOLS == 1
// Balance register usage and concurrency for single-symbol simulation.
__launch_bounds__(256,3)
#endif
void simulate_candidates(
    const real* prices,const real* analysis,const real* params,const real* cfg,const real* tiers_input,
    real* positions,real* states,double* results,double* trace,double* events,int count,int symbols_arg,int bars,int features,
    // parameters is the row stride; strategy parameter count stays in its
    // source contract. Single-symbol 2D rows may include unexamined padding.
    int parameters,int parameter_symbols,int state_size_arg,int nt_arg,real initial) {
    const int symbols=FIXED_SYMBOLS,state_size=FIXED_STATE_SIZE,nt=FIXED_TIERS;
#if THETA_SPECIALIZED
    const real* tiers=theta_specialized_tiers;
#elif THETA_MULTI_TIERS
    const real* tiers=theta_multi_tiers;
#else
    const real* tiers=tiers_input;
#endif
#if THETA_PIPELINED
    // One block: symbol producer warps followed by the serial account warp.
    // All lanes remain alive for every block barrier; only role lane zero works.
    const int candidate=0,role=threadIdx.x/32;
    const bool producer=threadIdx.x%32==0 && role<FIXED_SYMBOLS;
    __shared__ real targets[2][FIXED_SYMBOLS][THETA_CHUNK_BARS*2];
#else
    int candidate=blockIdx.x*blockDim.x+threadIdx.x;
    if(candidate>=count) return;
#endif
#if FIXED_SYMBOLS == 1
    real local_pos[8]={0},local_state[FIXED_STATE_SIZE]={0};
    real* pos=local_pos;real* st=local_state;
#elif THETA_COMPACT
#if THETA_PIPELINED
    real local_pos[FIXED_SYMBOLS*8]={0},local_state[FIXED_STATE_SIZE]={0};
    real producer_direction=0,producer_target=0;
#else
    real local_pos[FIXED_SYMBOLS*8]={0},local_state[FIXED_SYMBOLS*FIXED_STATE_SIZE]={0};
#endif
    real* pos=local_pos;real* st=local_state;
#else
    real* pos=positions+(long long)candidate*symbols*8;
    real* st=states+(long long)candidate*symbols*state_size;
#endif
    real cross=initial,isolated_total=0,margin=initial;
    real allocatable=allocation_limit(initial,allocation_ratio(cfg,symbols)),allocated_total=0;
    bool allocation_pending=false;
    double trades=0,volume=0,liqs=0,sy=0,sxy=0,syy=0,mdd=0;
#if FIXED_SYMBOLS == 1
    // Both values always come directly from a real wallet balance. Retain
    // that exact value in real and promote for the original double statistics.
    real peak=initial,previous_balance=initial;
#else
    double peak=(double)initial;
#endif
#if FIXED_SYMBOLS == 1 || THETA_COMPACT
    double cached_log_balance=0;
#if FIXED_SYMBOLS != 1
    double previous_balance=(double)initial;
#endif
    bool log_balance_valid=false;
#endif
#if FIXED_SYMBOLS == 1
    real previous_stop_entry=0,cached_stop_im=0;
#if !THETA_SAME_STOPS
    real cached_stop_cl=0;
#endif
    int previous_stop_side=0;
    bool stop_prices_valid=false;
#endif
    int first=-1;
#if WRITE_TRACE
#if THETA_PIPELINED
    if(threadIdx.x==FIXED_SYMBOLS*32) {
#endif
    trace[0]=0;
    for(int s=0;s<symbols;s++) trace[s+1]=0;
    trace[symbols+1]=(double)initial;
#if THETA_PIPELINED
    }
#endif
#endif
#if THETA_PIPELINED
    if(producer) produce_targets(prices,analysis,params,st,&producer_direction,&producer_target,
                                targets[0][role],role,0,bars,features,parameters,parameter_symbols);
    __syncthreads();
    for(int chunk=0;chunk<bars;chunk+=THETA_CHUNK_BARS) {
        int slot=(chunk/THETA_CHUNK_BARS)&1;
        // Write only the other slot while the account consumes this one. The
        // preceding barrier made this slot visible and released the other slot.
        if(producer && chunk+THETA_CHUNK_BARS<bars)
            produce_targets(prices,analysis,params,st,&producer_direction,&producer_target,
                            targets[slot^1][role],role,chunk+THETA_CHUNK_BARS,bars,
                            features,parameters,parameter_symbols);
        if(threadIdx.x==FIXED_SYMBOLS*32) {
        int end=chunk+THETA_CHUNK_BARS<bars?chunk+THETA_CHUNK_BARS:bars;
        for(int t=chunk;t<end;t++) {
#else
    for(int t=0;t<bars;t++) {
#endif
        // Decisions use only the current closed bar, then execute on t+1.
#if THETA_PIPELINED
        for(int s=0;s<symbols;s++) {
            pos[s*8+6]=targets[slot][s][(t-chunk)*2];
            pos[s*8+7]=targets[slot][s][(t-chunk)*2+1];
        }
#else
        for(int s=0;s<symbols;s++) {
            real* p=pos+s*8;
            const real* parameter=params+((long long)candidate*parameter_symbols+
                                          (parameter_symbols==1?0:s))*parameters;
#if STRATEGY_INTENT
            const real* c=cfg+s*14;
            real current=prices[((long long)s*bars+t)*4+3];
            real available=THETA_CONFIG(c,1)!=0?cross:
                cross-rnd(current*fabs(p[0])/THETA_CONFIG(c,0),THETA_CONFIG(c,6))+
                rnd((p[0]<0?p[1]-current:current-p[1])*fabs(p[0]),THETA_CONFIG(c,6));
            const AccountSnapshot account={p[0],p[1],p[2],p[3],cross,wallet(cross,isolated_total),available,current,THETA_CONFIG(c,0),p[4]};
            OrderIntent intent={0,0,0,0,0};
            strategy_intent(prices,analysis,parameter,st+s*state_size,s,t,bars,features,&account,&intent);
            p[6]=intent.direction;p[7]=intent.quantity;
            real* request=st+s*state_size+state_size-3;
            request[0]=intent.action;request[1]=intent.order_type;request[2]=intent.price;
#else
            strategy_step(prices,analysis,parameter,st+s*state_size,s,t,bars,features,p+6,p+7);
            p[7]=fmin((real)1,fmax((real)-1,p[7]));
#endif
        }
#endif
        // CPU __updateAccount(ts) refreshes every symbol's currentPrice after
        // each fill, including symbols whose queued handlers run later.
        bool account_updated=false;
        if(t<bars-1) {
#if THETA_COMPACT
#pragma unroll
#endif
            for(int s=0;s<symbols;s++) {
                real* p=pos+s*8; const real* c=cfg+s*14;
#if FIXED_SYMBOLS == 1 || THETA_COMPACT
                // Match the original stop-tracker update before deciding whether
                // a flat position has any executable request. No bar prices are
                // needed for a flat position with HOLD/CLEAR or blocked entry.
                if(THETA_CONFIG(c,13)==0 && p[5]==0 && p[4]!=p[6]) p[4]=0;
                p[5]=0;
                if(p[0]==0) {
#if STRATEGY_INTENT
                    const real* request=st+s*state_size+state_size-3;
                    if(request[0]==0 || request[0]==2) continue;
#else
                    if(p[7]==0 || p[6]==0 || p[4]!=0) continue;
#endif
                }
#endif
                const real* bar=prices+((long long)s*bars+t+1)*4;
                real cp=prices[((long long)s*bars+t)*4+3], current=cp;
#if FIXED_SYMBOLS > 1
                // Queued order prices keep their decision-bar reference (cp).
                // Quantity sizing/liquidation use the globally refreshed mark.
                if(account_updated) current=bar[3];
#endif
                int oldside=side(p[0]); real oldentry=p[1];
                bool has=p[0]!=0;
#if FIXED_SYMBOLS == 1
                if(!stop_prices_valid || oldentry!=previous_stop_entry || oldside!=previous_stop_side) {
                    cached_stop_im=rnd(oldentry*((real)1-oldside*THETA_CONFIG(c,11)),THETA_CONFIG(c,4));
#if !THETA_SAME_STOPS
                    cached_stop_cl=rnd(oldentry*((real)1-oldside*THETA_CONFIG(c,12)),THETA_CONFIG(c,4));
#endif
                    previous_stop_entry=oldentry;previous_stop_side=oldside;stop_prices_valid=true;
                }
                real stop_im=cached_stop_im;
#if THETA_SAME_STOPS
                real stop_cl=cached_stop_im;
#else
                real stop_cl=cached_stop_cl;
#endif
#else
                real stop_im=rnd(oldentry*((real)1-oldside*THETA_CONFIG(c,11)),THETA_CONFIG(c,4));
                real stop_cl=rnd(oldentry*((real)1-oldside*THETA_CONFIG(c,12)),THETA_CONFIG(c,4));
#endif
                real worst=oldside>0?bar[2]:bar[1];
                bool immed=has && THETA_CONFIG(c,11)>=0 && oldside*worst<=oldside*stop_im;
#if FIXED_SYMBOLS == 1 && THETA_SAME_STOPS
                // Valid OHLC encloses the close. With identical stop prices,
                // every close-triggered stop is already immediate-triggered.
                bool fsl=immed;
#else
                bool close=has && THETA_CONFIG(c,12)>=0 && oldside*bar[3]<=oldside*stop_cl;
                bool fsl=immed||close;
#endif
                real fslprice=immed?stop_im:bar[3];
#if FIXED_SYMBOLS == 1 && !STRATEGY_INTENT
                bool skip_order_phases=false;
                real absolute_quantity=fabs(p[0]);
                // With an existing allocation and unchanged side, both order
                // numerators are bounded by |committed-desired|. Restrict all
                // operands so the divide/multiplies stay normal and finite.
                // The 0.001 gap is much larger than the FP32 rounding errors,
                // so either original lot calculation must remain below one.
                if(!fsl && has && oldside==p[6] && p[3]>0 && p[7]!=0 &&
                   bounded_position(absolute_quantity,p[1],current) &&
                   p[3]>=(real)0.0000152587890625 && p[3]<=(real)65536 &&
                   THETA_CONFIG(c,0)<=(real)65536) {
                    real committed=absolute_quantity*p[1]/THETA_CONFIG(c,0);
                    real desired=p[3]*fabs(p[7]);
                    skip_order_phases=fabs(committed-desired)*THETA_CONFIG(c,0)*THETA_CONFIG(c,5)<
                                      (real)0.999*fmin(p[1],current);
                }
                // skip_order_phases implies bounded_position already passed.
                // No order can fill and liquidation cannot touch this bar;
                // retain the common idle account/statistics updates below.
                if(skip_order_phases && liquidation_impossible(p,c,tiers+s*nt*4,
                    absolute_quantity,absolute_quantity*current,current,bar[2],bar[1],true)) continue;
#endif
#if FIXED_SYMBOLS != 1 && !THETA_COMPACT
                if(THETA_CONFIG(c,13)==0 && p[5]==0 && p[4]!=p[6]) p[4]=0;
                p[5]=0;
#endif
                // A failed/no-op handler leaves the same liquidation calculation
                // valid for the remaining handlers. A fill dirties the snapshot.
                real cached_mm=0,cached_lp=-1;bool liquidation_dirty=true;
                // CPU handler queue: CLEAR/EXIT -> ENTRY -> FSL. A resting TEF
                // limit blocks subsequent handlers until this bar is discarded.
#pragma unroll
                for(int phase=0;phase<4;phase++) {
#if FIXED_SYMBOLS == 1 && !STRATEGY_INTENT
                    // Preserve the fixed/unrolled loop and its original final
                    // liquidation check rather than changing loop trip counts.
                    if(skip_order_phases && phase<3) continue;
#endif
#if FIXED_SYMBOLS == 1 || THETA_COMPACT
                    // Skip phases whose original guards force quantity to zero;
                    // leave phase 3 for the final liquidation-only check.
#if STRATEGY_INTENT
                    if(phase==1) continue;
#else
                    if(phase==0 && p[0]==0) continue;
                    if(phase==1 && (p[4]!=0 || p[6]==0 || (p[0]!=0 && side(p[0])!=p[6]))) continue;
#endif
                    if(phase==2 && (!fsl || p[0]==0 || side(p[0])!=oldside)) continue;
                    if(phase==3 && p[0]==0) continue;
#endif
                    int qside=side(p[0]); real quantity=0,price=cp; bool limit=false;
                    real allocated=0,committed=0;
                    if((phase==0 && p[0]!=0) || phase==1 || (STRATEGY_INTENT && phase==0)) {
                        allocated=allocate(allocatable,allocated_total,pos,cfg,symbols,s);
                        committed=fabs(p[0])*p[1]/THETA_CONFIG(c,0);
                    }
#if STRATEGY_INTENT
                    real* request=st+s*state_size+state_size-3;
                    bool entering=request[0]==1;
                    if(phase==0) {
                        limit=request[1]==1;price=limit?rnd(request[2],THETA_CONFIG(c,4)):cp;
                        if(entering && p[4]==0 && (p[6]==1||p[6]==-1) && (p[0]==0||qside==p[6]) && price>0) {
                            real available=THETA_CONFIG(c,1)!=0?cross:
                                cross-rnd(current*fabs(p[0])/THETA_CONFIG(c,0),THETA_CONFIG(c,6))+
                                rnd((p[0]<0?p[1]-current:current-p[1])*fabs(p[0]),THETA_CONFIG(c,6));
                            real remaining=fmax((real)0,fmin(allocated-committed,available));
                            quantity=lot(fmin(fmax((real)0,p[7]),remaining*THETA_CONFIG(c,0)/fmax(current,price)),THETA_CONFIG(c,5));
                        } else if(request[0]==2) quantity=rnd(fabs(p[0]),THETA_CONFIG(c,5));
                    } else if(phase==2 && fsl && qside==oldside) {
                        quantity=rnd(fabs(p[0]),THETA_CONFIG(c,5));price=fslprice;
                    }
                    int direction=phase==0&&entering?(int)p[6]:-qside;
#else
                    if(phase==0 && p[0]!=0) {
                        bool clear=qside!=p[6];
                        if(clear) quantity=rnd(fabs(p[0]),THETA_CONFIG(c,5));
                        else if(p[7]==0) quantity=fabs(p[0]);
                        else {
                            real numerator=fmax((real)0,committed-allocated*fabs(p[7]));
                            if(!(numerator==0 && p[1]>0 && isfinite(p[1])))
                                quantity=target_lot(numerator/p[1]*THETA_CONFIG(c,0),THETA_CONFIG(c,5));
                        }
                        if(quantity!=0) {
                            limit=THETA_CONFIG(c,9)==1 || (THETA_CONFIG(c,9)==2 && !clear);
                            price=limit?rnd(cp*((real)1+qside*THETA_CONFIG(c,10)),THETA_CONFIG(c,4)):cp;
                        }
                    } else if(phase==1 && p[4]==0 && p[6]!=0 && (p[0]==0 || qside==p[6])) {
                        real available=cross;
                        if(THETA_CONFIG(c,1)==0)
                            available=cross-rnd(current*fabs(p[0])/THETA_CONFIG(c,0),THETA_CONFIG(c,6))+
                                      rnd((p[0]<0?p[1]-current:current-p[1])*fabs(p[0]),THETA_CONFIG(c,6));
                        real amount=fmin(allocated*fabs(p[7])-committed,available);
                        real numerator=fmax((real)0,amount);
                        if(!(numerator==0 && current>0 && isfinite(current)))
                            quantity=target_lot(numerator/current*THETA_CONFIG(c,0),THETA_CONFIG(c,5));
                        if(quantity!=0) {
                            limit=THETA_CONFIG(c,9)!=0;
                            price=limit?rnd(cp*((real)1-p[6]*THETA_CONFIG(c,10)),THETA_CONFIG(c,4)):cp;
                        }
                    } else if(phase==2 && fsl && qside==oldside) {
                        quantity=rnd(fabs(p[0]),THETA_CONFIG(c,5));price=fslprice;
                    }
                    int direction=phase==1?(int)p[6]:-qside;
#endif
                    bool fill=quantity>0 && (!limit || (direction>0?bar[2]<price:price<bar[1]));
                    // CPU dispatch skips no-op handlers before comparing the next
                    // actual order against liquidation. Phase 3 checks liquidation
                    // when the queue has no executable requests left.
                    if(quantity<=0 && phase<3) continue;
                    if(liquidation_dirty) {
                        cached_lp=liquidation(cross,p,c,tiers+s*nt*4,nt,current,bar[2],bar[1],&cached_mm);
                        liquidation_dirty=false;
                    }
                    real mm=cached_mm,lp=cached_lp;
                    bool liq=p[0]!=0 && lp>0 && (qside>0?bar[2]<=lp:lp<=bar[1]);
                    real distance=fill?(phase==2&&immed?fmax((real)0,direction>0?bar[0]-price:price-bar[0]):
                                      (limit?fmax((real)0,direction>0?bar[0]-price:price-bar[0]):(real)0)):(real)1e30;
                    real ldistance=qside>0?bar[0]-lp:lp-bar[0];
                    if(liq && (!fill || ldistance<=distance)) {
                        real q=fabs(p[0]);
#if WRITE_EVENTS
                        double* event=events+(((long long)(t+1)*symbols+s)*4+phase)*10;
                        event[0]=1;event[1]=t+1;event[2]=s;event[3]=phase;
                        event[4]=-qside;event[5]=lp;event[6]=q;event[7]=1;event[8]=0;event[9]=5;
#endif
                        real profit=rnd(q*(qside<0?p[1]-lp:lp-p[1])-mm,THETA_CONFIG(c,6));
                        real fee=rnd(q*lp*THETA_CONFIG(c,7),THETA_CONFIG(c,6));
                        real net_profit=profit-fee;
                        if(THETA_CONFIG(c,1)!=0) {
                            real remaining=fmax(p[2]+net_profit,(real)0);
                            isolated_total=rnd(isolated_total-p[2],THETA_CONFIG(c,6));
                            cross=rnd(cross+remaining,THETA_CONFIG(c,6));
                        } else cross=rnd(fmax(cross+net_profit,(real)0),THETA_CONFIG(c,6));
                        p[0]=0;p[1]=0;p[2]=0;p[4]=0;p[5]=0;
                        volume+=(double)q;trades+=1;liqs+=1;
                        if(first<0) first=t+1;
                        allocation_pending=allocations(cross,isolated_total,pos,cfg,symbols,&allocatable,&allocated_total);
                        account_updated=true;
                        break;
                    }
                    if(quantity<=0) continue;
                    if(!fill) break;
#if STRATEGY_INTENT
                    if(phase==0 && entering && p[3]==0) p[3]=allocated;
#else
                    if(phase==1 && p[3]==0) p[3]=allocated;
#endif
#if WRITE_EVENTS
                    double* event=events+(((long long)(t+1)*symbols+s)*4+phase)*10;
                    event[0]=1;event[1]=t+1;event[2]=s;event[3]=phase;
                    event[4]=direction;event[5]=price;event[6]=quantity;event[7]=0;event[8]=limit;
#if STRATEGY_INTENT
                    event[9]=phase==2?(immed?3:4):(entering?0:2);
#else
                    event[9]=phase==2?(immed?3:4):(phase==1?0:(qside!=p[6]?2:1));
#endif
#endif
                    trade(&cross,&isolated_total,p,c,quantity,direction,price,limit,&volume,&trades);
                    if(first<0) first=t+1;
                    if(phase==2 && THETA_CONFIG(c,13)==0) {p[4]=oldside;p[5]=1;}
                    current=bar[3];
                    account_updated=true;
                    allocation_pending=allocations(cross,isolated_total,pos,cfg,symbols,&allocatable,&allocated_total);
                    liquidation_dirty=true;
                }
            }
        }
        if(t<bars-1 && !account_updated && allocation_pending)
            allocation_pending=allocations(cross,isolated_total,pos,cfg,symbols,&allocatable,&allocated_total);
        real wb=wallet(cross,isolated_total);
#if WRITE_TRACE
        if(t<bars-1) {
            double* row=trace+(long long)(t+1)*(symbols+2);
            row[0]=trades;
            for(int s=0;s<symbols;s++) row[s+1]=(double)pos[s*8];
            row[symbols+1]=(double)wb;
        }
#endif
#if FIXED_SYMBOLS == 1 || THETA_COMPACT
        // Margin is only returned at completion; it never drives order logic.
        if(t==bars-1) {
#endif
        AccountSum unrealized;
        for(int s=0;s<symbols;s++) {
            if(pos[s*8]==0) continue;
            real last=prices[((long long)s*bars+(t<bars-1?t+1:t))*4+3];
            real change=pos[s*8]<0?pos[s*8+1]-last:last-pos[s*8+1];
            unrealized.add(rnd(change*fabs(pos[s*8]),THETA_CONFIG(cfg+s*14,6)));
        }
        margin=wb+unrealized.result();
#if FIXED_SYMBOLS == 1 || THETA_COMPACT
        }
#endif
        double balance=(double)wb;
#if FIXED_SYMBOLS == 1
        if(balance!=previous_balance) {
            double next_peak=fmax((double)peak,balance);
            peak=(real)next_peak;
            mdd=fmax(mdd,(next_peak-balance)/next_peak);
        }
#else
        peak=fmax(peak,balance);mdd=fmax(mdd,(peak-balance)/peak);
#endif
        // t=0 execution is bar 1. Last decision has no execution or duplicate
        // sample; regression includes the first trade's bar through final bar.
        if(first>=0 && t<bars-1) {
#if FIXED_SYMBOLS == 1 || THETA_COMPACT
            if(!log_balance_valid || balance!=previous_balance) {
                cached_log_balance=log(fmax(balance,1e-9)/(double)initial);
                previous_balance=balance;
                log_balance_valid=true;
            }
            double x=(double)(t+1-first), y=cached_log_balance;
#else
            double x=(double)(t+1-first), y=log(fmax(balance,1e-9)/(double)initial);
#endif
            sy+=y;sxy+=x*y;syy+=y*y;
        }
    }
#if THETA_PIPELINED
        }
        // Both producer writes and account reads finish before slot reuse.
        __syncthreads();
    }
    if(threadIdx.x!=FIXED_SYMBOLS*32) return;
#endif
    double n=first<0?0:(double)(bars-first), growth=0,intercept=0,volatility=0;
    if(n>1) {
        double sx=n*(n-1)*0.5;
        growth=(n*sxy-sx*sy)/(n*n*(n-1)*(n+1)/12);
        intercept=sy/n-growth*sx/n;
        volatility=sqrt(fmax(0.0,syy/n-(sy/n)*(sy/n)-growth*growth*(n-1)*(n+1)/12));
    }
    double* out=results+(long long)candidate*10;
    out[0]=(double)wallet(cross,isolated_total);out[1]=(double)margin;
    out[2]=trades;out[3]=volume;out[4]=first;
    out[5]=intercept;out[6]=growth;out[7]=volatility;out[8]=mdd;out[9]=liqs;
#if FIXED_SYMBOLS == 1
    for(int j=0;j<8;j++) positions[(long long)candidate*8+j]=pos[j];
#elif THETA_COMPACT
    for(int j=0;j<FIXED_SYMBOLS*8;j++) positions[(long long)candidate*symbols*8+j]=pos[j];
#endif
}
