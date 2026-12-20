#ifndef STRATEGY_ORDERS
#define STRATEGY_ORDERS 0
#endif
#ifndef THETA_STRATEGY_TYPED
#define strategy_real real
#endif
#ifndef THETA_MIXED_STRATEGIES
#define THETA_MIXED_STRATEGIES 0
#endif
#ifndef THETA_TRANSIENT_ORDER
#define THETA_TRANSIENT_ORDER(symbol) 0
#endif
#ifndef THETA_MOMENTUM_SYMBOL
#define THETA_MOMENTUM_SYMBOL(symbol) 0
#endif
#if THETA_CONTINUATION
#define THETA_BAR_OFFSET bar_offset
#define THETA_DEFER_LAST defer_last
#else
#define THETA_BAR_OFFSET 0
#define THETA_DEFER_LAST 0
#endif
#if WRITE_EVENTS
#define THETA_NAN __longlong_as_double((long long)0x7ff8000000000000ULL)
#endif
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
                                           int symbols,real ratio,real* limit,real* allocated_total) {
    AccountSum allocated;
    for(int s=0;s<symbols;s++) {
        real* p=pos+s*8;
        if(p[0]==0) p[3]=0;
        allocated.add(p[3]);
    }
    *limit=allocation_limit(wallet(cross,isolated),ratio);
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
                                        const real* cfg,real ratio,int s) {
    real* p=pos+s*8; const real* c=cfg+s*14;
    if(p[3]>0) return p[3];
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

#if THETA_MULTI_CROSS
__device__ void cross_totals(const real* pos,const real* cfg,const real* tiers,int symbols,int nt,
    const real* prices,int bars,int index,real* maintenance,real* upnl) {
    AccountSum maintenance_sum,upnl_sum;
    for(int s=0;s<symbols;s++) {
        const real* p=pos+s*8;const real* c=cfg+s*14;
        if(THETA_CONFIG(c,1)!=0) continue;
        real cp=prices[((long long)s*bars+index)*4+3],q=fabs(p[0]);
        if(q==0) continue;
        const real* table=tiers+s*nt*4;
        real n=q*cp,rate=table[(nt-1)*4+2],amount=table[(nt-1)*4+3];
        for(int k=0;k<nt;k++) if(table[k*4]<=n&&n<table[k*4+1]) {rate=table[k*4+2];amount=table[k*4+3];break;}
        maintenance_sum.add(rnd(n*rate-amount,THETA_CONFIG(c,6)));
        upnl_sum.add(rnd((p[0]<0?p[1]-cp:cp-p[1])*q,THETA_CONFIG(c,6)));
    }
    *maintenance=maintenance_sum.result();*upnl=upnl_sum.result();
}
__device__ real portfolio_available(real cross,const real* pos,const real* cfg,const real* tiers,
    int symbols,int nt,const real* prices,int bars,int index) {
    // Available margin never consumes maintenance margin. Keep the exact
    // original initial/upnl sum order, without the unused tier search/rounding.
    AccountSum initial_sum,upnl_sum;
    for(int s=0;s<symbols;s++) {
        const real* p=pos+s*8;const real* c=cfg+s*14;
        if(THETA_CONFIG(c,1)!=0) continue;
        real cp=prices[((long long)s*bars+index)*4+3],q=fabs(p[0]);
        initial_sum.add(rnd(cp*q/THETA_CONFIG(c,0),THETA_CONFIG(c,6)));
        if(q==0) continue;
        upnl_sum.add(rnd((p[0]<0?p[1]-cp:cp-p[1])*q,THETA_CONFIG(c,6)));
    }
    return cross-initial_sum.result()+upnl_sum.result();
}
#endif
#if THETA_SLIPPAGE
__device__ real slipped_price(int direction,real quantity,real reference,const real* depth,real scale) {
    if(depth[12]==1||depth[12]==2) return rnd(reference*((real)1+direction*(real)0.0001),scale);
    const real edges[7]={(real)0,(real)0.2,(real)1,(real)2,(real)3,(real)4,(real)5};
    real remaining=quantity,total=0,worst=reference*((real)1+direction*(real)0.05);
    for(int k=0;k<6;k++) {
        real notional=depth[direction>0?6+k:5-k];
        if(notional<=0) continue;
        real start=reference*((real)1+direction*edges[k]/(real)100);
        real end=reference*((real)1+direction*edges[k+1]/(real)100);
        real average=(start+end)/(real)2,capacity=notional/average;
        worst=end;
        if(remaining<=capacity) {
            real ratio=remaining/capacity,reached=start+ratio*(end-start);
            total+=remaining*((start+reached)/(real)2);remaining=0;break;
        }
        total+=notional;remaining-=capacity;
    }
    if(remaining>0) total+=remaining*worst;
    return rnd(total/quantity,scale);
}
#endif
__device__ __forceinline__ real liquidation(real cross,const real* p,const real* c,const real* tiers,
                            int nt,real cp,real low,real high,real* mm
#if THETA_MULTI_CROSS
    ,real cross_mm,real cross_upnl
#endif
    ) {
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
#if THETA_MULTI_CROSS
    real others_mm=0,others_upnl=0;
    if(THETA_CONFIG(c,1)==0) {
        others_mm=cross_mm-*mm;
        real own_upnl=rnd((p[0]<0?p[1]-cp:cp-p[1])*q,THETA_CONFIG(c,6));
        others_upnl=cross_upnl-own_upnl;
    }
    real price=(wb-others_mm+others_upnl-*mm+
#else
    real price=(wb-*mm+
#endif
fabs(p[0])*(cp*rate-p[1]*side(p[0])))/(fabs(p[0])*(rate-side(p[0])));
    return price>0 ? rnd(price,THETA_CONFIG(c,4)) : (real)-1;
}
__device__ __forceinline__ void trade(real* cross,real* isolated,real* p,const real* c,real quantity,int direction,
                      real price,bool limit,double* volume,double* trades
#if WRITE_EVENTS
                      ,double* event
#endif
                      ) {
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
#if WRITE_EVENTS
    event[10]=profit;event[11]=fee;event[12]=next;
    event[13]=next==0?THETA_NAN:p[1];event[14]=wallet(*cross,*isolated);
#endif
    *volume+=(double)quantity; *trades+=1;
}

#if WRITE_EVENTS
// CPU account update computes commitment/risk before allocation reduction.
__device__ void record_account(double* history,int index,const real* prices,int bars,
    const real* pos,const real* cfg,const real* tiers,int symbols,int nt,real cross,real isolated) {
    AccountSum isolated_upnl,cross_upnl,commitments,risks;
#if THETA_MULTI_CROSS
    real cross_mm,cross_pnl;
    cross_totals(pos,cfg,tiers,symbols,nt,prices,bars,index,&cross_mm,&cross_pnl);
#endif
    int committed=0,risked=0;
    for(int s=0;s<symbols;s++) {
        const real* p=pos+s*8;const real* c=cfg+s*14;const real* table=tiers+s*nt*4;
        real cp=prices[((long long)s*bars+index)*4+3],q=fabs(p[0]);
        if(p[0]==0) continue;
        real pnl=rnd((p[0]<0?p[1]-cp:cp-p[1])*q,THETA_CONFIG(c,6));
        if(THETA_CONFIG(c,1)!=0) isolated_upnl.add(pnl);else cross_upnl.add(pnl);
        real cr=THETA_NAN;
        if(p[3]!=0) {cr=rnd((q*p[1]/THETA_CONFIG(c,0))/p[3],(real)100000);commitments.add(cr);committed++;}
        real n=q*cp,rate=table[(nt-1)*4+2],amount=table[(nt-1)*4+3];
        for(int k=0;k<nt;k++) if(table[k*4]<=n&&n<table[k*4+1]) {rate=table[k*4+2];amount=table[k*4+3];break;}
        real mm=rnd(n*rate-amount,THETA_CONFIG(c,6));
        real wb=THETA_CONFIG(c,1)!=0?p[2]:cross;
#if THETA_MULTI_CROSS
        real others_mm=THETA_CONFIG(c,1)!=0?0:cross_mm-mm;
        real others_pnl=THETA_CONFIG(c,1)!=0?0:cross_pnl-pnl;
        real lp=(wb-others_mm+others_pnl-mm+
#else
        real lp=(wb-mm+
#endif
q*(cp*rate-p[1]*side(p[0])))/(q*(rate-side(p[0])));
        lp=lp>0?rnd(lp,THETA_CONFIG(c,4)):(real)0;
        real rl=p[0]>0?(p[1]-cp)/(p[1]-lp):(cp-p[1])/(lp-p[1]);
        if(rl<0) rl=0;
        risks.add(isnan(cr)?rl:cr*rl);risked++;
    }
    double* row=history+(long long)index*4;
    row[0]=wallet(cross,isolated);
    row[1]=(double)(wallet(cross,isolated)+(isolated_upnl.result()+cross_upnl.result()));
    row[2]=committed?rnd(commitments.result()/committed,(real)100000):THETA_NAN;
    row[3]=risked?rnd(risks.result()/risked,(real)100000):THETA_NAN;
}
#if THETA_ACCOUNT_HISTORY_SPLIT
// Allocation can change after each account observation. Retain that one field
// at the original call site, before reduction. The remaining fields change
// only on fills/liquidations, so the final observation's values can be copied
// once at the end of the bar without including later unfilled reservations.
__device__ void capture_account(double* snapshots,int index,const real* prices,int bars,
    const real* pos,const real* cfg,const real* tiers,int symbols,int nt,real cross,real isolated) {
    double* row=snapshots+(long long)index*(FIXED_SYMBOLS*4+2);
    for(int symbol=0;symbol<FIXED_SYMBOLS;symbol++)
        row[symbol*4+3]=(double)pos[symbol*8+3];
}
__device__ void complete_account_snapshot(double* snapshots,int index,const real* pos,real cross,real isolated) {
    double* row=snapshots+(long long)index*(FIXED_SYMBOLS*4+2);
    for(int symbol=0;symbol<FIXED_SYMBOLS;symbol++)
        for(int field=0;field<3;field++) row[symbol*4+field]=(double)pos[symbol*8+field];
    row[FIXED_SYMBOLS*4]=(double)cross;row[FIXED_SYMBOLS*4+1]=(double)isolated;
}
extern "C" __global__ void finish_account_history(const double* snapshots,double* history,
    const real* prices,const real* cfg,const real* tiers_input,int bars,int start_bar) {
    int index=blockIdx.x*blockDim.x+threadIdx.x+start_bar;
    if(index>=bars)return;
#if THETA_SPECIALIZED
    const real* tiers=theta_specialized_tiers;
#elif THETA_MULTI_TIERS
    const real* tiers=theta_multi_tiers;
#else
    const real* tiers=tiers_input;
#endif
    const double* row=snapshots+(long long)index*(FIXED_SYMBOLS*4+2);
    real pos[FIXED_SYMBOLS*8]={0};
    for(int symbol=0;symbol<FIXED_SYMBOLS;symbol++)
        for(int field=0;field<4;field++) pos[symbol*8+field]=(real)row[symbol*4+field];
    record_account(history,index,prices,bars,pos,cfg,tiers,FIXED_SYMBOLS,FIXED_TIERS,
        (real)row[FIXED_SYMBOLS*4],(real)row[FIXED_SYMBOLS*4+1]);
}
#define THETA_RECORD_ACCOUNT capture_account
#define THETA_ACCOUNT_OUTPUT account_snapshots
#else
#define THETA_RECORD_ACCOUNT record_account
#define THETA_ACCOUNT_OUTPUT account_history
#endif
__device__ void capture_tracker(double* event,double* snapshots,double* trackers,long long row,bool first,
    const real* state,const real* tracker,int sl_side,int sl_index) {
    event[15]=sl_side;event[16]=sl_index<0?THETA_NAN:(double)sl_index;
    if(first) {
        for(int k=0;k<MODEL_STATE_SIZE;k++) snapshots[row*MODEL_STATE_SIZE+k]=state[k];
        for(int k=0;k<3;k++) trackers[row*3+k]=tracker[k];
    }
}
#endif

#if THETA_PIPELINED
#define THETA_CHUNK_BARS 128
// Only lane zero of a symbol's warp calls this producer. State and the previous
// clamped target persist across chunks exactly as in the serial decision loop.
__device__ __forceinline__ void produce_targets(
    const strategy_real* prices,const strategy_real* analysis,const strategy_real* params,real* state,
    real* direction,real* target,real* output,int symbol,int begin,int bars,
    int features,int parameters,int parameter_symbols) {
    const strategy_real* parameter=params+(parameter_symbols==1?0:symbol)*parameters;
    int end=begin+THETA_CHUNK_BARS<bars?begin+THETA_CHUNK_BARS:bars;
    for(int t=begin;t<end;t++) {
        strategy_step(prices,analysis,parameter,state,symbol,t,bars,features,direction,target);
        *target=fmin((real)1,fmax((real)-1,*target));
        output[(t-begin)*2]=*direction;output[(t-begin)*2+1]=*target;
    }
}
#endif
// THETA_ORDER_HELPERS

#if THETA_CONTINUATION
// O(symbols * model state), independent of the number of historical bars.
struct SimulationContinuation {
    real cross,isolated_total,margin,allocatable,allocated_total;
    double trades,volume,liqs,sy,sxy,syy,mdd,peak,previous_balance,cached_log_balance;
    int first,allocation_pending,log_balance_valid;
    real positions[FIXED_SYMBOLS*8],states[FIXED_SYMBOLS*FIXED_STATE_SIZE];
    int tracker_side[FIXED_SYMBOLS],tracker_index[FIXED_SYMBOLS];
    real tracker_values[FIXED_SYMBOLS*3];
#if STRATEGY_ORDERS
    OrderIntent pending[FIXED_SYMBOLS];
#endif
#if FIXED_SYMBOLS == 1
    real previous_stop_entry,cached_stop_im,cached_stop_cl;
    int previous_stop_side,stop_prices_valid;
#endif
};
static_assert(sizeof(SimulationContinuation)<=THETA_CONTINUATION_BYTES,"Continuation storage overflow");
#endif

extern "C" __global__
#if FIXED_SYMBOLS == 1
// Balance register usage and concurrency for single-symbol simulation.
__launch_bounds__(256,3)
#endif
void simulate_candidates(
    const real* prices,const strategy_real* analysis,const strategy_real* params,const real* cfg,const real* tiers_input,
    real* positions,real* states,double* results,const real* depth,const long long* timestamps,double* trace,double* events,double* event_states,double* event_tracker,double* account_history,
#if THETA_ACCOUNT_HISTORY_SPLIT
    double* account_snapshots,
#endif
    int count,int symbols_arg,int bars,int features,
    // parameters is the row stride; strategy parameter count stays in its
    // source contract. Single-symbol 2D rows may include unexamined padding.
    int parameters,int parameter_symbols,int state_size_arg,int nt_arg,real initial
#if THETA_CONTINUATION
    ,unsigned char* continuation_input,unsigned char* continuation_output,int resume,int defer_last,int bar_offset
#endif
#if THETA_PARTIAL_LIMIT
    ,const double* liquidity
#endif
#if THETA_STRATEGY_BRIDGE
    ,const strategy_real* strategy_prices
#endif
#if THETA_FINANCIAL_INPUTS
    ,const double* financial_parameters,const double* financial_analysis
#endif
    ) {
#if !THETA_STRATEGY_BRIDGE
    const strategy_real* strategy_prices=prices;
#endif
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
    // Configuration is immutable for this candidate and across continuations.
    // Reuse the identical ordered compensated sum instead of rebuilding it for
    // every order proposal and account refresh.
    const real configured_ratio=allocation_ratio(cfg,symbols);
    real allocatable=allocation_limit(initial,configured_ratio),allocated_total=0;
    bool allocation_pending=false;
    double trades=0,volume=0,liqs=0,sy=0,sxy=0,syy=0,mdd=0;
#if FIXED_SYMBOLS == 1
    // Both values always come directly from a real wallet balance. Retain
    // that exact value in real and promote for the original double statistics.
    real peak=initial,previous_balance=initial;
#else
    double peak=(double)initial;
#endif
#if FIXED_SYMBOLS == 1 || THETA_COMPACT || THETA_SIMULATION_LEDGER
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
#if STRATEGY_ORDERS
    OrderIntent pending[FIXED_SYMBOLS]={};
    OrderIntent queued[FIXED_SYMBOLS*MAX_HANDLERS]={};
    int queued_count[FIXED_SYMBOLS]={};
#endif
#if WRITE_EVENTS
    int tracker_side[FIXED_SYMBOLS]={0},tracker_index[FIXED_SYMBOLS];
    real tracker_values[FIXED_SYMBOLS*3]={0};
    for(int s=0;s<symbols;s++) tracker_index[s]=-1;
    account_history[0]=initial;account_history[1]=initial;
    account_history[2]=THETA_NAN;account_history[3]=THETA_NAN;
#endif
#if THETA_CONTINUATION
    if(resume) {
        const SimulationContinuation* saved=(const SimulationContinuation*)(continuation_input+
            (long long)candidate*THETA_CONTINUATION_BYTES);
        cross=saved->cross;isolated_total=saved->isolated_total;margin=saved->margin;
        allocatable=saved->allocatable;allocated_total=saved->allocated_total;
        allocation_pending=saved->allocation_pending;
        trades=saved->trades;volume=saved->volume;liqs=saved->liqs;
        sy=saved->sy;sxy=saved->sxy;syy=saved->syy;mdd=saved->mdd;peak=saved->peak;first=saved->first;
#if FIXED_SYMBOLS == 1 || THETA_COMPACT || THETA_SIMULATION_LEDGER
        previous_balance=saved->previous_balance;cached_log_balance=saved->cached_log_balance;
        log_balance_valid=saved->log_balance_valid;
#endif
        for(int j=0;j<symbols*8;j++) pos[j]=saved->positions[j];
        for(int j=0;j<symbols*state_size;j++) st[j]=saved->states[j];
        for(int s=0;s<symbols;s++) {
#if WRITE_EVENTS
            tracker_side[s]=saved->tracker_side[s];tracker_index[s]=saved->tracker_index[s];
#endif
#if STRATEGY_ORDERS
            pending[s]=saved->pending[s];
#endif
        }
#if WRITE_EVENTS
        for(int j=0;j<symbols*3;j++) tracker_values[j]=saved->tracker_values[j];
#endif
#if FIXED_SYMBOLS == 1
        previous_stop_entry=saved->previous_stop_entry;cached_stop_im=saved->cached_stop_im;
#if !THETA_SAME_STOPS
        cached_stop_cl=saved->cached_stop_cl;
#endif
        previous_stop_side=saved->previous_stop_side;stop_prices_valid=saved->stop_prices_valid;
#endif
#if WRITE_EVENTS
        THETA_RECORD_ACCOUNT(THETA_ACCOUNT_OUTPUT,0,prices,bars,pos,cfg,tiers,symbols,nt,cross,isolated_total);
#if THETA_ACCOUNT_HISTORY_SPLIT
        complete_account_snapshot(account_snapshots,0,pos,cross,isolated_total);
#endif
#endif
    }
#endif
#if WRITE_TRACE
#if THETA_PIPELINED
    if(threadIdx.x==FIXED_SYMBOLS*32) {
#endif
    trace[0]=trades;
    for(int s=0;s<symbols;s++) trace[s+1]=(double)pos[s*8];
    trace[symbols+1]=(double)wallet(cross,isolated_total);
#if THETA_PIPELINED
    }
#endif
#endif
#if THETA_PIPELINED
    if(producer) produce_targets(strategy_prices,analysis,params,st,&producer_direction,&producer_target,
                                targets[0][role],role,0,bars,features,parameters,parameter_symbols);
    __syncthreads();
    for(int chunk=0;chunk<bars;chunk+=THETA_CHUNK_BARS) {
        int slot=(chunk/THETA_CHUNK_BARS)&1;
        // Write only the other slot while the account consumes this one. The
        // preceding barrier made this slot visible and released the other slot.
        if(producer && chunk+THETA_CHUNK_BARS<bars)
            produce_targets(strategy_prices,analysis,params,st,&producer_direction,&producer_target,
                            targets[slot^1][role],role,chunk+THETA_CHUNK_BARS,bars,
                            features,parameters,parameter_symbols);
        if(threadIdx.x==FIXED_SYMBOLS*32) {
        int end=chunk+THETA_CHUNK_BARS<bars?chunk+THETA_CHUNK_BARS:bars;
        for(int t=chunk;t<end;t++) {
#else
    for(int t=0;t<bars-THETA_DEFER_LAST;t++) {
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
            const strategy_real* parameter=params+((long long)candidate*parameter_symbols+
                                          (parameter_symbols==1?0:s))*parameters;
#if STRATEGY_INTENT
            const real* c=cfg+s*14;
            real current=prices[((long long)s*bars+t)*4+3];
            real available=THETA_CONFIG(c,1)!=0?cross:
                cross-rnd(current*fabs(p[0])/THETA_CONFIG(c,0),THETA_CONFIG(c,6))+
                rnd((p[0]<0?p[1]-current:current-p[1])*fabs(p[0]),THETA_CONFIG(c,6));
#if THETA_MULTI_CROSS
            available=portfolio_available(cross,pos,cfg,tiers,symbols,nt,prices,bars,t);
#endif
            AccountSnapshot account={p[0],p[1],p[2],p[3],cross,wallet(cross,isolated_total),available,current,THETA_CONFIG(c,0),p[4]};
#if THETA_FINANCIAL_INPUTS
            int financial_offset=FINANCIAL_PARAMETER_OFFSET(s),financial_width=FINANCIAL_FEATURE_COUNT(s);
            account.financial_parameters=financial_offset<0?0:financial_parameters+(long long)candidate*FINANCIAL_PARAMETER_COUNT+financial_offset;
            account.financial_analysis=financial_width?financial_analysis+(long long)bars*FINANCIAL_FEATURE_OFFSET(s)+(long long)t*financial_width:0;
#endif
#if WRITE_EVENTS && TRACE_MOMENTUM
            strategy_real previous_close=(strategy_real)st[s*state_size],previous_timestamp=(strategy_real)st[s*state_size+1];
            strategy_real decision_timestamp=analysis[((long long)s*bars+t)*features];
#endif
#if STRATEGY_ORDERS
            account.pending_action=pending[s].action;
            account.pending_direction=pending[s].action?pending[s].direction:0;
            account.pending_quantity=pending[s].action?pending[s].quantity:0;
            account.pending_price=pending[s].action?pending[s].price:0;
            account.pending_order_type=pending[s].action?pending[s].order_type:0;
            account.timestamp=timestamps[t];
            for(int k=0;k<MAX_HANDLERS;k++) queued[s*MAX_HANDLERS+k]=OrderIntent{};
            queued_count[s]=0;
#if THETA_MIXED_STRATEGIES
            // Target callbacks may retain their previous outputs on missing
            // inputs. The homogeneous ABI keeps these outputs in pos, outside
            // model state cleared by liquidation; seed the same values here.
            if(THETA_TRANSIENT_ORDER(s))
                strategy_set_target(st+s*state_size,s,p[6],p[7]);
#endif
            strategy_orders(strategy_prices,analysis,parameter,st+s*state_size,s,t,bars,features,&account,
                queued+s*MAX_HANDLERS,queued_count+s);
            if(queued_count[s]<0||queued_count[s]>MAX_HANDLERS) {
                results[(long long)candidate*10]=0.0/0.0;return;
            }
            OrderIntent intent={};
            for(int k=0;k<queued_count[s];k++) if(queued[s*MAX_HANDLERS+k].action==1
#if THETA_PARTIAL_LIMIT && (TRACE_MOMENTUM || THETA_MIXED_STRATEGIES)
                ||((TRACE_MOMENTUM || THETA_MOMENTUM_SYMBOL(s))&&queued[s*MAX_HANDLERS+k].action==2)
#endif
                ) {intent=queued[s*MAX_HANDLERS+k];break;}
#else
            OrderIntent intent={0,0,0,0,0};
            strategy_intent(strategy_prices,analysis,parameter,st+s*state_size,s,t,bars,features,&account,&intent);
#endif
            p[6]=intent.direction;p[7]=intent.quantity;
#if WRITE_EVENTS && TRACE_MOMENTUM
            real* tv=tracker_values+s*3;tv[0]=THETA_NAN;tv[1]=0;tv[2]=0;
            if(previous_close!=0) {
                if(decision_timestamp<=previous_timestamp) tv[1]=1;
                else {
                    tv[0]=(strategy_real)current/previous_close-(strategy_real)1;tv[1]=2;
#if THETA_PARTIAL_LIMIT && STRATEGY_ORDERS
                if(account.pending_action!=0) tv[1]=3;
                else
#endif
                    if(p[0]!=0) {tv[1]=intent.action==2?4:5;if(intent.action==2)tv[2]=2;}
                    else if(intent.action==1) {tv[1]=intent.direction>0?6:7;tv[2]=intent.direction;}
                }
            }
#endif
            real* request=st+s*state_size+state_size-3;
            request[0]=intent.action;request[1]=intent.order_type;request[2]=intent.price;
#if STRATEGY_ORDERS && THETA_MIXED_STRATEGIES
            if(THETA_TRANSIENT_ORDER(s))
                strategy_target(st+s*state_size,s,p+6,p+7);
#endif
#else
            strategy_step(strategy_prices,analysis,parameter,st+s*state_size,s,t,bars,features,p+6,p+7);
#if WRITE_EVENTS && TRACE_PATHFINDER
            const strategy_real* a=analysis+((long long)s*bars+t)*features;
            if(!isnan(a[2])&&st[s*state_size+4]>(real)0.5&&st[s*state_size+6]>(real)0.5) {
                strategy_real biased=(strategy_real)st[s*state_size+3]+parameter[1];
                tracker_values[s*3]=biased>parameter[0]?1:(biased < -parameter[0]?-1:0);
            }
#endif
            p[7]=fmin((real)1,fmax((real)-1,p[7]));
#endif
#if WRITE_EVENTS && THETA_MIXED_STRATEGIES
            strategy_tracker(st+s*state_size,s,tracker_values+s*3);
#endif
        }
#endif
        // CPU __updateAccount(ts) refreshes every symbol's currentPrice after
        // each fill, including symbols whose queued handlers run later.
#if WRITE_EVENTS
        for(int s=0;s<symbols;s++) {
#if STRATEGY_INTENT
            bool has_signal=THETA_TRANSIENT_ORDER(s)||st[s*state_size+state_size-3]==1;
#else
            bool has_signal=true;
#endif
            if(has_signal&&tracker_index[s]>=0&&tracker_index[s]<t+THETA_BAR_OFFSET&&tracker_side[s]!=(int)pos[s*8+6]) {
                tracker_side[s]=0;tracker_index[s]=-1;
            }
        }
#endif
        bool account_updated=false;
        if(t<bars-1) {
#if THETA_MULTI_CROSS
            // Maintenance/PNL depend only on positions and the shared mark
            // index. Reuse the same ordered sums until any fill changes that
            // state (and can switch the mark from t to t+1). Never carry this
            // snapshot across bars or continuation checkpoints.
            real checked_cross_mm=0,checked_cross_pnl=0;
            bool cross_totals_valid=false;
#endif
#if THETA_COMPACT
#pragma unroll
#endif
            for(int s=0;s<symbols;s++) {
                real* p=pos+s*8; const real* c=cfg+s*14;
#if FIXED_SYMBOLS == 1 || THETA_COMPACT || THETA_SIMULATION_LEDGER
                // Match the original stop-tracker update before deciding whether
                // a flat position has any executable request. No bar prices are
                // needed for a flat position with HOLD/CLEAR or blocked entry.
                #if STRATEGY_ORDERS
#if THETA_MIXED_STRATEGIES
                if(THETA_TRANSIENT_ORDER(s)) {
                    if(THETA_CONFIG(c,13)==0 && p[5]==0 && p[4]!=p[6]) p[4]=0;
                } else
#endif
                if(p[5]==0&&p[6]!=0&&p[4]!=p[6]) p[4]=0;
#else
                if(THETA_CONFIG(c,13)==0 && p[5]==0 && p[4]!=p[6]) p[4]=0;
#endif
                p[5]=0;
                if(p[0]==0) {
#if STRATEGY_INTENT
                    const real* request=st+s*state_size+state_size-3;
#if STRATEGY_ORDERS
#if THETA_MIXED_STRATEGIES
                    if(THETA_TRANSIENT_ORDER(s)) {
                        if(p[7]==0 || p[6]==0 || p[4]!=0) continue;
                    } else
#endif
                    if(pending[s].action==0&&queued_count[s]==0) continue;
#else
                    if(request[0]==0 || request[0]==2) continue;
#endif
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
#if THETA_SIMULATION_LEDGER
                // Disabled stops and flat positions cannot consume either
                // threshold below. Keep enabled thresholds in their original
                // arithmetic order; no persistent stop cache is introduced.
                real stop_im=0,stop_cl=0;
                if(has&&THETA_CONFIG(c,11)>=0)
                    stop_im=rnd(oldentry*((real)1-oldside*THETA_CONFIG(c,11)),THETA_CONFIG(c,4));
                if(has&&THETA_CONFIG(c,12)>=0)
                    stop_cl=rnd(oldentry*((real)1-oldside*THETA_CONFIG(c,12)),THETA_CONFIG(c,4));
#else
                real stop_im=rnd(oldentry*((real)1-oldside*THETA_CONFIG(c,11)),THETA_CONFIG(c,4));
                real stop_cl=rnd(oldentry*((real)1-oldside*THETA_CONFIG(c,12)),THETA_CONFIG(c,4));
#endif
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
#if FIXED_SYMBOLS != 1 && !THETA_COMPACT && !THETA_SIMULATION_LEDGER
                #if STRATEGY_ORDERS
#if THETA_MIXED_STRATEGIES
                if(THETA_TRANSIENT_ORDER(s)) {
                    if(THETA_CONFIG(c,13)==0 && p[5]==0 && p[4]!=p[6]) p[4]=0;
                } else
#endif
                if(p[5]==0&&p[6]!=0&&p[4]!=p[6]) p[4]=0;
#else
                if(THETA_CONFIG(c,13)==0 && p[5]==0 && p[4]!=p[6]) p[4]=0;
#endif
                p[5]=0;
#endif
                // A failed/no-op handler leaves the same liquidation calculation
                // valid for the remaining handlers. A fill dirties the snapshot.
                real cached_mm=0,cached_lp=-1;bool liquidation_dirty=true;
                // CPU handler queue: CLEAR/EXIT -> ENTRY -> FSL. A resting TEF
                // limit blocks subsequent handlers until this bar is discarded.
#if WRITE_EVENTS
                // Intent skips phase 1: at most one request plus stop/liquidation.
                // Target phase 2 fills always flatten; phase 3 then cannot fill.
                int event_count=0;
#endif
#if THETA_PARTIAL_LIMIT
                const double* liquidity_row=liquidity+((long long)s*bars+t+1)*3;
                double base_volume=liquidity_row[0],taker_buy=liquidity_row[1],source=liquidity_row[2];
                bool usable_liquidity=isfinite(base_volume)&&isfinite(taker_buy)&&taker_buy>=0&&taker_buy<=base_volume&&
                    source>=0&&source<=4&&source==floor(source)&&source!=1&&source!=2;
                double buy_capacity=usable_liquidity?liquidity_units(base_volume,taker_buy,true,THETA_CONFIG(c,5)):0;
                double sell_capacity=usable_liquidity?liquidity_units(base_volume,taker_buy,false,THETA_CONFIG(c,5)):0;
                double buy_consumed=0,sell_consumed=0;
#endif
#if STRATEGY_ORDERS
                int handler_cursor=0;
#if THETA_PARTIAL_LIMIT
                if(pending[s].expiration!=0&&pending[s].expiration<=timestamps[t+1]) pending[s].action=0;
#endif
                if(fsl&&!THETA_TRANSIENT_ORDER(s)) pending[s].action=0;
                else {
                    for(int k=0;k<queued_count[s];k++) {
                        const OrderIntent* cancel=queued+s*MAX_HANDLERS+k;
                        if(cancel->action==4&&(cancel->expiration==0||cancel->expiration>timestamps[t+1])&&
                           pending[s].action!=0&&cancel->direction==pending[s].direction) pending[s].action=0;
                    }
                }
                for(int iteration=0;iteration<(THETA_TRANSIENT_ORDER(s)?4:MAX_HANDLERS+2);iteration++) {
                    int phase=THETA_TRANSIENT_ORDER(s)?iteration:(fsl?2:0);
                    if(!THETA_TRANSIENT_ORDER(s)&&!fsl&&pending[s].action==0) {
                        real order_allocated=allocate(allocatable,allocated_total,pos,cfg,configured_ratio,s);
                        real order_available=cross;
#if THETA_MULTI_CROSS
                        order_available=portfolio_available(cross,pos,cfg,tiers,symbols,nt,prices,bars,account_updated?t+1:t);
#else
                        if(THETA_CONFIG(c,1)==0) order_available=cross-rnd(current*fabs(p[0])/THETA_CONFIG(c,0),THETA_CONFIG(c,6))+
                            rnd((p[0]<0?p[1]-current:current-p[1])*fabs(p[0]),THETA_CONFIG(c,6));
#endif
                        while(handler_cursor<queued_count[s]) {
                            const OrderIntent* handler=queued+s*MAX_HANDLERS+handler_cursor++;
                            if(prepare_order(pending+s,handler,p,c,order_allocated,order_available,current,cp,
                                timestamps[t+1],THETA_ALLOWED_SIDE(s))) break;
                        }
                        if(pending[s].action==0) phase=3;
                        else if(pending[s].action==1&&p[3]==0) {
                            // CPU applies the reservation when accepting an
                            // ENTRY, before a LIMIT has any fill. Later symbols
                            // and the next bar must see the same account total.
                            p[3]=order_allocated;
                            allocated_total=rnd(allocated_total+order_allocated,THETA_CONFIG(c,6));
                        }
                    }
                    if(!THETA_TRANSIENT_ORDER(s)&&fsl&&p[0]==0) phase=3;
#else
#pragma unroll
                for(int phase=0;phase<4;phase++) {
#endif
#if FIXED_SYMBOLS == 1 && !STRATEGY_INTENT
                    // Preserve the fixed/unrolled loop and its original final
                    // liquidation check rather than changing loop trip counts.
                    if(skip_order_phases && phase<3) continue;
#endif
#if FIXED_SYMBOLS == 1 || THETA_COMPACT || THETA_SIMULATION_LEDGER
                    // Skip phases whose original guards force quantity to zero;
                    // leave phase 3 for the final liquidation-only check.
#if STRATEGY_INTENT
                    if(phase==1&&!THETA_TRANSIENT_ORDER(s)) continue;
#else
                    if(phase==0 && p[0]==0) continue;
                    if(phase==1 && (p[4]!=0 || p[6]==0 || (p[0]!=0 && side(p[0])!=p[6]))) continue;
#endif
                    if(phase==2 && (!fsl || p[0]==0 || side(p[0])!=oldside)) continue;
                    if(phase==3 && p[0]==0) continue;
#endif
                    int qside=side(p[0]); real quantity=0,price=cp; bool limit=false;
                    int direction=0;
                    real allocated=0,committed=0;
                    if((phase==0 && p[0]!=0) || phase==1 || (STRATEGY_INTENT && phase==0)) {
                        allocated=allocate(allocatable,allocated_total,pos,cfg,configured_ratio,s);
                        committed=fabs(p[0])*p[1]/THETA_CONFIG(c,0);
                    }
#if STRATEGY_INTENT
                    real* request=st+s*state_size+state_size-3;
#if STRATEGY_ORDERS
                    bool entering=pending[s].action==1;
#if THETA_MIXED_STRATEGIES
                    if(!THETA_TRANSIENT_ORDER(s)) {
#endif
                    if(phase==0&&pending[s].action!=0) {
                        quantity=pending[s].quantity;price=pending[s].price;limit=pending[s].order_type==1;
                    } else if(phase==2&&fsl&&qside==oldside) {
                        quantity=rnd(fabs(p[0]),THETA_CONFIG(c,5));price=fslprice;
                    }
                    direction=phase==0?pending[s].direction:-qside;
#if THETA_MIXED_STRATEGIES
                    }
#endif
#else
                    bool entering=request[0]==1;
                    if(phase==0) {
                        limit=request[1]==1;price=limit?rnd(request[2],THETA_CONFIG(c,4)):cp;
                        if(entering && p[4]==0 && (p[6]==1||p[6]==-1) && (p[0]==0||qside==p[6]) && price>0) {
                            real available=THETA_CONFIG(c,1)!=0?cross:
                                cross-rnd(current*fabs(p[0])/THETA_CONFIG(c,0),THETA_CONFIG(c,6))+
                                rnd((p[0]<0?p[1]-current:current-p[1])*fabs(p[0]),THETA_CONFIG(c,6));
#if THETA_MULTI_CROSS
                            available=portfolio_available(cross,pos,cfg,tiers,symbols,nt,prices,bars,account_updated?t+1:t);
#endif
                            real remaining=fmax((real)0,fmin(allocated-committed,available));
                            quantity=lot(fmin(fmax((real)0,p[7]),remaining*THETA_CONFIG(c,0)/fmax(current,price)),THETA_CONFIG(c,5));
                        } else if(request[0]==2) quantity=rnd(fabs(p[0]),THETA_CONFIG(c,5));
                    } else if(phase==2 && fsl && qside==oldside) {
                        quantity=rnd(fabs(p[0]),THETA_CONFIG(c,5));price=fslprice;
                    }
                    direction=phase==0&&entering?(int)p[6]:-qside;
#endif
#endif
#if !STRATEGY_INTENT || (STRATEGY_ORDERS && THETA_MIXED_STRATEGIES)
#if STRATEGY_INTENT
                    if(THETA_TRANSIENT_ORDER(s)) {
#endif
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
                        real needed=allocated*fabs(p[7])-committed;
                        // A nonpositive need cannot create a lot at a valid
                        // current price, regardless of available funds. Keep
                        // the original fmin/fmax path for unordered/invalid
                        // arithmetic and retain the final liquidation phase.
                        if(!(needed<=0 && current>0 && isfinite(current))) {
                            real available=cross;
                            if(THETA_CONFIG(c,1)==0)
                                available=cross-rnd(current*fabs(p[0])/THETA_CONFIG(c,0),THETA_CONFIG(c,6))+
                                          rnd((p[0]<0?p[1]-current:current-p[1])*fabs(p[0]),THETA_CONFIG(c,6));
#if THETA_MULTI_CROSS
                            available=portfolio_available(cross,pos,cfg,tiers,symbols,nt,prices,bars,account_updated?t+1:t);
#endif
                            real amount=fmin(needed,available);
                            real numerator=fmax((real)0,amount);
                            if(!(numerator==0 && current>0 && isfinite(current)))
                                quantity=target_lot(numerator/current*THETA_CONFIG(c,0),THETA_CONFIG(c,5));
                        }
                        if(quantity!=0) {
                            limit=THETA_CONFIG(c,9)!=0;
                            price=limit?rnd(cp*((real)1-p[6]*THETA_CONFIG(c,10)),THETA_CONFIG(c,4)):cp;
                        }
                    } else if(phase==2 && fsl && qside==oldside) {
                        quantity=rnd(fabs(p[0]),THETA_CONFIG(c,5));price=fslprice;
                    }
                    direction=phase==1?(int)p[6]:-qside;
#if STRATEGY_INTENT
                    }
#endif
#endif
#if (!STRATEGY_INTENT && !THETA_TARGET_ALL_MARKET) || (STRATEGY_ORDERS && THETA_MIXED_STRATEGIES)
                    // CPU TEF ENTRY reserves allocation when the order is
                    // created, even if this LIMIT never fills (or has no
                    // executable partial-fill volume). Later symbols and the
                    // next bar see it until the next account update releases it.
                    if((!STRATEGY_INTENT||THETA_TRANSIENT_ORDER(s)) && phase==1 && quantity>0 && p[3]==0) {
                        p[3]=allocated;
                        allocated_total=rnd(allocated_total+allocated,THETA_CONFIG(c,6));
                    }
#endif
                    bool fill=quantity>0 && (!limit || (direction>0?bar[2]<price:price<bar[1]));
                    // CPU dispatch skips no-op handlers before comparing the next
                    // actual order against liquidation. Phase 3 checks liquidation
                    // when the queue has no executable requests left.
                    if(quantity<=0 && phase<3) continue;
                    if(liquidation_dirty) {
                        #if THETA_MULTI_CROSS
                        // Flat positions return before consuming totals; an
                        // isolated position's liquidation excludes other CROSS
                        // holdings. Preserve the original sum for actual CROSS.
                        if(p[0]!=0 && THETA_CONFIG(c,1)==0 && !cross_totals_valid) {
                            cross_totals(pos,cfg,tiers,symbols,nt,prices,bars,account_updated?t+1:t,
                                &checked_cross_mm,&checked_cross_pnl);
                            cross_totals_valid=true;
                        }
#endif
                        cached_lp=liquidation(cross,p,c,tiers+s*nt*4,nt,current,bar[2],bar[1],&cached_mm
#if THETA_MULTI_CROSS
                            ,checked_cross_mm,checked_cross_pnl
#endif
                        );
                        liquidation_dirty=false;
                    }
                    real mm=cached_mm,lp=cached_lp;
                    bool liq=p[0]!=0 && lp>0 && (qside>0?bar[2]<=lp:lp<=bar[1]);
#if THETA_PARTIAL_LIMIT
                    if(limit&&phase!=2) {
                        double remaining=direction>0?buy_capacity-buy_consumed:sell_capacity-sell_consumed;
                        quantity=fmin(quantity,(real)(fmax(0.0,remaining)/(double)THETA_CONFIG(c,5)));
                        fill=fill&&quantity>0;
                    }
#endif
#if STRATEGY_ORDERS
                    real execution_price=price;
#if THETA_SLIPPAGE
                    if(fill&&!limit) execution_price=slipped_price(direction,quantity,price,depth+((long long)s*bars+t)*13,THETA_CONFIG(c,4));
#endif
                    if(phase==0&&!THETA_TRANSIENT_ORDER(s)) {
                        bool valid=(pending[s].action==1)?
                            ((side(p[0])==0||side(p[0])==direction)&&(THETA_ALLOWED_SIDE(s)==0||THETA_ALLOWED_SIDE(s)==direction)&&
                             (THETA_CONFIG(c,13)!=0||p[4]==0)):
                            (quantity<=fabs(p[0])&&side(p[0])==-direction);
                        if(valid&&pending[s].action==1) {
                            real available=cross;
#if THETA_MULTI_CROSS
                            available=portfolio_available(cross,pos,cfg,tiers,symbols,nt,prices,bars,account_updated?t+1:t);
#else
                            if(THETA_CONFIG(c,1)==0) available=cross-rnd(current*fabs(p[0])/THETA_CONFIG(c,0),THETA_CONFIG(c,6))+
                                rnd((p[0]<0?p[1]-current:current-p[1])*fabs(p[0]),THETA_CONFIG(c,6));
#endif
                            OrderIntent request_copy=pending[s];
                            real bound=explicit_order_quantity(&request_copy,p,c,p[3]>0?p[3]:allocated,available,current,execution_price);
                            valid=quantity<=bound;
                        }
                        if(!valid) fill=false;
                    }
#endif
                    real distance=fill?(phase==2&&immed?fmax((real)0,direction>0?bar[0]-price:price-bar[0]):
                                      (limit?fmax((real)0,direction>0?bar[0]-price:price-bar[0]):(real)0)):(real)1e30;
                    real ldistance=qside>0?bar[0]-lp:lp-bar[0];
                    if(liq && (!fill || ldistance<=distance)) {
                        real q=fabs(p[0]);
#if WRITE_EVENTS
                        double* event=events+(((long long)(t+1)*symbols+s)*EVENT_SLOTS+event_count)*17;
                        event[0]=1;event[1]=t+1;event[2]=s;event[3]=phase;
                        capture_tracker(event,event_states,event_tracker,(long long)(t+1)*symbols+s,event_count==0,
                            st+s*state_size,tracker_values+s*3,tracker_side[s],tracker_index[s]);
                        event_count++;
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
#if STRATEGY_ORDERS
                        pending[s].action=0;
#endif
                        p[0]=0;p[1]=0;p[2]=0;p[4]=0;p[5]=0;
#if !THETA_PIPELINED
                        // Original CPU liquidation clears the whole strategy tracker.
                        for(int k=0;k<state_size;k++) st[s*state_size+k]=0;
#endif
#if WRITE_EVENTS
                        event[10]=profit;event[11]=fee;event[12]=0;event[13]=THETA_NAN;event[14]=wallet(cross,isolated_total);
                        tracker_side[s]=0;tracker_index[s]=-1;
                        for(int k=0;k<3;k++) tracker_values[s*3+k]=0;
                        THETA_RECORD_ACCOUNT(THETA_ACCOUNT_OUTPUT,t+1,prices,bars,pos,cfg,tiers,symbols,nt,cross,isolated_total);
#endif
                        volume+=(double)q;trades+=1;liqs+=1;
                        if(first<0) first=t+1+THETA_BAR_OFFSET;
                        allocation_pending=allocations(cross,isolated_total,pos,cfg,symbols,configured_ratio,&allocatable,&allocated_total);
                        account_updated=true;
#if THETA_MULTI_CROSS
                        cross_totals_valid=false;
#endif
                        break;
                    }
#if THETA_PARTIAL_LIMIT
                    if(limit&&quantity<=0) break;
#endif
                    if(quantity<=0) continue;
                    if(!fill) break;
#if STRATEGY_ORDERS
                    price=execution_price;
#elif THETA_SLIPPAGE
                    if(!limit) price=slipped_price(direction,quantity,price,depth+((long long)s*bars+t)*13,THETA_CONFIG(c,4));
#endif
#if THETA_SIMULATION_LEDGER && THETA_TARGET_ALL_MARKET
                    // Every flat allocation was already released at the last
                    // refresh: TARGET MARKET cannot leave a resting request.
                    // An existing nonflat allocation therefore leaves the
                    // entire ordered allocation sum unchanged unless this
                    // trade flattens the position or the new limit reduces it.
                    bool unchanged_allocation=p[0]!=0&&p[3]>0&&!allocation_pending;
#endif
#if STRATEGY_INTENT
                    // Persistent orders allocate when their handler is accepted,
                    // as CPU __processTradeHandlers does. A resting flat order's
                    // allocation may since have been released by __updateAccount;
                    // executing that existing request does not allocate again.
#if !STRATEGY_ORDERS
                    if(phase==0 && entering && p[3]==0) p[3]=allocated;
#endif
#elif THETA_TARGET_ALL_MARKET
                    // Validated TARGET-only, all-MARKET settings cannot leave
                    // an unfilled reservation. Restore the original assignment
                    // immediately before the trade; no interim total is read.
                    if(phase==1 && p[3]==0) p[3]=allocated;
#endif
#if WRITE_EVENTS
                    double* event=events+(((long long)(t+1)*symbols+s)*EVENT_SLOTS+event_count)*17;
                    event[0]=1;event[1]=t+1;event[2]=s;event[3]=phase;
                    capture_tracker(event,event_states,event_tracker,(long long)(t+1)*symbols+s,event_count==0,
                        st+s*state_size,tracker_values+s*3,tracker_side[s],tracker_index[s]);
                    event_count++;
                    event[4]=direction;event[5]=price;event[6]=quantity;event[7]=0;event[8]=limit;
#if STRATEGY_INTENT
                    #if STRATEGY_ORDERS
                    if(THETA_TRANSIENT_ORDER(s))
                        event[9]=phase==2?(immed?3:4):(phase==1?0:(qside!=p[6]?2:1));
                    else event[9]=phase==2?(immed?3:4):(entering?0:(pending[s].action==2?2:1));
#else
                    event[9]=phase==2?(immed?3:4):(entering?0:2);
#endif
#else
                    event[9]=phase==2?(immed?3:4):(phase==1?0:(qside!=p[6]?2:1));
#endif
#endif
                    trade(&cross,&isolated_total,p,c,quantity,direction,price,limit,&volume,&trades
#if WRITE_EVENTS
                        ,event
#endif
                    );
#if WRITE_EVENTS
                    if(phase==2) {tracker_side[s]=oldside;tracker_index[s]=t+1+THETA_BAR_OFFSET;}
                    THETA_RECORD_ACCOUNT(THETA_ACCOUNT_OUTPUT,t+1,prices,bars,pos,cfg,tiers,symbols,nt,cross,isolated_total);
#endif
#if STRATEGY_ORDERS
                    if(phase==0&&!THETA_TRANSIENT_ORDER(s)) {
#if THETA_PARTIAL_LIMIT
                        if(limit) pending[s].quantity=rnd(pending[s].quantity-quantity,THETA_CONFIG(c,5));
                        if(!limit||pending[s].quantity<=0)
#endif
                            pending[s].action=0;
                    }
#endif
#if THETA_PARTIAL_LIMIT
                    if(limit) {
                        double units=nearbyint((double)quantity*(double)THETA_CONFIG(c,5));
                        if(direction>0) buy_consumed+=units;
                        else sell_consumed+=units;
                    }
#endif
                    if(first<0) first=t+1+THETA_BAR_OFFSET;
                    if(phase==2 && ((STRATEGY_ORDERS&&!THETA_TRANSIENT_ORDER(s))||THETA_CONFIG(c,13)==0)) {p[4]=oldside;p[5]=1;}
                    current=bar[3];
                    account_updated=true;
#if THETA_MULTI_CROSS
                    cross_totals_valid=false;
#endif
#if THETA_SIMULATION_LEDGER && THETA_TARGET_ALL_MARKET
                    bool reuse_allocation=unchanged_allocation&&p[0]!=0;
                    real next_allocatable=0;
                    if(reuse_allocation) {
                        next_allocatable=allocation_limit(wallet(cross,isolated_total),configured_ratio);
                        reuse_allocation=allocated_total<=next_allocatable;
                    }
                    if(reuse_allocation) allocatable=next_allocatable;
                    else
#endif
                    allocation_pending=allocations(cross,isolated_total,pos,cfg,symbols,configured_ratio,&allocatable,&allocated_total);
                    liquidation_dirty=true;
#if STRATEGY_ORDERS
                    if(phase==2) break;
#endif
                }
#if STRATEGY_ORDERS && THETA_MIXED_STRATEGIES
                // TARGET handlers are rebuilt after every closed bar. Other
                // strategies retain the existing persistent-order lifecycle.
                if(THETA_TRANSIENT_ORDER(s)) pending[s].action=0;
#endif
            }
        }
#if WRITE_EVENTS
        if(t<bars-1&&!account_updated)
            THETA_RECORD_ACCOUNT(THETA_ACCOUNT_OUTPUT,t+1,prices,bars,pos,cfg,tiers,symbols,nt,cross,isolated_total);
#if THETA_ACCOUNT_HISTORY_SPLIT
        if(t<bars-1)
            complete_account_snapshot(account_snapshots,t+1,pos,cross,isolated_total);
#endif
#endif
#if STRATEGY_ORDERS || (!STRATEGY_INTENT && !THETA_TARGET_ALL_MARKET)
        // CPU __updateAccount releases every flat position's allocation even
        // while an order remains unfilled. An account update after an earlier
        // symbol's fill precedes later reservations; those persist to the next
        // bar. Only an otherwise idle bar performs this final account update.
        if(t<bars-1 && !account_updated) {
            bool release_pending_allocation=allocation_pending;
            for(int s=0;s<symbols && !release_pending_allocation;s++)
                if(pos[s*8]==0 && pos[s*8+3]!=0) release_pending_allocation=true;
            if(release_pending_allocation)
                allocation_pending=allocations(cross,isolated_total,pos,cfg,symbols,configured_ratio,&allocatable,&allocated_total);
        }
#else
        if(t<bars-1 && !account_updated && allocation_pending)
            allocation_pending=allocations(cross,isolated_total,pos,cfg,symbols,configured_ratio,&allocatable,&allocated_total);
#endif
        real wb=wallet(cross,isolated_total);
#if WRITE_TRACE
        if(t<bars-1) {
            double* row=trace+(long long)(t+1)*(symbols+2);
            row[0]=trades;
            for(int s=0;s<symbols;s++) row[s+1]=(double)pos[s*8];
            row[symbols+1]=(double)wb;
        }
#endif
#if FIXED_SYMBOLS == 1 || THETA_COMPACT || THETA_SIMULATION_LEDGER
        // Margin is only returned at completion; it never drives order logic.
        if(t==bars-1-THETA_DEFER_LAST) {
#endif
        AccountSum unrealized;
        for(int s=0;s<symbols;s++) {
            if(pos[s*8]==0) continue;
            real last=prices[((long long)s*bars+(t<bars-1?t+1:t))*4+3];
            real change=pos[s*8]<0?pos[s*8+1]-last:last-pos[s*8+1];
            unrealized.add(rnd(change*fabs(pos[s*8]),THETA_CONFIG(cfg+s*14,6)));
        }
        margin=wb+unrealized.result();
#if FIXED_SYMBOLS == 1 || THETA_COMPACT || THETA_SIMULATION_LEDGER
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
#if FIXED_SYMBOLS == 1 || THETA_COMPACT || THETA_SIMULATION_LEDGER
            if(!log_balance_valid || balance!=previous_balance) {
                cached_log_balance=log(fmax(balance,1e-9)/(double)initial);
                previous_balance=balance;
                log_balance_valid=true;
            }
            double x=(double)(t+1+THETA_BAR_OFFSET-first), y=cached_log_balance;
#else
            double x=(double)(t+1+THETA_BAR_OFFSET-first), y=log(fmax(balance,1e-9)/(double)initial);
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
#if THETA_CONTINUATION
    if(defer_last) {
        SimulationContinuation* saved=(SimulationContinuation*)(continuation_output+
            (long long)candidate*THETA_CONTINUATION_BYTES);
        saved->cross=cross;saved->isolated_total=isolated_total;saved->margin=margin;
        saved->allocatable=allocatable;saved->allocated_total=allocated_total;
        saved->allocation_pending=allocation_pending;
        saved->trades=trades;saved->volume=volume;saved->liqs=liqs;
        saved->sy=sy;saved->sxy=sxy;saved->syy=syy;saved->mdd=mdd;saved->peak=peak;saved->first=first;
#if FIXED_SYMBOLS == 1 || THETA_COMPACT || THETA_SIMULATION_LEDGER
        saved->previous_balance=previous_balance;saved->cached_log_balance=cached_log_balance;
        saved->log_balance_valid=log_balance_valid;
#endif
        for(int j=0;j<symbols*8;j++) saved->positions[j]=pos[j];
        for(int j=0;j<symbols*state_size;j++) saved->states[j]=st[j];
        for(int s=0;s<symbols;s++) {
#if WRITE_EVENTS
            saved->tracker_side[s]=tracker_side[s];saved->tracker_index[s]=tracker_index[s];
#endif
#if STRATEGY_ORDERS
            saved->pending[s]=pending[s];
#endif
        }
#if WRITE_EVENTS
        for(int j=0;j<symbols*3;j++) saved->tracker_values[j]=tracker_values[j];
#endif
#if FIXED_SYMBOLS == 1
        saved->previous_stop_entry=previous_stop_entry;saved->cached_stop_im=cached_stop_im;
#if !THETA_SAME_STOPS
        saved->cached_stop_cl=cached_stop_cl;
#endif
        saved->previous_stop_side=previous_stop_side;saved->stop_prices_valid=stop_prices_valid;
#endif
    }
#endif
    double n=first<0?0:(double)(bars+THETA_BAR_OFFSET-first), growth=0,intercept=0,volatility=0;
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
