// One candidate per thread. Market history is shared; state is O(C*S).
__device__ real rnd(real x, real scale) {
    real product=x*scale,rounded=nearbyint(product);
#if !ATM_FP64
    // Beyond float's integer precision, a decimal quantum is smaller than
    // the spacing between representable inputs. True decimal rounding maps
    // back to x; multiplying/dividing again can instead introduce a full ULP.
    if(fabs(product)>=(real)16777216) return x;
#endif
#if ATM_FP64
    // Python rounds the original binary value to decimal digits. Multiplying
    // by 10**digits can hide a nonzero residual at an apparent half-way tie.
    real lower=floor(product);
    if(product-lower==(real)0.5) {
        real residual=fma(x,scale,-product);
        if(residual>0) rounded=lower+1;
        else if(residual<0) rounded=lower;
    }
#endif
    return rounded/scale;
}
__device__ real lot(real x, real scale) { return floor(fmax((real)0,x)*scale)/scale; }
__device__ int side(real q) { return (q>0)-(q<0); }
__device__ real wallet(real cross, real* pos, int symbols) {
    for(int s=0;s<symbols;s++) cross += pos[s*8+2];
    return cross;
}
__device__ void allocations(real cross, real* pos, const real* cfg, int symbols) {
    real total=wallet(cross,pos,symbols), allocated=0, ratio=0;
    for(int s=0;s<symbols;s++) {
        real* p=pos+s*8; const real* c=cfg+s*14;
        if(p[0]==0) p[3]=0;
        allocated+=p[3];
        ratio+=c[2];
    }
    real limit=fmax((real)0,total*(real)0.95*ratio);
    if(allocated>limit) for(int s=0;s<symbols;s++)
        pos[s*8+3]=rnd(pos[s*8+3]*limit/allocated,cfg[s*14+6]);
}
__device__ real allocate(real cross,real* pos,const real* cfg,int symbols,int s) {
    real* p=pos+s*8; const real* c=cfg+s*14;
    if(p[3]>0) return p[3];
    real total=fmax((real)0,wallet(cross,pos,symbols)*(real)0.95), used=0, ratio=0;
    for(int j=0;j<symbols;j++) {used+=pos[j*8+3];ratio+=cfg[j*14+2];}
    return rnd(fmax((real)0,fmin(fmin(total*ratio-used,total*c[2]),c[3])),c[6]);
}
__device__ real liquidation(real cross,const real* p,const real* c,const real* tiers,
                            int nt,real cp,real* mm) {
    if(p[0]==0) { *mm=0; return -1; }
    real n=fabs(p[0])*cp, rate=tiers[(nt-1)*4+2], amount=tiers[(nt-1)*4+3];
    for(int k=0;k<nt;k++) if(tiers[k*4]<=n && n<tiers[k*4+1]) {
        rate=tiers[k*4+2]; amount=tiers[k*4+3]; break;
    }
    *mm=rnd(n*rate-amount,c[6]);
    real wb=c[1]!=0?p[2]:cross;
    real price=(wb-*mm+fabs(p[0])*(cp*rate-p[1]*side(p[0])))/(fabs(p[0])*(rate-side(p[0])));
    return price>0 ? rnd(price,c[4]) : (real)-1;
}
__device__ void trade(real* cross,real* p,const real* c,real quantity,int direction,
                      real price,bool limit,double* volume,double* trades) {
    if(quantity<=0) return;
    real old=p[0], next=rnd(old+quantity*direction,c[5]);
    real delta=fabs(next)-fabs(old), profit=0;
    if(delta>0) p[1]=rnd((fabs(old)*p[1]+delta*price)/fabs(next),c[4]);
    else profit=rnd(quantity*(price-p[1])*side(old),c[6]);
    real fee=rnd(quantity*price*(limit?c[8]:c[7]),c[6]);
    *cross=rnd(*cross+profit-fee,c[6]);
    if(c[1]!=0) {
        real transfer=delta>0 ? rnd(quantity*price*((real)1/c[0]+(real)0.0015),c[6]) :
                      (next==0 ? -p[2] : -rnd(quantity*p[1]/c[0],c[6]));
        p[2]=rnd(p[2]+transfer,c[6]); *cross=rnd(*cross-transfer,c[6]);
    }
    p[0]=next; if(next==0) p[1]=0;
    *volume+=(double)quantity; *trades+=1;
}
extern "C" __global__ void simulate_candidates(
    const real* prices,const real* analysis,const real* params,const real* cfg,const real* tiers,
    real* positions,real* states,double* results,int count,int symbols_arg,int bars,int features,
    int parameters,int parameter_symbols,int state_size_arg,int nt_arg,real initial) {
    const int symbols=FIXED_SYMBOLS,state_size=FIXED_STATE_SIZE,nt=FIXED_TIERS;
    int candidate=blockIdx.x*blockDim.x+threadIdx.x;
    if(candidate>=count) return;
#if FIXED_SYMBOLS == 1
    real local_pos[8]={0},local_state[FIXED_STATE_SIZE]={0};
    real* pos=local_pos;real* st=local_state;
#else
    real* pos=positions+(long long)candidate*symbols*8;
    real* st=states+(long long)candidate*symbols*state_size;
#endif
    real cross=initial, margin=initial;
    double trades=0,volume=0,liqs=0,sy=0,sxy=0,syy=0,peak=(double)initial,mdd=0;
#if !ATM_FP64 && FIXED_SYMBOLS == 1
    double previous_balance=0,cached_log_balance=0;
    bool log_balance_valid=false;
#endif
    int first=-1;
    for(int t=0;t<bars;t++) {
        // Decisions use only the current closed bar, then execute on t+1.
        for(int s=0;s<symbols;s++) {
            real* p=pos+s*8;
            const real* parameter=params+((long long)candidate*parameter_symbols+
                                          (parameter_symbols==1?0:s))*parameters;
#if STRATEGY_INTENT
            const real* c=cfg+s*14;
            real current=prices[((long long)s*bars+t)*4+3];
            real available=c[1]!=0?cross:cross-fabs(p[0])*current/c[0]+p[0]*(current-p[1]);
            const AccountSnapshot account={p[0],p[1],p[2],p[3],cross,wallet(cross,pos,symbols),available,current,c[0],p[4]};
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
#if FIXED_SYMBOLS > 1
        // CPU __updateAccount(ts) refreshes every symbol's currentPrice after
        // each fill, including symbols whose queued handlers run later.
        bool account_updated=false;
#endif
        if(t<bars-1) for(int s=0;s<symbols;s++) {
            real* p=pos+s*8; const real* c=cfg+s*14;
            const real* bar=prices+((long long)s*bars+t+1)*4;
            real cp=prices[((long long)s*bars+t)*4+3], current=cp;
#if FIXED_SYMBOLS > 1
            // Queued order prices keep their decision-bar reference (cp).
            // Quantity sizing/liquidation use the globally refreshed mark.
            if(account_updated) current=bar[3];
#endif
            int oldside=side(p[0]); real oldentry=p[1];
            bool has=p[0]!=0;
            real stop_im=rnd(oldentry*((real)1-oldside*c[11]),c[4]);
            real stop_cl=rnd(oldentry*((real)1-oldside*c[12]),c[4]);
            real worst=oldside>0?bar[2]:bar[1];
            bool immed=has && c[11]>=0 && oldside*worst<=oldside*stop_im;
            bool close=has && c[12]>=0 && oldside*bar[3]<=oldside*stop_cl;
            bool fsl=immed||close; real fslprice=immed?stop_im:bar[3];
            if(c[13]==0 && p[5]==0 && p[4]!=p[6]) p[4]=0;
            p[5]=0;
#if !ATM_FP64 && FIXED_SYMBOLS == 1
            // A flat position cannot have FSL/liquidation. Once stop tracking
            // is updated, these signals cannot create an order in any phase.
            if(p[0]==0) {
#if STRATEGY_INTENT
                const real* request=st+s*state_size+state_size-3;
                if(request[0]==0 || request[0]==2) continue;
#else
                if(p[7]==0 || p[6]==0 || p[4]!=0) continue;
#endif
            }
#endif
#if !ATM_FP64
            // A failed/no-op handler leaves the same liquidation calculation
            // valid for the remaining handlers. A fill dirties the snapshot.
            real cached_mm=0,cached_lp=-1;bool liquidation_dirty=true;
#endif
            // CPU handler queue: CLEAR/EXIT -> ENTRY -> FSL. A resting TEF
            // limit blocks subsequent handlers until this bar is discarded.
#if !ATM_FP64
#pragma unroll
#endif
            for(int phase=0;phase<4;phase++) {
                int qside=side(p[0]); real quantity=0,price=cp; bool limit=false;
#if ATM_FP64
                real allocated=allocate(cross,pos,cfg,symbols,s);
                real committed=fabs(p[0])*p[1]/c[0];
#else
                real allocated=0,committed=0;
                if((phase==0 && p[0]!=0) || phase==1 || (STRATEGY_INTENT && phase==0)) {
                    allocated=allocate(cross,pos,cfg,symbols,s);
                    committed=fabs(p[0])*p[1]/c[0];
                }
#endif
#if STRATEGY_INTENT
                real* request=st+s*state_size+state_size-3;
                bool entering=request[0]==1;
                if(phase==0) {
                    limit=request[1]==1;price=limit?rnd(request[2],c[4]):cp;
                    if(entering && p[4]==0 && (p[6]==1||p[6]==-1) && (p[0]==0||qside==p[6]) && price>0) {
                        real available=c[1]!=0?cross:cross-fabs(p[0])*current/c[0]+p[0]*(current-p[1]);
                        real remaining=fmax((real)0,fmin(allocated-committed,available));
                        quantity=lot(fmin(fmax((real)0,p[7]),remaining*c[0]/fmax(current,price)),c[5]);
                    } else if(request[0]==2) quantity=fabs(p[0]);
                } else if(phase==2 && fsl && qside==oldside) {
                    quantity=fabs(p[0]);price=fslprice;
                }
                int direction=phase==0&&entering?(int)p[6]:-qside;
#else
                if(phase==0 && p[0]!=0) {
                    bool clear=qside!=p[6];
                    quantity=clear||p[7]==0 ? fabs(p[0]) :
                             lot(fmax((real)0,committed-allocated*fabs(p[7]))/p[1]*c[0],c[5]);
                    limit=c[9]==1 || (c[9]==2 && !clear);
                    price=limit?rnd(cp*((real)1+qside*c[10]),c[4]):cp;
                } else if(phase==1 && p[4]==0 && p[6]!=0 && (p[0]==0 || qside==p[6])) {
                    real available=cross;
                    if(c[1]==0) available=cross-fabs(p[0])*current/c[0]+p[0]*(current-p[1]);
                    real amount=fmin(allocated*fabs(p[7])-committed,available);
                    quantity=lot(fmax((real)0,amount)/current*c[0],c[5]);
                    limit=c[9]!=0;
                    price=limit?rnd(cp*((real)1-p[6]*c[10]),c[4]):cp;
                } else if(phase==2 && fsl && qside==oldside) {
                    quantity=fabs(p[0]); price=fslprice;
                }
                int direction=phase==1?(int)p[6]:-qside;
#endif
                bool fill=quantity>0 && (!limit || (direction>0?bar[2]<price:price<bar[1]));
                // CPU dispatch skips no-op handlers before comparing the next
                // actual order against liquidation. Phase 3 checks liquidation
                // when the queue has no executable requests left.
                if(quantity<=0 && phase<3) continue;
#if ATM_FP64
                real mm=0,lp=liquidation(cross,p,c,tiers+s*nt*4,nt,current,&mm);
#else
                if(liquidation_dirty) {
                    cached_lp=liquidation(cross,p,c,tiers+s*nt*4,nt,current,&cached_mm);
                    liquidation_dirty=false;
                }
                real mm=cached_mm,lp=cached_lp;
#endif
                bool liq=p[0]!=0 && lp>0 && (qside>0?bar[2]<=lp:lp<=bar[1]);
                real distance=fill?(phase==2&&immed?fmax((real)0,direction>0?bar[0]-price:price-bar[0]):
                                  (limit?fmax((real)0,direction>0?bar[0]-price:price-bar[0]):(real)0)):(real)1e30;
                real ldistance=qside>0?bar[0]-lp:lp-bar[0];
                if(liq && (!fill || ldistance<=distance)) {
                    real q=fabs(p[0]);
                    real profit=rnd(q*(lp-p[1])*qside-mm,c[6]);
                    real fee=rnd(q*lp*c[7],c[6]);
                    if(c[1]!=0) cross=rnd(cross+fmax(p[2]+profit-fee,(real)0),c[6]);
                    else cross=rnd(fmax(cross+profit-fee,(real)0),c[6]);
                    p[0]=0;p[1]=0;p[2]=0;p[4]=0;p[5]=0;
                    volume+=(double)q;trades+=1;liqs+=1;
                    if(first<0) first=t+1;
                    allocations(cross,pos,cfg,symbols);
#if FIXED_SYMBOLS > 1
                    account_updated=true;
#endif
                    break;
                }
                if(quantity<=0) continue;
                if(!fill) break;
#if STRATEGY_INTENT
                if(phase==0 && entering && p[3]==0) p[3]=allocated;
#else
                if(phase==1 && p[3]==0) p[3]=allocated;
#endif
                trade(&cross,p,c,quantity,direction,price,limit,&volume,&trades);
                if(first<0) first=t+1;
                if(phase==2 && c[13]==0) {p[4]=oldside;p[5]=1;}
                current=bar[3];
#if FIXED_SYMBOLS > 1
                account_updated=true;
#endif
                allocations(cross,pos,cfg,symbols);
#if !ATM_FP64
                liquidation_dirty=true;
#endif
            }
        }
        real wb=wallet(cross,pos,symbols); margin=wb;
        for(int s=0;s<symbols;s++) {
            real last=prices[((long long)s*bars+(t<bars-1?t+1:t))*4+3];
            margin+=pos[s*8]*(last-pos[s*8+1]);
        }
        double balance=(double)wb;
        peak=fmax(peak,balance);mdd=fmax(mdd,(peak-balance)/peak);
        // t=0 execution is bar 1. Last decision has no execution or duplicate
        // sample; regression includes the first trade's bar through final bar.
        if(first>=0 && t<bars-1) {
#if !ATM_FP64 && FIXED_SYMBOLS == 1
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
    double n=first<0?0:(double)(bars-first), growth=0,intercept=0,volatility=0;
    if(n>1) {
        double sx=n*(n-1)*0.5;
        growth=(n*sxy-sx*sy)/(n*n*(n-1)*(n+1)/12);
        intercept=sy/n-growth*sx/n;
        volatility=sqrt(fmax(0.0,syy/n-(sy/n)*(sy/n)-growth*growth*(n-1)*(n+1)/12));
    }
    double* out=results+(long long)candidate*10;
    out[0]=(double)wallet(cross,pos,symbols);out[1]=(double)margin;
    out[2]=trades;out[3]=volume;out[4]=first;
    out[5]=intercept;out[6]=growth;out[7]=volatility;out[8]=mdd;out[9]=liqs;
#if FIXED_SYMBOLS == 1
    for(int j=0;j<8;j++) positions[(long long)candidate*8+j]=pos[j];
#endif
}
