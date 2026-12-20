// Only persistent-order strategies instantiate this state and arithmetic.
#if STRATEGY_ORDERS || THETA_PARTIAL_LIMIT
// Decimal operands are kept as reduced fractions until final lot truncation.
// This avoids introducing binary division residuals at exact decimal lot edges.
struct OrderDecimal {double n,d;};
__device__ bool order_valid(OrderDecimal a) {return isfinite(a.n)&&isfinite(a.d)&&a.d>0;}
__device__ OrderDecimal order_checked(double n,double d) {
    return isfinite(n)&&isfinite(d)&&d>0?OrderDecimal{n,d}:OrderDecimal{0,0};
}
__device__ double order_gcd(double a,double b) {
    if(!isfinite(a)||!isfinite(b)) return 1;
    a=fabs(a);b=fabs(b);
    for(int iteration=0;b!=0&&iteration<128;iteration++) {
        double r=fmod(a,b);
        if(!isfinite(r)) return 1;
        a=b;b=r;
    }
    // Returning one simply forgoes reduction; it never changes the fraction.
    return b!=0||a==0?1:a;
}
__device__ OrderDecimal order_decimal(real value) {
    if(!isfinite(value)) return {0,0};
    double scale=1,x=(double)value;
    for(int digits=0;digits<=17;digits++) {
        double coefficient=nearbyint(x*scale);
        if(fabs(coefficient)<=9007199254740991.0&&(real)(coefficient/scale)==value) {
            double g=order_gcd(coefficient,scale);
            return {coefficient/g,scale/g};
        }
        scale*=10;
    }
    // Values not having a short fixed-point representation retain their value.
    return {x,1};
}
__device__ OrderDecimal order_mul(OrderDecimal a,OrderDecimal b) {
    if(!order_valid(a)||!order_valid(b)) return {0,0};
    double left=order_gcd(a.n,b.d),right=order_gcd(b.n,a.d);
    return order_checked((a.n/left)*(b.n/right),(a.d/right)*(b.d/left));
}
__device__ OrderDecimal order_div(OrderDecimal a,OrderDecimal b) {
    if(!order_valid(b)||b.n<=0) return {0,0};
    return order_mul(a,{b.d,b.n});
}
__device__ OrderDecimal order_sub(OrderDecimal a,OrderDecimal b) {
    if(!order_valid(a)||!order_valid(b)) return {0,0};
    double g=order_gcd(a.d,b.d);
    return order_checked(a.n*(b.d/g)-b.n*(a.d/g),a.d*(b.d/g));
}
__device__ OrderDecimal order_positive(OrderDecimal a) {return !order_valid(a)?OrderDecimal{0,0}:(a.n>0?a:OrderDecimal{0,1});}
__device__ OrderDecimal order_min(OrderDecimal a,OrderDecimal b) {
    if(!order_valid(a)||!order_valid(b)) return {0,0};
    double left=a.n*b.d,right=b.n*a.d;
    if(!isfinite(left)||!isfinite(right)) return {0,0};
    return left<=right?a:b;
}
__device__ real order_lot(OrderDecimal quantity,real scale) {
    if(!order_valid(quantity)||quantity.n<=0||!isfinite(scale)||scale<=0) return 0;
    double scaled=quantity.n*(double)scale;
    if(!isfinite(scaled)) return 0;
    double residual=fma(quantity.n,(double)scale,-scaled);
    double integer=floor(scaled/quantity.d);
    if(!isfinite(integer)||integer>9007199254740991.0) return 0;
    if(fma(integer,quantity.d,-scaled)-residual>0) integer-=1;
    else if(fma(integer+1,quantity.d,-scaled)-residual<=0) integer+=1;
    double result=integer/(double)scale;
    return isfinite((real)result)?(real)result:(real)0;
}
#if THETA_PARTIAL_LIMIT
// Input volumes remain FP64 even when account arithmetic uses FP32. Find a
// decimal representation that round-trips before subtracting the taker side.
__device__ OrderDecimal liquidity_decimal(double value) {
    double scale=1;
    for(int digits=0;digits<=17;digits++) {
        double coefficient=nearbyint(value*scale);
        if(fabs(coefficient)<=9007199254740991.0&&coefficient/scale==value) {
            double g=order_gcd(coefficient,scale);
            return {coefficient/g,scale/g};
        }
        scale*=10;
    }
    return {value,1};
}
__device__ double liquidity_units(double total,double taker,bool buy,real scale) {
    OrderDecimal quantity=buy?order_sub(liquidity_decimal(total),liquidity_decimal(taker)):liquidity_decimal(taker);
    return nearbyint((double)order_lot(quantity,scale)*(double)scale);
}
#endif
__device__ real explicit_order_quantity(const OrderIntent* h,const real* p,const real* c,
    real allocated,real available,real current,real execution_price) {
    real value=h->quantity;
    if(!isfinite(value)||value<0||!isfinite(current)||current<=0) return 0;
    OrderDecimal v=order_decimal(value),q=order_decimal(fabs(p[0]));
#if THETA_SIMULATION_LEDGER
    // Construct only pure decimal operands used by this handler. All fraction
    // operations below retain their original order and binary arithmetic.
    bool needs_committed=h->action==1||h->size_type==3;
    OrderDecimal lev=needs_committed||h->size_type==1?order_decimal(THETA_CONFIG(c,0)):OrderDecimal{0,1};
    OrderDecimal cp=h->size_type==1||(h->size_type==3&&h->action==1)?order_decimal(current):OrderDecimal{0,1};
    OrderDecimal allocation=needs_committed?order_decimal(allocated):OrderDecimal{0,1};
    OrderDecimal funds=h->action==1?order_decimal(available):OrderDecimal{0,1};
    OrderDecimal entry=needs_committed?order_decimal(p[1]):OrderDecimal{0,1},quantity={0,1};
    OrderDecimal committed=p[0]==0||!needs_committed?OrderDecimal{0,1}:order_div(order_mul(q,entry),lev);
#else
    OrderDecimal lev=order_decimal(THETA_CONFIG(c,0)),cp=order_decimal(current);
    OrderDecimal allocation=order_decimal(allocated),funds=order_decimal(available);
    OrderDecimal entry=order_decimal(p[1]),quantity={0,1};
    OrderDecimal committed=p[0]==0?OrderDecimal{0,1}:order_div(order_mul(q,entry),lev);
#endif
    if(h->size_type==0) quantity=v;
    else if(h->size_type==1) quantity=order_div(order_mul(v,lev),cp);
    else if(h->size_type==2&&h->action==3&&value<=1) quantity=order_mul(q,v);
    else if(h->size_type==3&&value<=1) {
        OrderDecimal difference=order_sub(order_mul(allocation,v),committed);
        if(h->action==1) quantity=order_div(order_mul(order_positive(difference),lev),cp);
        else if(h->action==3) {
            if(value==0) quantity=q;
            else if(p[1]>0) {
                difference.n=-difference.n;
                quantity=order_div(order_mul(order_positive(difference),lev),entry);
            }
        }
    } else return 0;
    if(h->action==1) {
        if(h->reduce_only) return 0;
        OrderDecimal remaining=order_positive(order_min(order_sub(allocation,committed),funds));
        OrderDecimal execution=order_decimal(fmax(current,execution_price));
        quantity=order_min(quantity,order_div(order_mul(remaining,lev),execution));
    } else if(h->action==3) quantity=order_min(quantity,q);
    else return 0;
    return order_lot(quantity,THETA_CONFIG(c,5));
}
__device__ bool prepare_order(OrderIntent* pending,const OrderIntent* handler,real* p,const real* c,
    real allocated,real available,real current,real decision_close,long long timestamp,int allowed_side) {
    if(handler->action<1||handler->action>3||handler->direction*handler->direction!=1) return false;
    if(handler->expiration!=0&&handler->expiration<=timestamp) return false;
    int qside=side(p[0]);
    if(handler->action==1) {
        if((allowed_side!=0&&handler->direction!=allowed_side)||handler->reduce_only||
           (THETA_CONFIG(c,13)==0&&p[4]!=0)|| (qside!=0&&qside!=handler->direction)) return false;
    } else if(qside==0||handler->direction!=-qside) return false;
    *pending=*handler;
    int type=handler->order_type;
#if THETA_PARTIAL_LIMIT
    if(type<0) type=(int)THETA_CONFIG(c,9);
#endif
    if(type==2) type=handler->action==2?0:1;
    pending->order_type=type;
    pending->price=type==1?(handler->price>0?rnd(handler->price,THETA_CONFIG(c,4)):
        rnd(decision_close*((real)1-handler->direction*THETA_CONFIG(c,10)),THETA_CONFIG(c,4))):decision_close;
    pending->quantity=handler->action==2?rnd(fabs(p[0]),THETA_CONFIG(c,5)):
        explicit_order_quantity(handler,p,c,allocated,available,current,pending->price);
    if(!(pending->quantity>0)||!(pending->price>0)||(type!=0&&type!=1)) {pending->action=0;return false;}
    // Legacy orders check expiry only on acceptance. Partial-fill requests keep
    // their original expiry while a remainder is outstanding.
#if !THETA_PARTIAL_LIMIT
    pending->expiration=0;
#else
    if(type!=1) pending->expiration=0;
#endif
    pending->size_type=0;
    return true;
}
#endif
