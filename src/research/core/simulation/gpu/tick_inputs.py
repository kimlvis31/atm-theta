"""Original price transport and integer tick arithmetic for direction indicators."""
import torch

TICK_CODES = frozenset(('MFI', 'DMIxADX', 'STS'))


def tick_tables(code, tables, digits, packed, original=None):
    if code not in TICK_CODES:
        return tables
    raw = tables['kline'] if original is None else original
    # Direct callers may already have rounded their supplied FP32 prices. Keep
    # that API valid; production transports supply the original FP64 carrier.
    raw = raw.to(dtype=torch.float64)
    # Bound every signed integer intermediate: H+L+C, EMA seed and recurrence.
    factor = max(3, int(max(packed[:2])) + 1) if code == 'STS' else 3
    scaled = raw[:, 3:6] * (10 ** digits)
    limit = (2 ** 63 - 1) // factor
    # Strict floating comparison also keeps the rounded boundary within int64.
    if bool((torch.isinf(scaled) | (torch.abs(scaled) >= limit)).any()):
        raise ValueError(code + ' prices exceed the signed int64 tick arithmetic range')
    return dict(tables, kline=raw.contiguous())


def indicator_header(code):
    from .analysis import _HEADER
    return ('#define KREAL double\n' + _HEADER + _TICKS) if code in TICK_CODES else _HEADER


_TICKS = r'''
__device__ double tick_scale(int digits) {
    double scale=1;
    for(int j=0;j<digits;++j) scale*=10;
    return scale;
}
__device__ long long price_tick(const KREAL *data,int stride,int i,int column,double scale) {
    return __double2ll_rn((double)data[i*stride+column]*scale);
}
__device__ real money_flow_ticks(const KREAL *data,int stride,int i,int samples,int digits,int offset=0) {
    if(i+offset<samples) return NA;
    real plus=0,minus=0;
    int valid=0;
    double scale=tick_scale(digits);
    for(int t=i-samples+1;t<=i;++t) {
        real tp=typical_price(data,stride,t),before=typical_price(data,stride,t-1);
        real flow=tp*(real)data[t*stride+7];
        if(!isnan(tp)&&!isnan(before)&&!isnan(flow)) {
            long long current=price_tick(data,stride,t,3,scale)+price_tick(data,stride,t,4,scale)+price_tick(data,stride,t,5,scale);
            long long previous=price_tick(data,stride,t-1,3,scale)+price_tick(data,stride,t-1,4,scale)+price_tick(data,stride,t-1,5,scale);
            if(current<previous) minus+=flow; else if(current>previous) plus+=flow;
            ++valid;
        }
    }
    real value=valid==0 ? (real)0.5 : (minus==0 ? (real)1 : (real)1-(real)1/((real)1+plus/minus));
    return (real)0.5+(value-(real)0.5)*((real)valid/samples);
}
__device__ long long tick_abs(long long value) {return value<0 ? -value : value;}
__device__ void directional_ticks(const KREAL *data,int stride,int i,real *plus,real *minus,real *range,int digits) {
    *plus=NA;*minus=NA;*range=NA;
    if(i==0) return;
    double hp=data[(i-1)*stride+3],lp=data[(i-1)*stride+4],cp=data[(i-1)*stride+5];
    double high=data[i*stride+3],low=data[i*stride+4];
    if(isnan(hp)||isnan(lp)||isnan(cp)||isnan(high)||isnan(low)) return;
    double scale=tick_scale(digits);
    long long h=price_tick(data,stride,i,3,scale),l=price_tick(data,stride,i,4,scale);
    long long ph=price_tick(data,stride,i-1,3,scale),pl=price_tick(data,stride,i-1,4,scale),pc=price_tick(data,stride,i-1,5,scale);
    long long up=h-ph,down=pl-l;
    *plus=(real)((double)(down<up&&up>0 ? up : 0)/scale);
    *minus=(real)((double)(up<down&&down>0 ? down : 0)/scale);
    long long range1=h-l,range2=tick_abs(h-pc),range3=tick_abs(l-pc);
    long long tr=range1>range2 ? range1 : range2;tr=tr>range3 ? tr : range3;
    *range=(real)((double)tr/scale);
}
__device__ long long tick_divide_even(long long value,long long divisor) {
    long long quotient=value/divisor,remainder=value%divisor;
    long long distance=tick_abs(remainder)*2;
    if(distance>divisor || (distance==divisor && quotient%2!=0)) quotient+=value<0 ? -1 : 1;
    return quotient;
}
__device__ long long close_ema_ticks(const KREAL *data,int stride,int i,int samples,int digits,long long previous,bool *ready,int offset=0) {
    double scale=tick_scale(digits);
    if(!*ready) {
        if(i+offset<samples-1) return previous;
        long long sum=0;
        for(int j=0;j<samples;++j) {
            if(isnan(data[(i-j)*stride+5])) return previous;
            sum+=price_tick(data,stride,i-j,5,scale);
        }
        *ready=true;
        return tick_divide_even(sum,samples);
    }
    if(isnan(data[i*stride+5])) return previous;
    long long price=price_tick(data,stride,i,5,scale);
    return tick_divide_even(2*price+(samples-1)*previous,samples+1);
}
'''
