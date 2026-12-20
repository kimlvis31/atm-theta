"""Scaled native-half arithmetic for module-owned Research indicator sources.

FP32 transport/state retains its exponent range. Each finite arithmetic step
normalizes by an exact power of two, executes half arithmetic, then restores
that scale. This is not IEEE-half storage and is not a final-output conversion.
"""


def half_source():
    pieces = [r'''
__device__ __forceinline__ float ah_native_round(float value) {
    float result;
    asm volatile("{ .reg .b16 h; cvt.rn.f16.f32 h,%1; cvt.f32.f16 %0,h; }"
                 : "=f"(result) : "f"(value));
    return result;
}
''']
    for name in ('add','sub','mul'):
        pieces.append(r'''
__device__ __forceinline__ float ah_native_NAME(float a,float b) {
    float result;
    asm volatile("{ .reg .b16 x,y,z; cvt.rn.f16.f32 x,%1; cvt.rn.f16.f32 y,%2; "
                 "NAME.rn.f16 z,x,y; cvt.f32.f16 %0,z; }"
                 : "=f"(result) : "f"(a),"f"(b));
    return result;
}
'''.replace('NAME',name))
    for name,operator in (('lt','<'),('le','<='),('gt','>'),('ge','>='),('eq','=='),('ne','!=')):
        pieces.append(r'''
__device__ __forceinline__ bool ah_native_NAME(float a,float b) {
    unsigned int result;
    asm volatile("{ .reg .b16 x,y; .reg .pred p; cvt.rn.f16.f32 x,%1; cvt.rn.f16.f32 y,%2; "
                 "setp.NAME.f16 p,x,y; selp.u32 %0,1,0,p; }"
                 : "=r"(result) : "f"(a),"f"(b));
    return result!=0;
}
'''.replace('NAME',name))
    pieces.append(r'''
__device__ __forceinline__ int ah_exponent(float value) {
    unsigned int magnitude=__float_as_uint(value)&0x7fffffffU;
    unsigned int exponent=magnitude>>23;
    if(exponent) return exponent==255 ? 0 : (int)exponent-126;
    return magnitude ? -117-__clz(magnitude) : 0;
}
__device__ __forceinline__ float ah_scale(float value,int shift) {
    unsigned int bits=__float_as_uint(value),exponent=(bits>>23)&255U;
    int selected=(int)exponent+shift;
    if(exponent>0 && exponent<255 && selected>0 && selected<255)
        return __uint_as_float((bits&0x807fffffU)|((unsigned int)selected<<23));
    // Preserve IEEE subnormal rounding, overflow and signed zero exactly.
    return ldexpf(value,shift);
}
__device__ __forceinline__ bool ah_direct(float value) {
    unsigned int magnitude=__float_as_uint(value)&0x7fffffffU;
    return magnitude==0 || (magnitude>=0x38800000U && magnitude<=0x477fe000U);
}
__device__ __forceinline__ float ah_round(float value) {
    if(!isfinite(value)) return value;
    if(ah_direct(value)) return ah_native_round(value);
    int exponent=ah_exponent(value);
    return ah_scale(ah_native_round(ah_scale(value,-exponent)),exponent);
}
__device__ __forceinline__ float ah_add(float a,float b) {
    if(!isfinite(a)||!isfinite(b)) return a+b;
    if(ah_direct(a)&&ah_direct(b)) {
        float result=ah_native_add(a,b);
        if(ah_direct(result)) return result;
    }
    int exponent=ah_exponent(fmaxf(fabsf(a),fabsf(b)));
    return ah_scale(ah_native_add(ah_scale(a,-exponent),ah_scale(b,-exponent)),exponent);
}
__device__ __forceinline__ float ah_sub(float a,float b) {
    if(!isfinite(a)||!isfinite(b)) return a-b;
    if(ah_direct(a)&&ah_direct(b)) {
        float result=ah_native_sub(a,b);
        if(ah_direct(result)) return result;
    }
    int exponent=ah_exponent(fmaxf(fabsf(a),fabsf(b)));
    return ah_scale(ah_native_sub(ah_scale(a,-exponent),ah_scale(b,-exponent)),exponent);
}
__device__ __forceinline__ float ah_mul(float a,float b) {
    if(!isfinite(a)||!isfinite(b)) return a*b;
    if(ah_direct(a)&&ah_direct(b)) {
        float result=ah_native_mul(a,b);
        if(ah_direct(result)&&(result!=0||a==0||b==0)) return result;
    }
    int ea=ah_exponent(a),eb=ah_exponent(b);
    return ah_scale(ah_native_mul(ah_scale(a,-ea),ah_scale(b,-eb)),ea+eb);
}
// PTX has no scalar f16 divide/sqrt/transcendental instructions. These use
// half-valued operands and a rounded half result around the FP32 primitive.
__device__ __forceinline__ float ah_div(float a,float b) {
    if(!isfinite(a)||!isfinite(b)||b==0) return a/b;
    if(ah_direct(a)&&ah_direct(b)) {
        float result=ah_native_round(ah_native_round(a)/ah_native_round(b));
        if(ah_direct(result)&&(result!=0||a==0)) return result;
    }
    int ea=ah_exponent(a),eb=ah_exponent(b);
    float qa=ah_native_round(ah_scale(a,-ea)),qb=ah_native_round(ah_scale(b,-eb));
    return ah_scale(ah_native_round(qa/qb),ea-eb);
}
__device__ __forceinline__ float ah_sqrt(float value) {
    if(!isfinite(value)||value<0) return sqrtf(value);
    if(ah_direct(value)) return ah_native_round(sqrtf(ah_native_round(value)));
    int exponent=ah_exponent(value);
    float mantissa=ah_scale(value,-exponent);
    if(exponent%2!=0){mantissa*=2;exponent-=1;}
    return ah_scale(ah_native_round(sqrtf(ah_native_round(mantissa))),exponent/2);
}
__device__ __forceinline__ float ah_abs(float value) {return ah_round(fabsf(value));}
__device__ __forceinline__ float ah_exp(float value) {return ah_round(expf(ah_round(value)));}
__device__ __forceinline__ float ah_log(float value) {return ah_round(logf(ah_round(value)));}
__device__ __forceinline__ float ah_tanh(float value) {return ah_round(tanhf(ah_round(value)));}
__device__ __forceinline__ float ah_pow(float a,float b) {
    return b==2 ? ah_mul(a,a) : ah_round(powf(ah_round(a),ah_round(b)));
}
''')
    for name,operator in (('lt','<'),('le','<='),('gt','>'),('ge','>='),('eq','=='),('ne','!=')):
        pieces.append('''
__device__ __forceinline__ bool ah_NAME(float a,float b) {
    if(!isfinite(a)||!isfinite(b)) return a OP b;
    if(ah_direct(a)&&ah_direct(b)) return ah_native_NAME(a,b);
    int exponent=ah_exponent(fmaxf(fabsf(a),fabsf(b)));
    return ah_native_NAME(ah_scale(a,-exponent),ah_scale(b,-exponent));
}
'''.replace('NAME',name).replace('OP',operator))
    pieces.append(r'''
__device__ __forceinline__ float ah_min(float a,float b) {
    if(isnan(a)) return ah_round(b);
    if(isnan(b)) return ah_round(a);
    return ah_round(ah_le(a,b)?a:b);
}
__device__ __forceinline__ float ah_max(float a,float b) {
    if(isnan(a)) return ah_round(b);
    if(isnan(b)) return ah_round(a);
    return ah_round(ah_ge(a,b)?a:b);
}
''')
    return ''.join(pieces)


def apply_fp16_source(source,analysis,*,kind='scalar'):
    if kind not in ('scalar','continuation','parallel','preview'):
        raise ValueError('Unknown FP16 indicator source kind: '+str(kind))
    if analysis in ('IVP','NNA'):
        return source
    from .plugins import get_plugin
    hook = getattr(get_plugin(analysis),'FP16_SOURCE',None)
    if not callable(hook):
        raise NotImplementedError('Indicator has no explicit FP16 arithmetic source: '+str(analysis))
    selected = hook(source,kind=kind)
    if not isinstance(selected,str) or selected==source:
        raise ValueError('FP16 indicator hook must supply its arithmetic source: '+str(analysis))
    return half_source()+selected


def validate_fp16_result(values,analysis):
    import torch
    if bool(torch.isinf(values).any()):
        raise OverflowError('Scaled FP16 '+str(analysis)+' result exceeds its protected FP32 carrier range')
