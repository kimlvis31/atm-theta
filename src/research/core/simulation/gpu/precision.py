"""Floating-point precision supported by the Research CUDA kernels."""
from dataclasses import dataclass
import warnings

DATATYPE_PRECISION = 32


def validate_precision(value):
    """Return 32 or 64; reject unimplemented lower-precision formats."""
    if isinstance(value, bool) or not isinstance(value, int) or value not in (32, 64):
        raise ValueError('DATATYPE_PRECISION must be 32 (FP32) or 64 (FP64); other formats are unsupported.')
    return value


def get_precision():
    return validate_precision(DATATYPE_PRECISION)


def effective_analysis_precision(requested):
    """All Research CUDA analysis arithmetic has a common FP32 minimum."""
    if type(requested) is not int or requested not in (16, 32, 64):
        raise ValueError('Analysis precision must be 16, 32 or 64')
    return max(32, requested)


_ALLOWED = {'optimization': (16, 32), 'simulation': (16, 32, 64)}
_DEFAULTS = {'optimization': 32, 'simulation': 64}


@dataclass(frozen=True)
class PrecisionGroups:
    engine: int
    analysis: int
    inference: int
    strategy_parameter: int
    adjustments: tuple = ()

    @property
    def engine_carrier(self):
        return self.engine

    @property
    def analysis_carrier(self):
        return 64 if self.analysis == 64 else 32

    def metadata(self):
        return dict(enginePrecision=self.engine,analysisPrecision=self.analysis,
            strategyParameterPrecision=self.strategy_parameter,inferencePrecision=self.inference,
            engineArithmetic='FP'+str(self.engine),statisticsPrecision=64,
            strategyArithmeticPrecision=self.engine,
            engineHalfOperations=[],protectedEngineFields=['time','statistics'])


def resolve_precision_groups(kind, precision=None, *, engine_precision=None, analysis_precision=None,
                             inference_precision=None, strategy_parameter_precision=None):
    """Resolve four independent selections and the FP32/FP64 shorthand."""
    from ..inference_precision import resolve_inference_precision
    legacy=resolve_precision(kind,precision)
    if legacy==16:
        raise ValueError('precision=16 is no longer supported; select enginePrecision=32 or 64 and set analysisPrecision and strategyParameterPrecision separately')
    def bits(value,allowed,label):
        if isinstance(value,str):
            token=value.strip().upper().removeprefix('FP')
            value=int(token) if token in ('8','16','32','64') else value
        if type(value) is not int or value not in allowed:
            raise ValueError(label+' must be one of '+', '.join('FP'+str(bit) for bit in allowed))
        return value
    engine=bits(legacy if engine_precision is None else engine_precision,
                (32,64) if kind=='simulation' else (32,),'enginePrecision')
    analysis=bits(legacy if analysis_precision is None else analysis_precision,(16,32,64),'analysisPrecision')
    strategy_parameter=bits(legacy if strategy_parameter_precision is None else strategy_parameter_precision,
        (16,32,64),'strategyParameterPrecision')
    inference=resolve_inference_precision(inference_precision)
    adjusted=[]
    effective_analysis=effective_analysis_precision(analysis)
    if effective_analysis != analysis:
        adjusted.append('analysisPrecision FP%d raised to FP%d to respect the common analysis minimum'%(analysis,effective_analysis))
        analysis=effective_analysis
    cap=min(engine,64 if kind=='simulation' else 32)
    if analysis>cap:
        adjusted.append('analysisPrecision FP%d lowered to FP%d to respect enginePrecision'%(analysis,cap))
        analysis=cap
    if strategy_parameter>cap:
        adjusted.append('strategyParameterPrecision FP%d lowered to FP%d to respect enginePrecision'%(strategy_parameter,cap))
        strategy_parameter=cap
    return PrecisionGroups(engine,analysis,inference,strategy_parameter,tuple(adjusted))


def announce_precision_adjustments(groups):
    for message in groups.adjustments:
        print('[Research precision] '+message,flush=True)
        warnings.warn(message,UserWarning,stacklevel=2)


def resolve_precision(kind, precision = None):
    """Resolve an application's explicit strategy precision without fallback."""
    if type(kind) is not str or kind not in _ALLOWED:
        raise ValueError('Precision kind must be optimization or simulation')
    value = _DEFAULTS[kind] if precision is None else precision
    if isinstance(value, str):
        token = value.strip().upper()
        if token.startswith('FP'):
            token = token[2:]
        if token not in ('16', '32', '64'):
            raise ValueError('Invalid precision selection: ' + str(value))
        value = int(token)
    if type(value) is not int or value not in _ALLOWED[kind]:
        choices = ', '.join('FP' + str(bits) for bits in _ALLOWED[kind])
        raise ValueError(kind + ' precision must be one of ' + choices + '; received ' + str(value))
    return value


def strategy_precision_source(bits):
    """Native FP16 conversion and arithmetic helpers with float boundary values.

    Half operations execute PTX f16 instructions with round-to-nearest-even.
    Fixed precision accounting and accumulated statistics are separate callers.
    """
    if type(bits) is not int or bits not in (16, 32, 64):
        raise ValueError('Strategy precision must be 16, 32 or 64')
    if bits in (32, 64):
        return """
__device__ __forceinline__ void theta_quantize_pair(float a,float b,float &qa,float &qb) {qa=a;qb=b;}
__device__ __forceinline__ float theta_quantize(float x) {return x;}
__device__ __forceinline__ float theta_half_add(float a,float b) {return a+b;}
__device__ __forceinline__ float theta_half_mul(float a,float b) {return a*b;}
__device__ __forceinline__ float theta_half(float x) {return x;}
__device__ __forceinline__ float theta_half_sub(float a,float b) {return a-b;}
__device__ __forceinline__ bool theta_half_ge(float a,float b) {return a>=b;}
__device__ __forceinline__ bool theta_half_gt(float a,float b) {return a>b;}
__device__ __forceinline__ bool theta_half_le(float a,float b) {return a<=b;}
__device__ __forceinline__ bool theta_half_lt(float a,float b) {return a<b;}
"""
    source = r'''
__device__ __forceinline__ float theta_quantize(float x) {
    float result;
    asm volatile("{ .reg .b16 h; cvt.rn.f16.f32 h,%1; cvt.f32.f16 %0,h; }" : "=f"(result) : "f"(x));
    return result;
}
__device__ __forceinline__ void theta_quantize_pair(float a,float b,float &qa,float &qb) {
    qa=theta_quantize(a);qb=theta_quantize(b);
}
__device__ __forceinline__ float theta_half_add(float a,float b) {
    float result;
    asm volatile("{ .reg .b16 x,y,z; cvt.rn.f16.f32 x,%1; cvt.rn.f16.f32 y,%2; "
        "add.rn.f16 z,x,y; cvt.f32.f16 %0,z; }" : "=f"(result) : "f"(a), "f"(b));
    return result;
}
__device__ __forceinline__ float theta_half_mul(float a,float b) {
    float result;
    asm volatile("{ .reg .b16 x,y,z; cvt.rn.f16.f32 x,%1; cvt.rn.f16.f32 y,%2; "
        "mul.rn.f16 z,x,y; cvt.f32.f16 %0,z; }" : "=f"(result) : "f"(a), "f"(b));
    return result;
}
'''
    source += r'''
__device__ __forceinline__ float theta_half(float x) {return theta_quantize(x);}
__device__ __forceinline__ float theta_half_sub(float a,float b) {
    float result;
    asm volatile("{ .reg .b16 x,y,z; cvt.rn.f16.f32 x,%1; cvt.rn.f16.f32 y,%2; "
        "sub.rn.f16 z,x,y; cvt.f32.f16 %0,z; }" : "=f"(result) : "f"(a), "f"(b));
    return result;
}
'''
    for operation in ('ge', 'gt', 'le', 'lt'):
        source += r'''
__device__ __forceinline__ bool theta_half_CMP(float a,float b) {
    unsigned int result;
    asm volatile("{ .reg .b16 x,y; .reg .pred p; cvt.rn.f16.f32 x,%1; cvt.rn.f16.f32 y,%2; "
        "setp.CMP.f16 p,x,y; selp.u32 %0,1,0,p; }" : "=r"(result) : "f"(a), "f"(b));
    return result != 0;
}
'''.replace('CMP', operation)
    return source



def require_precision(kind, precision = None, device = 'cuda'):
    from .capability import require_precision as require
    return require(kind, precision, device = device)


def resolve_workload(value=None, *, chunk_bars=30*1440):
    """Validate the shared GPU workload format without importing CUDA libraries."""
    if value is None:
        value = {}
    if type(value) is not dict:
        raise ValueError('gpuWorkload must be an object')
    unknown = set(value)-{'chunkBars','bufferCount','nnaBatchSize'}
    if unknown:
        raise ValueError('Unknown gpuWorkload fields: '+', '.join(sorted(unknown)))
    result = dict(chunkBars=chunk_bars, bufferCount=None, nnaBatchSize=128)
    result.update(value)
    if type(result['chunkBars']) is not int or not 2<=result['chunkBars']<=30*1440:
        raise ValueError('gpuWorkload.chunkBars must be an integer from 2 to 43200')
    if result['bufferCount'] is not None and (type(result['bufferCount']) is not int or result['bufferCount'] not in (1,2)):
        raise ValueError('gpuWorkload.bufferCount must be null, one or two')
    if type(result['nnaBatchSize']) is not int or result['nnaBatchSize']<1:
        raise ValueError('gpuWorkload.nnaBatchSize must be a positive integer')
    return result
