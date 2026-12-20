"""IEEE-half indicator arithmetic without duplicating indicator formulas.

The selected source keeps its four-byte tensor ABI. Only the FP16 builder
replaces ``real`` arithmetic with the shared IEEE-half primitives; scalar
loads/stores, integer control flow, double checkpoints and decimal formatting
keep their original representation. The primitive definitions are prepended
by analysis_fp16 after this module-owned source hook returns.
"""
import re


_WRAPPER = r'''
#define ATM_RESEARCH_NATIVE_FP16_INDICATOR 1
struct AnalysisHalf {
    float value;
    __host__ __device__ AnalysisHalf() = default;
    template<typename T> __device__ AnalysisHalf(T input):value(ah_round((float)input)) {}
    __device__ AnalysisHalf(const AnalysisHalf& input):value(ah_round(input.value)) {}
    __device__ AnalysisHalf& operator=(const AnalysisHalf& input) {value=ah_round(input.value);return *this;}
    __host__ __device__ constexpr operator float() const {return value;}
    __device__ __forceinline__ AnalysisHalf operator+() const {return *this;}
    __device__ __forceinline__ AnalysisHalf operator-() const {return AnalysisHalf(-value);}
    __device__ __forceinline__ AnalysisHalf& operator+=(AnalysisHalf other) {value=ah_add(value,other.value);return *this;}
    __device__ __forceinline__ AnalysisHalf& operator-=(AnalysisHalf other) {value=ah_sub(value,other.value);return *this;}
    __device__ __forceinline__ AnalysisHalf& operator*=(AnalysisHalf other) {value=ah_mul(value,other.value);return *this;}
    __device__ __forceinline__ AnalysisHalf& operator/=(AnalysisHalf other) {value=ah_div(value,other.value);return *this;}
    __device__ __forceinline__ AnalysisHalf& operator++() {value=ah_add(value,1.0f);return *this;}
    __device__ __forceinline__ AnalysisHalf operator++(int) {AnalysisHalf old=*this;++*this;return old;}
    __device__ __forceinline__ AnalysisHalf& operator--() {value=ah_sub(value,1.0f);return *this;}
    __device__ __forceinline__ AnalysisHalf operator--(int) {AnalysisHalf old=*this;--*this;return old;}
};
static_assert(sizeof(AnalysisHalf)==sizeof(float),"FP16 indicator tensor ABI must remain four bytes");
static_assert(alignof(AnalysisHalf)==alignof(float),"FP16 indicator alignment must remain float-compatible");
#define AH_BINARY(OP,FUNC) \
__device__ __forceinline__ AnalysisHalf operator OP(AnalysisHalf a,AnalysisHalf b) {return AnalysisHalf(FUNC(a.value,b.value));} \
template<typename T> __device__ __forceinline__ AnalysisHalf operator OP(AnalysisHalf a,T b) {return AnalysisHalf(FUNC(a.value,(float)b));} \
template<typename T> __device__ __forceinline__ AnalysisHalf operator OP(T a,AnalysisHalf b) {return AnalysisHalf(FUNC((float)a,b.value));}
AH_BINARY(+,ah_add)
AH_BINARY(-,ah_sub)
AH_BINARY(*,ah_mul)
AH_BINARY(/,ah_div)
#undef AH_BINARY
#define AH_COMPARE(OP,FUNC) \
__device__ __forceinline__ bool operator OP(AnalysisHalf a,AnalysisHalf b) {return FUNC(a.value,b.value);} \
template<typename T> __device__ __forceinline__ bool operator OP(AnalysisHalf a,T b) {return FUNC(a.value,(float)b);} \
template<typename T> __device__ __forceinline__ bool operator OP(T a,AnalysisHalf b) {return FUNC((float)a,b.value);}
AH_COMPARE(<,ah_lt)
AH_COMPARE(<=,ah_le)
AH_COMPARE(>,ah_gt)
AH_COMPARE(>=,ah_ge)
AH_COMPARE(==,ah_eq)
AH_COMPARE(!=,ah_ne)
#undef AH_COMPARE
#define AH_UNARY(NAME,FUNC) \
__device__ __forceinline__ AnalysisHalf NAME(AnalysisHalf a) {return AnalysisHalf(FUNC(a.value));}
AH_UNARY(fabs,ah_abs)
AH_UNARY(fabsf,ah_abs)
AH_UNARY(abs,ah_abs)
AH_UNARY(sqrt,ah_sqrt)
AH_UNARY(sqrtf,ah_sqrt)
AH_UNARY(exp,ah_exp)
AH_UNARY(expf,ah_exp)
AH_UNARY(log,ah_log)
AH_UNARY(logf,ah_log)
AH_UNARY(tanh,ah_tanh)
AH_UNARY(tanhf,ah_tanh)
#undef AH_UNARY
#define AH_FUNCTION(NAME,FUNC) \
__device__ __forceinline__ AnalysisHalf NAME(AnalysisHalf a,AnalysisHalf b) {return AnalysisHalf(FUNC(a.value,b.value));} \
template<typename T> __device__ __forceinline__ AnalysisHalf NAME(AnalysisHalf a,T b) {return AnalysisHalf(FUNC(a.value,(float)b));} \
template<typename T> __device__ __forceinline__ AnalysisHalf NAME(T a,AnalysisHalf b) {return AnalysisHalf(FUNC((float)a,b.value));}
AH_FUNCTION(fmin,ah_min)
AH_FUNCTION(fminf,ah_min)
AH_FUNCTION(fmax,ah_max)
AH_FUNCTION(fmaxf,ah_max)
AH_FUNCTION(min,ah_min)
AH_FUNCTION(max,ah_max)
AH_FUNCTION(pow,ah_pow)
AH_FUNCTION(powf,ah_pow)
#undef AH_FUNCTION
__device__ __forceinline__ bool isnan(AnalysisHalf value) {return isnan(value.value);}
__device__ __forceinline__ bool isinf(AnalysisHalf value) {return isinf(value.value);}
__device__ __forceinline__ bool isfinite(AnalysisHalf value) {return isfinite(value.value);}
'''


def _split_declarations(source):
    result=[]
    begin=depth=0
    for index,char in enumerate(source):
        if char in '([':depth+=1
        elif char in ')]':depth-=1
        elif char==',' and depth==0:
            result.append(source[begin:index])
            begin=index+1
    result.append(source[begin:])
    return result


def _protect_declarations(source, names):
    """Keep module-declared time/counter locals outside the arithmetic wrapper."""
    names=frozenset(names)
    if not names:
        return source
    if any(not isinstance(name,str) or not name.isidentifier() for name in names):
        raise ValueError('Protected FP16 indicator locals must be identifiers')
    # Mask comments and literals without changing character positions. No
    # implementation text or formulas are copied from an indicator module.
    mask=re.sub(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
                lambda match:''.join('\n' if char=='\n' else ' ' for char in match.group()),source)
    pattern=re.compile(r'(?P<qualifiers>\b(?:(?:const|volatile)\s+)*)\breal\s+(?P<declarations>[^;{}]+);')
    edits=[]
    for match in pattern.finditer(mask):
        declarations=_split_declarations(source[match.start('declarations'):match.end('declarations')])
        selected=[]
        for declaration in declarations:
            variable=re.match(r'\s*(?:[*&]\s*)*([A-Za-z_]\w*)\b',declaration)
            selected.append(variable.group(1) if variable else None)
        if any(variable in names for variable in selected):
            qualifiers=source[match.start('qualifiers'):match.end('qualifiers')]
            replacement=''.join(qualifiers+('float ' if variable in names else 'real ')+declaration.strip()+';'
                                for variable,declaration in zip(selected,declarations))
            edits.append((match.start(),match.end(),replacement))
    for begin,end,replacement in reversed(edits):
        source=source[:begin]+replacement+source[end:]
    return source


def fp16_source(source, *, kind, protected_variables=()):
    """Specialize completed scalar/continuation/parallel/preview source."""
    if kind not in ('scalar','continuation','parallel','preview'):
        raise ValueError('Unknown FP16 indicator source kind: '+str(kind))
    if not isinstance(source,str) or source.count('typedef float real;')!=1:
        raise ValueError('FP16 indicator source must contain one float real typedef')
    if 'ATM_RESEARCH_NATIVE_FP16_INDICATOR' in source:
        raise ValueError('FP16 indicator source was already specialized')
    source=_protect_declarations(source,protected_variables)
    # Time/count fields retain the existing float carrier, never half arithmetic.
    # Their declarations and output stores are metadata, not indicator values.
    for name in protected_variables:
        source=re.sub(r'(\b(?:out|output)\s*\[[^;]+?\])\s*=\s*(?:\(real\)\s*)?'+re.escape(name)+r'\s*;',
                      r'\1.value='+name+';',source)
    return source.replace('typedef float real;',_WRAPPER+'\ntypedef AnalysisHalf real;',1)
