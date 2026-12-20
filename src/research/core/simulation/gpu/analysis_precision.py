"""Guarded FP16 dimensionless coefficients; market arithmetic stays FP32.

Apply after module-owned source assembly so scalar, staged and preview kernels
share one policy. FP32/FP64 sources are returned byte-for-byte unchanged.
"""
import re


HALF_PARAMETERS = {'BOL': (5,), 'PSAR': (0,1,2), 'SWING': (0,), 'STS': (7,8,9,10,11)}
HALF_SMOOTHING = frozenset(('EMA','VOL','BOL','NES','WOI','MFI','DMIxADX','MMACD','MST','STS','TPD'))
NO_HALF_REASON = {
    'SMA': 'Price sums and integer sample division have no independent floating coefficient.',
    'WMA': 'Price sums, integer weights and their denominator retain FP32 arithmetic.'}


def apply_analysis_precision(source, analysis, precision):
    if precision!=16 or analysis not in HALF_SMOOTHING and analysis not in HALF_PARAMETERS:
        return source
    from .precision import strategy_precision_source
    helper = strategy_precision_source(16) + r'''
__device__ __forceinline__ bool research_half_safe(float x) {
    return isfinite(x) && (x==0 || (fabsf(x)>=0.00006103515625f && fabsf(x)<=65504.0f));
}
__device__ __forceinline__ float research_half_coefficient(float x) {
    return research_half_safe(x) ? theta_half(x) : x;
}
__device__ __forceinline__ float research_half_complement(float x) {
    if(research_half_safe(x)) {
        float complement=theta_half_sub(1.0f,x);
        // Tiny positive alpha can otherwise round its complement to one and
        // turn a smoothing recurrence into amplification over long histories.
        if(x+complement==1.0f) return complement;
    }
    return 1.0f-x;
}
__device__ __forceinline__ float research_psar_parameter(const float *p,int index) {
    float start=research_half_coefficient(p[0]),maximum=research_half_coefficient(p[2]);
    // A valid FP32 start/maximum pair must not collapse to one half value.
    if(index!=1 && !(start<maximum)) return p[index];
    return index==0 ? start : index==2 ? maximum : research_half_coefficient(p[1]);
}
'''
    if analysis in HALF_SMOOTHING:
        pattern = r'\b([A-Za-z_]\w*)=(\(real\)2/\([^()\n;,]+\))'
        source = re.sub(pattern,lambda match: match[1]+'=research_half_coefficient('+match[2]+')'
                        if match[1].lower().endswith('alpha') else match[0],source)
        source = re.sub(r'\(real\)1-([A-Za-z_]\w*)',
                        lambda match: 'research_half_complement('+match[1]+')'
                        if match[1].lower().endswith('alpha') else match[0],source)
    positions = HALF_PARAMETERS.get(analysis,())
    if positions:
        source = re.sub(r'\bp\[([0-9]+)\]',lambda match:
            ('research_psar_parameter(p,'+match[1]+')' if analysis=='PSAR' else
             'research_half_coefficient('+match[0]+')') if int(match[1]) in positions else match[0],source)
    return helper+source
