"""Load trusted module-owned CUDA metadata without live indicator imports.

Ordinary gpu.py modules declare CODE, FIELDS, REQUIRED, STATE, STATE_SIZE,
MOVING_AVERAGE, PARALLEL and lookback(parameters). Optional callbacks:
pack_parameters(values, precisions) returns (normalized_cache_key, packed_values);
build_continuation_source() returns the complete generate_analysis continuation
CUDA body; build_parallel_source() supplies complete module-specific stage code;
build_preview_source() supplies preview_batch with the streaming preview ABI.
FP16_SOURCE(source, *, kind) specializes completed scalar/continuation/parallel/
preview source for IEEE-half arithmetic; absent means FP16 is rejected.
LINEARIZED_VALIDITY optionally maps an exposed field to fields that must be
defined under the original CPU linearize contract; raw histories are unchanged.
The runtime prepends the selected real typedef to each source. FP16 uses the
module hook after ordinary source assembly, with FP32 tensor ABI and protected
time/counter declarations. FP32/FP64 never call this hook. Modules without
a custom preview builder use isolated serial previews for custom continuations.
GPU_COMBINED is an optional tuple of trusted CombinedSpec registrations.
"""
from functools import lru_cache
import importlib.util
from pathlib import Path
from types import SimpleNamespace


def _legacy_private(root):
    """Keep only metadata already published before private gpu.py discovery.

    These descriptors do not distribute, generate or substitute private CUDA
    implementations. An installed module-owned descriptor always takes priority.
    """
    states = {
        'STS': ('fast slow signal msPrevious msAbsolute plusSum minusSum rangeSum adx '
                'dmiPrevious dmiAbsolute mfiPrevious mfiAbsolute woi woiAbsolute woiBase '
                'fastReady slowReady woiReady').split(),
        'MST': 'oi ls priceMA oiMA lsMA buyMA sellMA priceAbs oiAbs lsAbs takerAbs ready'.split(),
    }
    packages = {
        'STS': ('short_term_scalar', ('M', 'F', 'D', 'W', 'S', 'DMI_DX'), ('kline', 'depth')),
        'MST': ('market_sentiment', ('OI', 'LS', 'PRICE_STR', 'OI_STR', 'LS_STR', 'TAKER_STR', 'MST_BASE', 'MST'), ('kline', 'metric', 'aggTrade')),
    }
    def scalar_lookback(parameters):
        return max(parameters[name] for name in ('MMACDFast', 'MMACDSlow', 'DMIxADXNSamples', 'MFINSamples', 'WOINSamples')) + 1
    return {code: SimpleNamespace(CODE=code, MIN_PRECISION=32, PACKAGE=package, PATH=root / package,
        FIELDS=fields, REQUIRED=required, STATE=tuple(states[code]), STATE_SIZE=len(states[code]),
        MOVING_AVERAGE=False, PARALLEL=({'source': 'simulation_parallel.cu', 'scratch': 5,
            'stages': ('sts_prepare', 'sts_recurrences', 'sts_finalize'),
            'launches': ('allbars', 'four', 'bars')} if code == 'STS' else None),
        SOURCE_REPLACEMENTS=(), PREVIEW_FIELDS=1,
        lookback=scalar_lookback if code == 'STS' else lambda parameters: parameters.get('nSamples', 2) + 1)
        for code, (package, fields, required) in packages.items()}


@lru_cache(maxsize = 1)
def plugins():
    root = Path(__file__).resolve().parents[5] / 'sys/data/common/market-analysis'
    result = {}
    for path in sorted(root.glob('*/gpu.py')):
        if path.parent.is_symlink() or path.is_symlink() or path.resolve().parent.parent != root:
            raise ValueError('CUDA analysis module escapes its trusted directory')
        spec = importlib.util.spec_from_file_location('_research_gpu_' + path.parent.name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if not hasattr(module, 'CODE') and hasattr(module, 'GPU_COMBINED'):
            continue
        if module.CODE in result:
            raise ValueError('Duplicate Research CUDA registration: ' + module.CODE)
        module.PACKAGE = path.parent.name
        module.PATH = path.parent
        result[module.CODE] = module
    for code, module in _legacy_private(root).items():
        result.setdefault(code, module)
    return result


def get_plugin(code):
    try:
        return plugins()[code]
    except KeyError:
        raise NotImplementedError('Streaming CUDA analysis is unsupported: ' + str(code)) from None


def minimum_analysis_precision(code):
    """Return trusted module policy; legacy descriptors conservatively use FP32."""
    module = get_plugin(code)
    bits = getattr(module, 'MIN_PRECISION', 32)
    allowed = (8, 16, 32) if code == 'NNA' else (16, 32)
    if type(bits) is not int or bits not in allowed:
        raise ValueError('Invalid MIN_PRECISION for CUDA analysis: ' + str(code))
    return bits


def effective_analysis_precision(code, requested):
    """Resolve indicator arithmetic independently from engine and NNA inference."""
    allowed = (8, 16, 32) if code == 'NNA' else (16, 32, 64)
    if type(requested) is not int or requested not in allowed:
        raise ValueError(('NNA inference precision must be 8, 16 or 32' if code == 'NNA'
                          else 'Analysis precision must be 16, 32 or 64'))
    return max(requested, minimum_analysis_precision(code))
