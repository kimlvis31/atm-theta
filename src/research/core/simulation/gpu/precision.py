"""Floating-point precision supported by the Research CUDA kernels."""
DATATYPE_PRECISION = 32


def validate_precision(value):
    """Return 32 or 64; reject unimplemented lower-precision formats."""
    if isinstance(value, bool) or not isinstance(value, int) or value not in (32, 64):
        raise ValueError('DATATYPE_PRECISION must be 32 (FP32) or 64 (FP64); other formats are unsupported.')
    return value


def get_precision():
    return validate_precision(DATATYPE_PRECISION)
