"""Research neural-network precision, independent of account/indicator math."""


def resolve_inference_precision(value=None):
    bits = 32 if value is None else value
    if isinstance(bits, str):
        token = bits.strip().upper()
        if token.startswith('FP'):
            token = token[2:]
        bits = int(token) if token in ('8','16','32') else bits
    if type(bits) is not int or bits not in (8,16,32):
        raise ValueError('inferencePrecision must be FP8, FP16 or FP32; default is FP32')
    return bits
