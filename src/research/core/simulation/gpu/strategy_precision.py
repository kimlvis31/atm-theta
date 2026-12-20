"""Engine-precision strategy arithmetic and independently rounded coefficients."""


def require_strategy_precision(strategy, bits):
    if type(bits) is not int or bits not in (32,64):
        raise ValueError('Strategy arithmetic follows the FP32 or FP64 engine precision')
    return strategy.source


def quantize_strategy_parameters(strategy, candidates, bits, *, device):
    """Round declared real coefficients; keep every symbol's protected slots."""
    import torch
    if type(bits) is not int or bits not in (16,32,64):
        raise ValueError('Strategy parameter precision must be 16, 32 or 64')
    values = torch.as_tensor(candidates,device=device,
        dtype=None if isinstance(candidates,torch.Tensor) else torch.float64)
    if not values.is_floating_point():
        values=values.to(torch.float64)
    components = getattr(strategy,'symbol_strategies',())
    if not components:
        components=(strategy,)*(values.shape[1] if values.ndim==3 else 1)
    declarations=[]
    layouts=[]
    for component in components:
        indices=tuple(component.strategy_parameter_indices)
        protected=set(component.protected_parameter_indices)|set(component.integer_parameter_indices)
        if (len(set(indices))!=len(indices) or any(type(index) is not int or
                not 0<=index<component.parameter_count or index in protected for index in indices)):
            raise ValueError('Invalid strategy real-parameter metadata: '+component.name)
        declarations.append(indices)
        layouts.append((indices,tuple(component.protected_parameter_indices),tuple(component.integer_parameter_indices)))
    # Shared candidate rows cannot represent two symbols with different protected
    # columns. Expand only that case; each symbol then owns its rounded row.
    expanded=values.ndim==2 and len(set(layouts))>1
    base=values[:,None,:].expand(-1,len(components),-1) if expanded else values
    selected=torch.float64 if bits==64 else torch.float32 if bits==32 else torch.float16
    if torch.finfo(values.dtype).bits<=bits:
        return base
    output=None
    for symbol,(component,indices) in enumerate(zip(components,declarations)):
        if not indices or base.ndim==2 and symbol:
            continue
        if output is None:
            output=base.clone()
        source=base if base.ndim==2 else base[:,symbol]
        destination=output if output.ndim==2 else output[:,symbol]
        rounded=source[:,list(indices)].to(selected)
        if not bool(torch.isfinite(rounded).all()):
            raise ValueError('Strategy parameter overflows FP'+str(bits)+' or is not finite')
        positive=set(component.fp16_positive_parameters)&set(indices)
        if positive:
            columns=[indices.index(column) for column in positive]
            if not bool((rounded[:,columns]>0).all()):
                raise ValueError('Positive strategy parameter underflows FP'+str(bits)+' or is not positive')
        destination[:,list(indices)]=rounded.to(destination.dtype)
    return base if output is None else output
