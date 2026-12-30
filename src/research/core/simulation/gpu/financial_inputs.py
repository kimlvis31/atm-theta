"""Compact original financial inputs beside selected-precision strategy data."""


def financial_input_layout(strategy,symbols,parameter_symbols=1):
    components = getattr(strategy,'symbol_strategies',()) or (strategy,)*symbols
    if len(components)!=symbols or parameter_symbols not in (1,symbols):
        raise ValueError('Financial input layout must match ordered symbols and parameters')
    groups,seen,parameter_offsets,feature_offsets,feature_counts = [],{},[],[],[]
    parameter_total,feature_total = 0,0
    positive = set()
    for symbol,component in enumerate(components):
        params = tuple(getattr(component,'protected_parameter_indices',()))
        features = tuple(getattr(component,'protected_feature_indices',()))
        for indices,width in ((params,component.parameter_count),(features,component.feature_count)):
            if len(set(indices))!=len(indices) or any(type(index) is not int or not 0<=index<width for index in indices):
                raise ValueError('Invalid protected financial input indices')
        if (params or features) and component.contract=='target':
            raise ValueError('Protected financial inputs require an intent/orders callback')
        if params:
            owner = 0 if parameter_symbols==1 else symbol
            key = owner,params
            if key not in seen:
                seen[key] = parameter_total
                groups.append((owner,params,parameter_total))
                parameter_total += len(params)
            offset = seen[key]
            parameter_offsets.append(offset)
            positive.update(offset+index for index,column in enumerate(params)
                            if column in component.positive_parameter_indices)
        else:parameter_offsets.append(-1)
        feature_offsets.append(feature_total)
        feature_counts.append(len(features))
        feature_total += len(features)
    return dict(parameter_groups=tuple(groups),parameter_offsets=tuple(parameter_offsets),
        parameter_indices=tuple(tuple(getattr(value,'protected_parameter_indices',())) for value in components),
        feature_indices=tuple(tuple(getattr(value,'protected_feature_indices',())) for value in components),
        feature_offsets=tuple(feature_offsets),feature_counts=tuple(feature_counts),
        parameter_count=parameter_total,feature_count=feature_total,positive_parameters=tuple(sorted(positive)))


def financial_input_bytes(strategy,symbols,bars,candidates,parameter_symbols=1,*,continuing=False,precision=64):
    """Sidecars, largest gather/validation scratch and optional saved originals."""
    layout = financial_input_layout(strategy,symbols,parameter_symbols)
    parameters = candidates*layout['parameter_count']
    features = bars*layout['feature_count']
    gather = max([candidates*len(indices) for _,indices,_ in layout['parameter_groups']]+
                 [bars*len(indices) for indices in layout['feature_indices']]+[0])
    saved = parameters+layout['feature_count'] if continuing else 0
    validation = max(parameters*4,candidates*len(layout['positive_parameters'])*9,
                     layout['feature_count']*12 if continuing else 0)
    return (parameters+features+saved)*(precision//8)+max(gather*12,validation)


def pack_financial_inputs(layout,candidates,analysis,*,device,dtype=None):
    import torch
    dtype = torch.float64 if dtype is None else dtype
    raw_parameters = torch.as_tensor(candidates,device=device,
        dtype=None if isinstance(candidates,torch.Tensor) else torch.float64)
    raw_analysis = torch.as_tensor(analysis,device=device,
        dtype=None if isinstance(analysis,torch.Tensor) else torch.float64)
    if raw_parameters.ndim not in (2,3) or raw_analysis.ndim!=3:
        raise ValueError('Financial inputs require candidate rows and [symbol,bar,feature] data')
    count,bars = len(raw_parameters),raw_analysis.shape[1]
    parameters = torch.empty((count,layout['parameter_count']),dtype=dtype,device=device)
    features = torch.empty(bars*layout['feature_count'],dtype=dtype,device=device)
    for owner,indices,offset in layout['parameter_groups']:
        values = raw_parameters if raw_parameters.ndim==2 else raw_parameters[:,owner]
        parameters[:,offset:offset+len(indices)].copy_(values[:,list(indices)])
    if parameters.numel() and not bool(torch.isfinite(parameters).all()):
        raise ValueError('Financial parameters must be finite engine-precision values')
    if layout['positive_parameters'] and not bool((parameters[:,list(layout['positive_parameters'])]>0).all()):
        raise ValueError('Declared positive financial parameters must be positive')
    for symbol,indices in enumerate(layout['feature_indices']):
        if indices:
            begin = bars*layout['feature_offsets'][symbol]
            features[begin:begin+bars*len(indices)].view(bars,len(indices)).copy_(raw_analysis[symbol][:,list(indices)])
    return parameters,features


def financial_feature_row(layout,values,bars,index):
    import torch
    output = torch.empty(layout['feature_count'],dtype=values.dtype,device=values.device)
    for offset,width in zip(layout['feature_offsets'],layout['feature_counts']):
        output[offset:offset+width].copy_(values[bars*offset+index*width:bars*offset+(index+1)*width])
    return output
