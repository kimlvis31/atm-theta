"""Allocation-free market preparation accounting in the analysis budget.

Model weights are reported separately: market loaders already subtract them
before passing max_bytes. Temporary symbol buffers do not multiply by symbols.
"""
import inspect


def resolve_memory_budget(max_bytes,device='cuda'):
    """Use current device availability when no internal sub-budget was passed."""
    if max_bytes is None:
        import torch
        selected = torch.device('cuda',device) if type(device) is int else torch.device(device)
        if selected.type!='cuda':raise ValueError('Research GPU memory budget requires a CUDA device')
        max_bytes = int(torch.cuda.mem_get_info(selected)[0])
    if type(max_bytes) is not int or max_bytes<=0:
        raise ValueError('GPU memory budget must be a positive available byte count')
    return max_bytes


def _integer_attribute(value,name):
    selected = inspect.getattr_static(value,name,0)
    return selected if type(selected) is int and selected>=0 else 0


def plan_market_memory(symbols,bars,interval_rows,widths,features,*,precision,price_bytes,
                       ivp,include_depth,max_bytes,models=None,workload=None):
    scalar = 8 if precision==64 else 4
    rows = sum(interval_rows.values())
    raw_bytes = symbols*bars*sum(widths.values())*scalar
    source_bytes = symbols*bars*(len(widths)+1)*8
    aggregate_bytes = symbols*rows*(sum(widths.values())*scalar+32)
    ivp_bytes = symbols*(bars+rows)*11*8 if ivp and precision!=64 else 0
    from .tick_inputs import TICK_CODES
    tick_inputs = (any(feature.source=='indicator' and feature.analysis in TICK_CODES for feature in features) or
                   any(entry['source']=='analysis' and entry['target'].split('_')[0] in TICK_CODES
                       for model in (models or {}).values() for entry in model.getInputs() or ()))
    tick_bytes = symbols*(bars+rows)*11*8 if tick_inputs else 0
    prices_bytes = symbols*bars*4*price_bytes
    depth_bytes = symbols*bars*13*price_bytes if include_depth else 0
    output_bytes = symbols*bars*len(features)*scalar
    output_peak = output_bytes*(3 if any(feature.source=='combined' for feature in features) else 2)
    resident = raw_bytes+source_bytes+aggregate_bytes+ivp_bytes+tick_bytes+prices_bytes+depth_bytes
    # A final stack coexists with per-symbol compact depth outputs. Price
    # outputs usually alias retained raw klines; protected copies are compact.
    raw_price_bytes = 8 if ivp or price_bytes==8 else scalar
    price_copies = prices_bytes if price_bytes!=raw_price_bytes or price_bytes!=scalar and not ivp else 0
    symbol_staging = bars*sum(widths.values())*max(scalar,price_bytes)
    symbol_staging += bars*sum(widths.values())  # isinf validation mask.
    if tick_inputs:
        symbol_staging += bars*11*16  # Original carrier and promotion copy.
    aggregate_staging = max(interval_rows.values(),default=0)*32
    preparation_peak = resident+depth_bytes+price_copies+symbol_staging+aggregate_staging
    # Two independent bounded preparation workers and completed output cache
    # keep their existing limits. Generic indicator caches share the remainder.
    result_cache,workspace = max_bytes//8,max_bytes//2
    from .plugins import get_plugin
    cache_entries = [(feature.interval,feature.analysis) for feature in features
                     if feature.source=='indicator' and feature.analysis!='NNA']
    model_bytes,nna_bytes,nna_minimum = 0,0,0
    prefix_intervals = {feature.interval for feature in features if feature.interval and not feature.closed and
                        not (feature.source=='indicator' and feature.analysis=='IVP')}
    ivp_prefix_intervals = {feature.interval for feature in features if feature.interval and not feature.closed and
                            feature.source=='indicator' and feature.analysis=='IVP'}
    tick_prefix_intervals = {feature.interval for feature in features if feature.interval and not feature.closed and
                            feature.source=='indicator' and feature.analysis in TICK_CODES}
    nna_cache_intervals = set()
    unknown_models = []
    for code,model in (models or {}).items():
        if any(type(inspect.getattr_static(model,name,None)) is not int for name in
               ('parameter_bytes','inference_workspace_fixed_bytes','inference_workspace_bytes_per_row')):
            unknown_models.append(code)
        model_bytes += _integer_attribute(model,'parameter_bytes')
        fixed = _integer_attribute(model,'inference_workspace_fixed_bytes')
        extra = _integer_attribute(model,'inference_workspace_bytes_per_row')
        getter = inspect.getattr_static(model,'getNKlines',None)
        window = model.getNKlines() if callable(getter) else 1
        inputs = model.getInputs()
        if inputs is None:
            prefix_intervals.update(interval_rows)
        for entry in inputs or ():
            interval = entry.get('intervalID',0)
            if interval and entry['source'] in ('analysis','aggregated'):
                prefix_intervals.add(interval)
                if entry['source']=='analysis':
                    nna_cache_intervals.add(interval)
                    if entry['target'].split('_')[0]=='IVP':ivp_prefix_intervals.add(interval)
                    if entry['target'].split('_')[0] in TICK_CODES:tick_prefix_intervals.add(interval)
        cache_entries.extend((entry['intervalID'],entry['target'].split('_')[0]) for entry in inputs or ()
                             if entry['source']=='analysis' and entry['target'].split('_')[0]!='NNA')
        fields = len(inputs) if inputs is not None else 6
        row = window*fields*40+8+extra
        budget = max(0,workspace//2-fixed)
        capacity = (workload or {}).get('nnaBatchSize',128)
        nna_minimum = max(nna_minimum,fixed+capacity*row)
        nna_bytes = max(nna_bytes,fixed+capacity*row)
    if precision==64:prefix_intervals.update(ivp_prefix_intervals)
    # Both ends can be incomplete when the request starts inside a timeframe.
    prefix_bytes = symbols*sum((interval_rows.get(interval,0)+2)*(sum(widths.values())*scalar+32)
                               for interval in prefix_intervals)
    if precision!=64:prefix_bytes += symbols*sum((interval_rows.get(interval,0)+2)*11*8 for interval in ivp_prefix_intervals)
    prefix_bytes += symbols*sum((interval_rows.get(interval,0)+2)*
        ((sum(widths.values())-11)*scalar+11*8+32) for interval in tick_prefix_intervals)
    resident += prefix_bytes
    cache = min(max_bytes//2,max_bytes-resident-output_peak-result_cache-workspace)
    minimum_cache = symbols*max((max(bars if interval==0 else interval_rows.get(interval,0),1)*
        len(get_plugin(analysis).FIELDS)*(16 if analysis=='IVP' else scalar)
        for interval,analysis in cache_entries),default=1)
    ordinary_cache = max(cache,0)//2 if nna_cache_intervals else max(cache,0)
    nna_cache = max(cache,0)-ordinary_cache
    minimum_nna_cache = symbols*len(nna_cache_intervals)*max((
        max(interval_rows.get(interval,0)+2,1)*len(get_plugin(analysis).FIELDS)*(16 if analysis=='IVP' else scalar)
        for interval,analysis in cache_entries if interval in nna_cache_intervals),default=0)
    peak = max(preparation_peak,resident+output_peak+max(cache,0)+result_cache+workspace)
    return dict(raw_bytes=raw_bytes,source_bytes=source_bytes,aggregate_bytes=aggregate_bytes,
        ivp_bytes=ivp_bytes,tick_bytes=tick_bytes,price_bytes=prices_bytes,depth_bytes=depth_bytes,resident_bytes=resident,
        feature_output_bytes=output_bytes,feature_peak_bytes=output_peak,nna_prefix_bytes=prefix_bytes,symbol_staging_bytes=symbol_staging,
        preparation_peak_bytes=preparation_peak,indicator_cache_bytes=max(cache,0),
        ordinary_cache_bytes=ordinary_cache,nna_cache_bytes=nna_cache,nna_cache_intervals=tuple(sorted(nna_cache_intervals)),
        minimum_indicator_cache_bytes=minimum_cache,result_cache_bytes=result_cache,
        minimum_nna_cache_bytes=minimum_nna_cache,
        workspace_bytes=workspace,nna_workspace_bytes=nna_bytes,nna_minimum_workspace_bytes=nna_minimum,
        separately_reserved_model_bytes=model_bytes,peak_bytes=peak,
        models_without_complete_memory_metadata=tuple(unknown_models),
        fits=ordinary_cache>=minimum_cache and nna_cache>=minimum_nna_cache and
             preparation_peak<=max_bytes and nna_minimum<=workspace//2)
