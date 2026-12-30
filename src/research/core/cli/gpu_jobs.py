"""Offline GPU jobs with validated local arrays or read-only market IPC."""
import json
import math
from pathlib import Path
import threading


def safe_path(project, name, suffix):
    root = Path(project).resolve(strict = True)
    if not isinstance(name,str) or not name or Path(name).is_absolute():
        raise ValueError('Data paths must be relative to this project')
    requested = root / name
    resolved = requested.resolve(strict = True)
    if not resolved.is_relative_to(root) or resolved.suffix.lower() != suffix or not resolved.is_file():
        raise ValueError('Choose a project-local ' + suffix + ' file')
    for part in (requested,*requested.parents):
        if part == root:
            break
        if part.is_symlink() or (hasattr(part,'is_junction') and part.is_junction()):
            raise ValueError('GPU data paths must not contain symbolic links or junctions')
    if any(part.startswith('.') for part in resolved.relative_to(root).parts):
        raise ValueError('Hidden project paths cannot be GPU data inputs')
    return resolved


def read_json(path, maximum = 256*1024):
    from .launch import _uniqueFields, _invalidConstant
    with path.open('rb') as source:
        raw=source.read(maximum+1)
    if len(raw)>maximum:
        raise ValueError('GPU JSON input exceeds its size limit')
    data=json.loads(raw.decode('utf-8'),object_pairs_hook=_uniqueFields,
                    parse_constant=lambda value:_invalidConstant())
    if not isinstance(data,dict):
        raise ValueError('GPU JSON input must be an object')
    return data


def _job_precision_groups(data,kind,*,announce=False):
    from ..simulation.gpu.precision import resolve_precision,resolve_precision_groups,announce_precision_adjustments
    legacy=resolve_precision(kind,data.get('precision',32))
    groups=resolve_precision_groups(kind,legacy,engine_precision=data.get('enginePrecision'),
        analysis_precision=data.get('analysisPrecision'),strategy_parameter_precision=data.get('strategyParameterPrecision'),inference_precision=data.get('inferencePrecision'))
    if announce:
        announce_precision_adjustments(groups)
    return groups


def _available_gpu_bytes(job,stage,device='cuda'):
    """Use actual free memory at this stage, never a user-supplied ceiling."""
    import torch
    job['input'].pop('memoryLimitMiB',None)  # Compatibility input, intentionally ineffective.
    free,total=torch.cuda.mem_get_info(device)
    free,total=int(free),int(total)
    job.setdefault('_memoryAvailability',{})[stage]={'freeBytes':free,'totalBytes':total}
    if free<=0:
        raise MemoryError('No free CUDA memory is available for '+stage)
    return free


def _require_job_precision(job, kind):
    """Reject unavailable hardware/strategy modes before reading market data."""
    from ..simulation.gpu.precision import require_precision
    from ..simulation.gpu.strategy_precision import require_strategy_precision
    groups=_job_precision_groups(job['input'],kind,announce=True)
    require_precision(kind,groups.analysis)
    if groups.engine!=groups.analysis:
        require_precision(kind,groups.engine)
    names, specs, components = _resolve_strategies(job['input'], job['project'])
    for component in components.values():
        require_strategy_precision(component, groups.engine)
    # Financial arithmetic uses the selected engine format; statistics stay FP64.
    require_precision('simulation',groups.engine_carrier)
    job['input'].pop('memoryLimitMiB',None)
    _bind_account_symbols(job)
    if isinstance(job['input']['strategy'], dict):
        from ..simulation.gpu.mixed_strategies import mixed_strategy
        strategy = mixed_strategy(tuple(components[symbol] for symbol in names), job['configs'])
    else:
        strategy = next(iter(components.values()))
        job['_strategySpec'] = next(iter(specs.values()))
    job['_strategySpecs'], job['_strategy'] = specs, strategy
    job['_precisionGroups']=groups
    from ..simulation.gpu.precision import resolve_precision
    return resolve_precision(kind,job['input'].get('precision',32))


def _resolve_strategies(data, project):
    """Resolve trusted factories in account symbol order, once per name."""
    from ..simulation.gpu.strategy_registry import load_registry
    selected = data.get('strategy')
    symbols = data.get('symbols')
    if isinstance(selected, dict):
        if not isinstance(symbols, dict) or set(selected) != set(symbols):
            raise ValueError('strategy mapping must name every configured symbol exactly')
        names = {symbol: selected[symbol] for symbol in symbols}
    else:
        names = {symbol: selected for symbol in symbols or (None,)}
    if any(not isinstance(name, str) or not name for name in names.values()):
        raise ValueError('strategy must contain registered strategy names')
    registry = load_registry(project)
    specs, built = {}, {}
    for name in dict.fromkeys(names.values()):
        spec = registry.resolve(name)
        specs[name], built[name] = spec, spec.build(project)
    return names, {symbol: specs[name] for symbol, name in names.items()}, {symbol: built[name] for symbol, name in names.items()}


def _bind_account_symbols(job):
    """Also cover callers that construct a validated job without prepare()."""
    from ..simulation.gpu.engine import resolve_symbol_config
    symbols=tuple(job['input']['symbols'])
    if len(symbols)!=len(job['configs']):
        raise ValueError('Account settings must match the ordered job symbols')
    job['configs']=[resolve_symbol_config(config,symbol) for symbol,config in zip(symbols,job['configs'])]


def prepare(project, name, kind):
    """Validate JSON and file locations before starting a background worker."""
    if not isinstance(name,str):
        raise ValueError('Use --file NAME.json')
    relative = name if name.replace('\\','/').startswith('scripts/research/optimization/') else 'scripts/research/optimization/'+name
    path=safe_path(project,relative,'.json')
    base=(Path(project)/'scripts/research/optimization').resolve()
    if not path.is_relative_to(base):
        raise ValueError('GPU job JSON must be inside scripts/research/optimization/')
    data=read_json(path)
    requested_precisions={name:data.get(name) for name in ('precision','enginePrecision','analysisPrecision','strategyParameterPrecision','inferencePrecision')}
    allowed={'gpuWorkload','jobCode','strategy','data','symbols','initialBalance','parameters','parameterSpecs','optimizer','scoring','analysisParameters','memoryLimitMiB','considerSlippage','partialLimitFills','precision','enginePrecision','analysisPrecision','strategyParameterPrecision','inferencePrecision'}
    if set(data)-allowed:
        raise ValueError('Unknown GPU job fields: '+', '.join(sorted(set(data)-allowed)))
    data.pop('memoryLimitMiB',None)
    groups=_job_precision_groups(data,kind,announce=True)
    if str(data.get('analysisPrecision')).strip().upper() in ('16','FP16'):
        data['analysisPrecision']=groups.analysis
    from ..simulation.gpu.precision import resolve_precision
    data['precision']=resolve_precision(kind,data.get('precision',32))
    if not isinstance(data.get('symbols'),dict) or not data['symbols']:
        raise ValueError('symbols must map symbol names to SymbolConfig settings')
    names, strategySpecs, registeredStrategies = _resolve_strategies(data, project)
    mixed = isinstance(data['strategy'], dict)
    if mixed and kind != 'optimization':
        raise ValueError('Per-symbol CLI strategy selections require optimization')
    strategySpec = next(iter(strategySpecs.values()))
    from ..simulation.gpu.engine import SymbolConfig
    configs=[]
    for symbol,settings in data['symbols'].items():
        if not isinstance(symbol,str) or not symbol or not isinstance(settings,dict):
            raise ValueError('Each symbol needs a name and settings object')
        if 'symbol' in settings:
            raise ValueError('SymbolConfig symbol is supplied by the surrounding symbols mapping')
        config=SymbolConfig(symbol=symbol,**settings)
        config.values();configs.append(config)
    if type(data.get('considerSlippage', False)) is not bool:
        raise ValueError('considerSlippage must be boolean')
    if type(data.get('partialLimitFills', False)) is not bool:
        raise ValueError('partialLimitFills must be boolean')
    if any(getattr(registeredStrategies[symbol], 'contract', 'target') != 'orders' and
           getattr(config, 'direction', 'BOTH') != 'BOTH' for symbol, config in zip(names, configs)):
        raise ValueError('Directional restrictions require a registered orders strategy')
    if sum(c.allocation_ratio for c in configs)>1+1e-12:
        raise ValueError('Symbol allocation ratios must sum to <= 1')
    source=data.get('data')
    if not isinstance(source,dict) or set(source)-{'prices','analysis','kline','exports','market','depth','timestamps','liquidity'}:
        raise ValueError('data requires prices+analysis, prices+kline (sma), or exports')
    paths={}
    if 'market' in source:
        from .gpu_market import validate_market
        paths = {'market': validate_market(data, streaming=kind=='optimization' and all(
            getattr(value, 'continuation_safe', False) for value in registeredStrategies.values()),
            strategy_specs=strategySpecs)}
    elif 'exports' in source:
        if data.get('partialLimitFills'):
            raise ValueError('partialLimitFills requires data.market or explicit data.liquidity; exports lack volume source metadata')
        if data.get('considerSlippage'):
            raise ValueError('Slippage requires data.market or explicit depth arrays')
        if set(source)!={'exports'} or not isinstance(source['exports'],list) or len(source['exports'])!=len(configs):
            raise ValueError('exports needs one {data,descriptor} entry per symbol')
        paths['exports']=[]
        for entry in source['exports']:
            if not isinstance(entry,dict) or set(entry)!={'data','descriptor'}:
                raise ValueError('Each export requires data and descriptor paths')
            paths['exports'].append((safe_path(project,entry['data'],'.npy'),safe_path(project,entry['descriptor'],'.json')))
    else:
        required={'prices','kline' if not mixed and strategySpec.input_kind=='kline_window' else 'analysis'}
        if mixed and any(spec.input_kind == 'kline_window' for spec in strategySpecs.values()):
            required.add('kline')
        if 'timestamps' in source:
            required.add('timestamps')
        if data.get('considerSlippage'):
            required.add('depth')
        if data.get('partialLimitFills'):
            if 'liquidity' not in source:
                raise ValueError('partialLimitFills requires data.liquidity [symbols,bars,3]: volume, taker-buy volume, source')
            required.add('liquidity')
        if set(source)!=required:
            raise ValueError('data fields must be '+', '.join(sorted(required)))
        paths={key:safe_path(project,value,'.npy') for key,value in source.items()}
        if any(getattr(value, 'contract', 'target') == 'orders' for value in registeredStrategies.values()) and 'timestamps' not in paths:
            raise ValueError('Orders strategies require data.timestamps with absolute UTC seconds')
    from ..simulation.gpu.precision import resolve_workload
    if 'gpuWorkload' in data and data['gpuWorkload'] is None:
        raise ValueError('gpuWorkload must be an object')
    resolve_workload(data.get('gpuWorkload'))
    if kind=='simulation' and set(data.get('gpuWorkload',{})) & {'chunkBars','bufferCount'}:
        raise ValueError('gpuWorkload.chunkBars and bufferCount apply to streaming simulation or optimization; this GPU job uses full-history simulation')
    initial=data.get('initialBalance',1000.)
    if type(initial) not in (int,float) or not math.isfinite(initial) or initial<=0:
        raise ValueError('initialBalance must be positive and finite')
    if kind=='simulation' and ('parameters' not in data or 'parameterSpecs' in data):
        raise ValueError('GPU simulation requires explicit parameters rows')
    if kind=='optimization' and ('parameterSpecs' not in data or 'parameters' in data):
        raise ValueError('Optimization requires parameterSpecs instead of parameters')
    if kind=='optimization':
        from ..optimization.parameter_optimizer import ParameterSpec,ParameterSpace,OptimizerConfig,ScoreConfig
        parameter_names = {symbol: spec.parameter_names for symbol, spec in strategySpecs.items()} if mixed else None
        space=ParameterSpace([ParameterSpec(**entry) for entry in data['parameterSpecs']],list(data['symbols']),
                             **({'strategy_parameters': parameter_names} if mixed else {}))
        OptimizerConfig(**data.get('optimizer',{}));ScoreConfig(**data.get('scoring',{}))
        expected = set().union(*(set(spec.parameter_names) for spec in strategySpecs.values()))
        if {spec.name for spec in space.specs if spec.kind == 'strategy'} != expected:
            raise ValueError('Strategy parameterSpecs must match the registered strategy parameter names')
        analysisSpecs = [spec for spec in space.specs if spec.kind == 'analysis']
        if mixed or any(key in paths.get('market', {}) for key in
                        ('analysisSettingsBySymbol', 'combinedSettingsBySymbol', 'externalInputs')):
            from .gpu_market_mixed import validate_bindings
            validate_bindings(data, strategySpecs, space.specs, paths.get('market'))
        elif analysisSpecs and strategySpec.input_kind != 'kline_window':
            if 'market' not in paths:
                raise ValueError('Indicator parameter search requires data.market raw histories; fixed exports cannot be recalculated')
            from .gpu_market import AnalysisParameterBinding
            binding = AnalysisParameterBinding(strategySpec.features, paths['market'].get('analysisSettings', {}),
                                               paths['market'].get('combinedSettings'))
            binding.validate_specs(space.specs)
        if not mixed and strategySpec.input_kind=='kline_window':
            samples=[spec for spec in space.specs if spec.kind=='analysis']
            if not samples or any(spec.name!='nSamples' or spec.decimals!=0 or spec.minimum<2 for spec in samples):
                raise ValueError(f'{strategySpec.input_indicator} requires integer analysis nSamples parameter specifications >=2')
        for symbol, component in registeredStrategies.items():
            positive_names = {strategySpecs[symbol].parameter_names[index]
                              for index in component.positive_parameter_indices}
            for parameter_index, parameter in enumerate(space.specs):
                if (parameter.kind == 'strategy' and parameter.name in positive_names and
                        parameter.scope in ('shared', symbol) and
                        (space.minimum[parameter_index] <= 0 or
                         (space.fixed[parameter_index] is not None and space.fixed[parameter_index] <= 0))):
                    raise ValueError('Strategy parameter must be positive: ' + parameter.name)
    elif not mixed and strategySpec.input_kind=='kline_window':
        fixed=data.get('analysisParameters')
        if not isinstance(fixed,dict) or set(fixed)!={'nSamples'} or type(fixed['nSamples']) is not int or fixed['nSamples']<2:
            raise ValueError(strategySpec.input_indicator + ' simulation requires analysisParameters: {nSamples: integer >=2}')
    return {'input':data,'paths':paths,'configs':configs,'kind':kind,'project':str(Path(project).resolve()),
            '_precisionGroups':groups,'_requestedPrecisions':requested_precisions}


def _load_arrays(job, should_stop = None):
    _bind_account_symbols(job)
    if 'market' in job['paths']:
        from .gpu_market import load_market
        return load_market(job, job.get('ipcA'), should_stop = should_stop)
    import numpy
    import torch
    from ..simulation.gpu.precision import resolve_precision
    data=job['input'];paths=job['paths'];device=torch.device('cuda')
    groups=_job_precision_groups(data,job['kind'])
    dtype=torch.float64 if groups.analysis_carrier==64 else torch.float32
    price_dtype=torch.float64 if groups.engine_carrier==64 else torch.float32
    _available_gpu_bytes(job,'input',device)
    def load(path):
        array=numpy.load(path,allow_pickle=False,mmap_mode='r')
        if array.dtype.kind not in ('f','i','u') or array.size>250_000_000:
            raise ValueError('GPU input must be a numeric .npy array with <=250 million elements')
        return array
    def tensor(array, selected_dtype = None, financial_field = None):
        selected_dtype = dtype if selected_dtype is None else selected_dtype
        if financial_field is not None and selected_dtype==torch.float64 and array.dtype.kind=='f' and array.dtype.itemsize<8:
            note=(financial_field+' input was '+str(array.dtype)+
                  '; promoted to FP64, but precision already lost in the input cannot be recovered.')
            notes=job.setdefault('_inputPrecisionNotes',[])
            if note not in notes:
                import warnings
                notes.append(note)
                warnings.warn('[Research precision] '+note,UserWarning,stacklevel=2)
        # Copy a read-only memory map once into owned contiguous device storage.
        free=_available_gpu_bytes(job,'input',device)
        needed=array.size*(4 if selected_dtype==torch.float32 else 8)
        if needed*2>free:
            raise MemoryError('GPU input conversion/stack requires '+str(needed*2)+
                              ' bytes; available CUDA memory is '+str(free))
        return torch.tensor(numpy.asarray(array),dtype=selected_dtype,device=device).contiguous()
    if data.get('partialLimitFills'):
        if 'liquidity' not in paths:
            raise ValueError('partialLimitFills requires explicit data.liquidity for local arrays')
        job['_liquidity'] = tensor(load(paths['liquidity']), price_dtype,financial_field='liquidity')
        if job['_liquidity'].ndim == 2:
            job['_liquidity'] = job['_liquidity'].unsqueeze(0)
    if 'depth' in paths:
        job['_depth'] = tensor(load(paths['depth']),price_dtype,financial_field='depth')
        if job['_depth'].ndim == 2:
            job['_depth'] = job['_depth'].unsqueeze(0)
    if 'timestamps' in paths:
        times = load(paths['timestamps'])
        if times.dtype.kind not in ('i', 'u') or times.ndim != 1:
            raise ValueError('timestamps must be a one-dimensional integer array of UTC seconds')
        if numpy.any(times < 0) or numpy.any(times >= 2**63):
            raise ValueError('timestamps must contain nonnegative int64 UTC seconds')
        job['_timestamps'] = torch.tensor(numpy.asarray(times), dtype = torch.int64, device = device)
    name=data['strategy']
    from ..simulation.gpu.strategy_registry import load_registry
    mixed = isinstance(name, dict)
    specifications = job.get('_strategySpecs')
    if mixed and specifications is None:
        _, specifications, components = _resolve_strategies(data, job['project'])
        from ..simulation.gpu.mixed_strategies import mixed_strategy
        job['_strategy'] = mixed_strategy(tuple(components.values()), job['configs'])
    spec=next(iter(specifications.values())) if mixed else job.get('_strategySpec') or load_registry(job['project']).resolve(name)
    strategy=job.get('_strategy') or spec.build(job['project'])
    protected_features=any(getattr(component,'protected_feature_indices',()) for component in
                           (getattr(strategy,'symbol_strategies',()) or (strategy,)))
    analysis_input_dtype=torch.float64 if protected_features and groups.engine==64 else dtype
    raw_by_symbol = {}
    analysis=None;builder=None;raw=None
    if 'exports' in paths:
        prices=[];analyses=[];raws=[];timestamps=None
        for symbol,(npy,desc) in zip(data['symbols'],paths['exports']):
            selectedSpec = specifications[symbol] if mixed else spec
            keys=(selectedSpec.export_columns or
                  tuple('OPENTIME' if feature.source == 'timestamp' else feature.name
                        for feature in selectedSpec.features))
            array=load(npy);descriptor=read_json(desc);mapping=descriptor['indexIdentifier']
            if descriptor.get('positionSymbol',descriptor.get('symbol'))!=symbol:
                raise ValueError('Export descriptor symbol must match the requested symbol')
            def columns(names,selected_dtype=None,financial_field=None):
                if any(key not in mapping for key in names):
                    raise ValueError('Export descriptor is missing registered columns: '+', '.join(key for key in names if key not in mapping))
                indices=[mapping[key] for key in names]
                if array.ndim!=2 or any(type(i) is not int or i<0 or i>=array.shape[1] for i in indices):
                    raise ValueError('Export descriptor has invalid column indices')
                return tensor(array[:,indices],selected_dtype,financial_field=financial_field)
            time_index=mapping.get('OPENTIME')
            if type(time_index) is not int or array.ndim!=2 or not 0<=time_index<array.shape[1]:
                raise ValueError('Export requires a valid OPENTIME column')
            times=numpy.asarray(array[:,time_index],dtype=numpy.float64)
            if not numpy.isfinite(times).all():raise ValueError('Export timestamps must be finite')
            if numpy.any(times < 0) or numpy.any(times >= 2**63) or numpy.any(times != numpy.floor(times)):
                raise ValueError('Export timestamps must contain nonnegative integer UTC seconds')
            order=numpy.argsort(times,kind='stable');times=times[order]
            if len(times)<2 or not (numpy.diff(times)>0).all():
                raise ValueError('Export timestamps must be unique and sortable')
            if selectedSpec.input_kind=='kline_window' and not (numpy.diff(times)==60).all():
                raise ValueError(f'{selectedSpec.input_indicator} exports must contain contiguous one-minute bars')
            if timestamps is not None and not numpy.array_equal(timestamps,times):
                raise ValueError('All symbol exports must have identical OPENTIME timestamps')
            timestamps=times;array=array[order]
            prices.append(columns(['KLINE_OPENPRICE','KLINE_HIGHPRICE','KLINE_LOWPRICE','KLINE_CLOSEPRICE'],price_dtype,
                                  financial_field='prices'))
            if selectedSpec.input_kind=='kline_window':
                value = columns(['OPENTIME','CLOSETIME','KLINE_OPENPRICE','KLINE_HIGHPRICE','KLINE_LOWPRICE',
                    'KLINE_CLOSEPRICE','KLINE_NTRADES','KLINE_VOLBASE','KLINE_VOLQUOTE',
                    'KLINE_VOLBASETAKERBUY','KLINE_VOLQUOTETAKERBUY'])
                if mixed:
                    raw_by_symbol[symbol] = value
                    analyses.append(value.new_zeros((len(value), strategy.feature_count)))
                else:
                    raws.append(value)
            else:
                component = strategy.symbol_strategies[len(analyses)] if mixed else strategy
                relative = component.relative_time_feature_indices
                if relative:
                    missing = [key for key in keys if key not in mapping]
                    if missing:
                        raise ValueError('Export descriptor is missing registered columns: ' + ', '.join(missing))
                    indices = [mapping[key] for key in keys]
                    if array.ndim != 2 or any(type(index) is not int or not 0 <= index < array.shape[1] for index in indices):
                        raise ValueError('Export descriptor has invalid column indices')
                    values = numpy.array(array[:, indices], dtype=numpy.float64, copy=True)
                    values[:, list(relative)] -= values[0:1, list(relative)]
                    analyses.append(tensor(values, analysis_input_dtype,
                        financial_field='order payload' if protected_features else None))
                else:
                    analyses.append(columns(keys, analysis_input_dtype,
                        financial_field='order payload' if protected_features else None))
            if mixed and analyses[-1].shape[1] < strategy.feature_count:
                analyses[-1] = torch.nn.functional.pad(analyses[-1], (0,strategy.feature_count-analyses[-1].shape[1]))
        prices=torch.stack(prices)
        job['_timestamps'] = torch.tensor(timestamps, dtype = torch.int64, device = device)
        if not mixed and spec.input_kind=='kline_window':raw=torch.stack(raws)
        else:analysis=torch.stack(analyses)
    else:
        prices=tensor(load(paths['prices']),price_dtype,financial_field='prices')
        if prices.ndim==2:
            prices=prices.unsqueeze(0)
        if not mixed and spec.input_kind=='kline_window':
            raw=tensor(load(paths['kline']))
            if raw.ndim==2:raw=raw.unsqueeze(0)
        else:
            values=load(paths['analysis'])
            components = getattr(strategy, 'symbol_strategies', ()) or (strategy,)
            if any(component.relative_time_feature_indices for component in components):
                if (values.ndim not in (2, 3) or values.shape[-1] != strategy.feature_count or
                        (mixed and (values.ndim != 3 or values.shape[0] != len(components)))):
                    raise ValueError('Relative-time analysis must match registered symbol and feature columns')
                values = numpy.array(values, dtype=numpy.float64, copy=True)
                if values.ndim == 2 and not mixed:
                    columns = list(strategy.relative_time_feature_indices)
                    values[:, columns] -= values[0:1, columns]
                elif values.ndim == 3:
                    for index in range(values.shape[0]):
                        columns = list(components[index if mixed else 0].relative_time_feature_indices)
                        row = values[index]
                        row[:, columns] -= row[0:1, columns]
            analysis=tensor(values,analysis_input_dtype,financial_field='order payload' if protected_features else None)
            if analysis.ndim==2:analysis=analysis.unsqueeze(0)
            if mixed:
                if analysis.ndim != 3 or analysis.shape[:2] != prices.shape[:2] or analysis.shape[2] != strategy.feature_count:
                    raise ValueError('Mixed analysis arrays must match [symbols,bars,max registered feature count] in symbol order')
                if 'kline' in paths:
                    raw = tensor(load(paths['kline']))
                    if raw.ndim == 2:raw=raw.unsqueeze(0)
                    if raw.ndim != 3 or raw.shape[:2] != prices.shape[:2]:
                        raise ValueError('Mixed kline arrays must match the symbol and bar order of prices')
                    raw_by_symbol = {symbol:raw[index] for index,symbol in enumerate(data['symbols'])
                                     if specifications[symbol].input_kind=='kline_window'}
    if not mixed and spec.input_kind=='kline_window':
        from .gpu_market import build_sma_analysis
        builder = build_sma_analysis(raw, prices, job['configs'], list(data['symbols']), _available_gpu_bytes(job,'analysis',device),
                                     execution_scope=job.get('_executionScope'),analysis_precision=groups.analysis,input_spec=spec)
    elif mixed and raw_by_symbol:
        from .gpu_market_mixed import build_local_sma
        builder = build_local_sma(job, prices, analysis, raw_by_symbol)
        analysis = None
    if prices.ndim!=3 or prices.shape[0]!=len(job['configs']):
        raise ValueError('prices symbol count does not match symbol settings')
    return prices,analysis,builder,strategy


class GPUJobs:
    """One nonblocking job per console, cooperatively stopped between batches."""
    def __init__(self):
        self._lock=threading.Lock();self._stop=threading.Event()
        self._thread=None;self._state={'status':'IDLE'};self._result=None

    def status(self):
        with self._lock:return dict(self._state)

    def result(self):
        with self._lock:
            return self._result if self._result is not None else self.status_unlocked()

    def status_unlocked(self):
        return dict(self._state)

    def start(self,job):
        if job['kind'] != 'simulation':
            raise ValueError('Use OptimizationJobs for optimization jobs.')
        from ..simulation.gpu.precision import resolve_precision
        bits = resolve_precision('simulation', job['input'].get('precision', 32))
        groups=_job_precision_groups(job['input'],'simulation',announce=True)
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise ValueError('A GPU job is already active; use status or stop')
            self._stop.clear();self._result=None
            self._state={'status':'RUNNING','kind':job['kind'],'jobCode':job['input'].get('jobCode','gpu_job'),
                         'precision':bits,'precisionMode':'FP'+str(bits),**groups.metadata()}
            self._thread=threading.Thread(target=self._run,args=(job,),name='research-gpu-job',daemon=False)
            self._thread.start()

    def stop(self):
        self._stop.set()
        with self._lock:
            if self._state['status']=='RUNNING':self._state['status']='STOPPING'
        return self.status()

    def close(self):
        self.stop()
        thread=self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join()

    def _run(self,job):
        builder = None
        try:
            import torch
            from ..simulation.gpu.engine import GPUSimulator,STAT_FIELDS
            from ..optimization.parameter_optimizer import OptimizationCancelled
            data=job['input']
            bits=_require_job_precision(job, 'simulation')
            groups=job['_precisionGroups']
            prices,analysis,builder,strategy=_load_arrays(job, should_stop = self._stop.is_set)
            if self._stop.is_set():raise OptimizationCancelled()
            initial=data.get('initialBalance',1000.)
            if job['kind']=='simulation':
                if builder is not None:
                    fixed=data.get('analysisParameters',{})
                    analysis=builder({symbol:fixed for symbol in data['symbols']})
                result=GPUSimulator().evaluate(prices,analysis,data['parameters'],job['configs'],
                    initial_balance=initial,strategy=strategy, depth=job.get('_depth'),
                    consider_slippage=data.get('considerSlippage', False), timestamps=job.get('_timestamps'),
                    **({'partial_limit_fills': True, 'liquidity': job.get('_liquidity')} if data.get('partialLimitFills') else {}),
                    precision=bits, operation='simulation',engine_precision=groups.engine,
                    analysis_precision=groups.analysis,strategy_parameter_precision=groups.strategy_parameter,inference_precision=groups.inference)
                torch.cuda.synchronize()
                rows=result.stats.detach().cpu().tolist()
                output={'metrics':list(STAT_FIELDS),'candidates':rows,'precision':bits,'precisionMode':'FP'+str(bits),
                        **groups.metadata()}
            with self._lock:
                self._result=output;self._state['status']='STOPPED' if self._stop.is_set() else 'COMPLETED'
        except Exception as error:
            with self._lock:
                if type(error).__name__=='OptimizationCancelled':self._state['status']='STOPPED'
                else:
                    message=str(error)
                    if isinstance(error,torch.cuda.OutOfMemoryError):
                        message += ' GPU memory is insufficient. Adjust gpuWorkload batch sizes or optimizer.batch_size and run the job again; settings were not reduced automatically.'
                    self._state.update(status='ERROR',error=message,errorType=type(error).__name__)
        finally:
            if builder is not None and callable(getattr(builder, 'close', None)):
                builder.close()
            job.pop('_depth', None)
            job.pop('_liquidity', None)
            job.pop('_timestamps', None)
            job.pop('_strategy', None)
            job.pop('_strategySpec', None)
            job.pop('_strategySpecs', None)
            job.pop('_marketStream', None)


class OptimizationJobs:
    """Optimization queue separate from simulation and neural network training."""
    def __init__(self, project):
        from ..optimization.jobs import OptimizationJobManager
        from ..optimization.execution_scope import ExecutionScope
        self.manager = OptimizationJobManager()
        self.project = project
        self._executionScope = ExecutionScope()
        self._precisions = {}
        self._precisionGroups = {}

    @property
    def store(self):
        from ..optimization.results import OptimizationResultStore
        return OptimizationResultStore(self.project)

    def start(self, job):
        import uuid
        from ..simulation.gpu.precision import resolve_precision
        bits = resolve_precision('optimization', job['input'].get('precision', 32))
        groups=_job_precision_groups(job['input'],'optimization',announce=True)
        code = job['input'].get('jobCode') or ('opt_' + uuid.uuid4().hex)
        if self.store.exists(code):
            raise ValueError('Optimization result code already exists.')
        def run(**callbacks):
            import torch
            try:
                return self._run(job, code, **callbacks)
            except torch.cuda.OutOfMemoryError as error:
                raise RuntimeError('GPU memory is insufficient. Adjust optimizer.batch_size or gpuWorkload '
                                   'batch sizes and run the job again; settings were not reduced automatically.') from error
            finally:
                job.pop('_depth', None)
                job.pop('_liquidity', None)
                job.pop('_timestamps', None)
                job.pop('_strategy', None)
                job.pop('_strategySpec', None)
                job.pop('_strategySpecs', None)
                job.pop('_marketStream', None)
                job.pop('_executionScope', None)
        self.manager.submit(code, run)
        self._precisions[code] = bits
        self._precisionGroups[code] = groups.metadata()
        return code

    def status(self, code = None):
        result = self.manager.status(code)
        bits = self._precisions.get(result['code'])
        if bits is not None:
            result.update(precision=bits,precisionMode='FP'+str(bits))
            result.update(self._precisionGroups.get(result['code'],{}))
        return result

    def list(self):
        return {'jobs': [self.status(job['code']) for job in self.manager.list()], 'saved': self.store.list()}

    def queue(self):
        with self.manager._condition:
            return [self.status(code) for code in self.manager._queue]

    def result(self, code = None):
        if code is not None and self.store.exists(code):
            return self.store.read(code)
        return self.manager.result(code)

    def pause(self, code = None):
        self.manager.pause(code)
        return self.status(code)

    def resume(self, code = None):
        self.manager.resume(code)
        return self.status(code)

    def cancel(self, code = None):
        self.manager.cancel(code)
        return self.status(code)

    def close(self):
        self.manager.shutdown()

    def _run(self, job, code, *, should_stop, progress):
        import datetime
        import time
        import torch
        from ..optimization.parameter_optimizer import (ParameterSpec, ParameterSpace, SimulationObjective,
            ParameterOptimizer, OptimizerConfig, ScoreConfig, OptimizationCancelled)
        bits = _require_job_precision(job, 'optimization')
        groups=job['_precisionGroups']
        if should_stop():
            raise OptimizationCancelled()
        begin = time.time()
        job['_executionScope'] = self._executionScope
        prices, analysis, builder, strategy = _load_arrays(job, should_stop = should_stop)
        data = job['input']
        mixed = isinstance(data['strategy'], dict)
        specifications = job['_strategySpecs']
        names = ({symbol: spec.parameter_names for symbol, spec in specifications.items()} if mixed else
                 next(iter(specifications.values())).parameter_names)
        space = ParameterSpace([ParameterSpec(**entry) for entry in data['parameterSpecs']], list(data['symbols']),
            **({'strategy_parameters': names} if mixed else {}))
        from ..simulation.gpu.precision import resolve_workload
        workload=resolve_workload(data.get('gpuWorkload'))
        stream = job.get('_marketStream')
        device = prices.device if prices is not None else stream.device
        def plan_update(plan):
            free=_available_gpu_bytes(job,'evaluation',device)
            if plan.estimated_gpu_additional_bytes > free:
                raise MemoryError('Planned GPU evaluation requires '+str(plan.estimated_gpu_additional_bytes)+
                                  ' additional bytes; current free CUDA memory is '+str(free))
        objective = SimulationObjective(space, prices, job['configs'], strategy_parameters = names,
            analysis = analysis, analysis_builder = builder, strategy = strategy,
            scoring = ScoreConfig(**data.get('scoring', {})), initial_balance = data.get('initialBalance', 1000.),
            plan_callback = plan_update, record_metrics = True,
            chunk_bars=workload['chunkBars'],
            buffer_count=workload['bufferCount'],
            depth = job.get('_depth'), consider_slippage = data.get('considerSlippage', False),
            partial_limit_fills = data.get('partialLimitFills', False), liquidity = job.get('_liquidity'),
            timestamps = job.get('_timestamps'), precision = bits, execution_scope=self._executionScope,
            engine_precision=groups.engine,analysis_precision=groups.analysis,strategy_parameter_precision=groups.strategy_parameter,inference_precision=groups.inference,
            **({'market_stream': stream} if stream is not None else {}))
        if builder is not None and callable(getattr(builder, 'close', None)):
            builder.memory_check = lambda: plan_update(objective.last_plan)
        try:
            result = ParameterOptimizer(space, objective, OptimizerConfig(**data.get('optimizer', {})),
                device = device, precision = groups.analysis).run(should_stop = should_stop, progress = progress)
        finally:
            if builder is not None and callable(getattr(builder, 'close', None)):
                builder.close()
        if should_stop():
            raise OptimizationCancelled()
        # Each saved target retains its independently configured symbol settings.
        targets = {}
        for index, (symbol, symbolConfig) in enumerate(data['symbols'].items()):
            config = job['configs'][index]
            selectedSpec = specifications[symbol]
            selectedName = data['strategy'][symbol] if mixed else data['strategy']
            selectedNames = selectedSpec.parameter_names
            tefFunction = selectedSpec.tef_function_type
            settings = {'leverage': config.leverage, 'isolated': config.isolated,
                'orderType': config.order_type, 'orderOffset': config.order_offset,
                'pslReentry': config.post_stop_loss_reentry,
                'strategyType': selectedName, 'direction': getattr(config, 'direction', 'BOTH')}
            settings['strategyInputKind'] = selectedSpec.input_kind
            if mixed:
                settings['strategySelection'] = dict(data['strategy'])
            settings.update(parameterSpecs = data['parameterSpecs'], optimizer = data.get('optimizer', {}),
                scoring = data.get('scoring', {}), initialBalance = data.get('initialBalance', 1000.),
                symbols = data['symbols'], data = data['data'])
            settings['considerSlippage'] = data.get('considerSlippage', False)
            if data.get('partialLimitFills'):
                settings['partialLimitFills'] = True
            settings['precision'] = bits
            settings.update(groups.metadata())
            if tefFunction is not None:
                settings.pop('strategyType')
                settings['exitFunctionType'] = tefFunction
            records = []
            for record in result.records:
                strategyParams = {**record['tradeParams'].get('shared', {}), **record['tradeParams'].get(symbol, {})}
                strategyParams = {name: strategyParams[name] for name in selectedNames}
                analysisParams = {**record['modelParams'].get('shared', {}), **record['modelParams'].get(symbol, {})}
                combinedParams = (builder.resolve_combined_settings({symbol: analysisParams})[symbol]
                    if builder is not None and callable(getattr(builder, 'resolve_combined_settings', None)) else {})
                if builder is not None and callable(getattr(builder, 'resolve_settings', None)):
                    analysisParams = builder.resolve_settings({symbol: analysisParams})[symbol]
                records.append({**record,
                    'tradeParams': [config.fsl_immediate, config.fsl_close],
                    'modelParams': {'strategy': strategyParams, 'analysis': analysisParams}})
                if tefFunction is not None:
                    records[-1]['modelParams'] = [strategyParams[name] for name in selectedNames]
                    if analysisParams:
                        records[-1]['modelParams'] = {'strategy': records[-1]['modelParams'], 'analysis': analysisParams}
                    settings['analysisParameters'] = analysisParams
                else:
                    settings['analysisParameters'] = analysisParams
                if combinedParams:
                    if isinstance(records[-1]['modelParams'], list):
                        records[-1]['modelParams'] = {'strategy':records[-1]['modelParams'], 'analysis':analysisParams}
                    records[-1]['modelParams']['combined'] = combinedParams
                    settings['combinedParameters'] = combinedParams
            descriptor = {}
            if 'exports' in job['paths']:
                descriptor = read_json(job['paths']['exports'][index][1])
            targets[str(index)] = {'config': settings, 'genTime_ns': descriptor.get('genTime_ns'),
                'simulationCode': descriptor.get('simulationCode'), 'positionSymbol': symbol,
                'bestResult': records[-1], 'records': records}
        return self.store.save(code, datetime.datetime.fromtimestamp(begin).strftime('%Y/%m/%d %H:%M:%S'), targets)
