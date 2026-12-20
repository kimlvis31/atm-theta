"""Candidate-parallel, shared-wallet CUDA research simulation.

No live services or CPU simulator state are accessed. Each thread evaluates one
candidate through time. Only market/analysis inputs scale with history length.
"""
import ctypes
from dataclasses import dataclass, field, replace
import math
from pathlib import Path

import torch

from .runtime import compile_kernel
from .strategies import target_strategy, INTENT_CONTRACT


STAT_FIELDS = ('wallet_balance', 'margin_balance', 'trade_count', 'trade_volume',
               'first_trade_index', 'log_intercept', 'log_growth', 'log_volatility',
               'maximum_drawdown', 'liquidation_count')
POSITION_FIELDS = ('quantity', 'entry_price', 'isolated_wallet', 'allocated_balance',
                   'stop_side', 'stop_hold', 'direction', 'target')


_VALIDATION_SOURCE = '''
#ifndef THETA_POSITIVE_PARAMETER
#define THETA_POSITIVE_PARAMETER(column,row) positive_parameters
#endif
extern "C" __global__ void validate_inputs(const price_type* prices,const parameter_type* parameters,
 int* errors,long long rows,long long values,int positive_parameters,
 int parameter_columns,int parameter_stride) {
 long long total=rows>values?rows:values;
 for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;i<total;
     i+=(long long)gridDim.x*blockDim.x) {
  int flags=0;
  if(i<rows) {
   price_type o=prices[i*4],h=prices[i*4+1],l=prices[i*4+2],c=prices[i*4+3];
   if(!isfinite(o)||!isfinite(h)||!isfinite(l)||!isfinite(c)||o<=0||h<=0||l<=0||c<=0) flags|=1;
   if(!(h>=o&&h>=c&&l<=o&&l<=c)) flags|=2;
  }
  if(i<values) {
   int column=(int)(i%parameter_columns);
   long long row=i/parameter_columns;
   long long offset=parameter_stride==parameter_columns?i:
       (i/parameter_columns)*parameter_stride+i%parameter_columns;
   parameter_type p=parameters[offset];
   if(!isfinite(p)) flags|=4;
   if(THETA_POSITIVE_PARAMETER(column,row) && !(p>0)) flags|=8;
#if THETA_HALF_VALIDATION
   if(THETA_HALF_COLUMNS(column)||THETA_HALF_POSITIVE(column)) {
    float half_value=theta_half((float)p);
    if(!isfinite(half_value)) flags|=16;
    if(THETA_HALF_POSITIVE(column)&&!(half_value>0)) flags|=32;
   }
#endif
  }
  if(flags) atomicOr(errors,flags);
 }
}
'''


def _validate_data(prices, candidates, precision, positive_parameters,
                   parameter_buffer=None, parameter_stride=None, fp16_parameters=None, fp16_positive=(),
                   symbol_strategies=(), parameter_symbols=1):
    """Validate all input values with one four-byte reduction, no boolean history."""
    flags=torch.zeros((1,),device=prices.device,dtype=torch.int32)
    source='typedef '+('float' if precision==32 else 'double')+' real;\n'
    source+='typedef real price_type;\ntypedef '+('double' if candidates.dtype==torch.float64 else 'float')+' parameter_type;\n'
    def selected_columns(attribute):
        choices=[]
        for index, component in enumerate(symbol_strategies):
            indices = (0,1) if attribute == 'positive' and component.name == 'example_momentum' else (
                () if attribute == 'positive' else getattr(component,attribute))
            columns='||'.join('(c)=='+str(column) for column in indices)
            if columns:
                symbol='1' if parameter_symbols == 1 else '(row)%'+str(parameter_symbols)+'=='+str(index)
                choices.append('('+symbol+')&&('+columns+')')
        return '(' + ('||'.join('('+choice+')' for choice in choices) or '0') + ')'
    if symbol_strategies:
        source+='#define THETA_POSITIVE_PARAMETER(c,row) '+selected_columns('positive')+'\n'
    if fp16_parameters is not None:
        from .precision import strategy_precision_source
        source+=strategy_precision_source(16)+'\n#define THETA_HALF_VALIDATION 1\n'
        source+='#define THETA_HALF_COLUMNS(c) '+(selected_columns('fp16_parameter_indices') if symbol_strategies else
            '('+('||'.join('(c)=='+str(index) for index in fp16_parameters) or '0')+')')+'\n'
        source+='#define THETA_HALF_POSITIVE(c) '+(selected_columns('fp16_positive_parameters') if symbol_strategies else
            '('+('||'.join('(c)=='+str(index) for index in fp16_positive) or '0')+')')+'\n'
    source+=_VALIDATION_SOURCE
    kernel=compile_kernel(source,'validate_inputs',device=prices.device)
    rows=prices.numel()//4;values=candidates.numel()
    columns=candidates.shape[-1]
    if parameter_buffer is None:
        parameter_buffer=candidates
    if parameter_stride is None:
        parameter_stride=columns
    kernel(min(65535,(max(rows,values)+255)//256),256,
           (prices,parameter_buffer,flags,ctypes.c_longlong(rows),ctypes.c_longlong(values),
            ctypes.c_int(positive_parameters),ctypes.c_int(columns),ctypes.c_int(parameter_stride)))
    error=flags.item()
    if error&4:raise ValueError('Candidate parameters must be finite')
    if error&8:raise ValueError('example_momentum threshold and quantity must be positive')
    if error&16:raise ValueError('FP16 strategy parameter overflows the supported half range')
    if error&32:raise ValueError('FP16 positive threshold underflows or is not positive')
    if error&1:raise ValueError('Missing or nonpositive OHLC is not supported')
    if error&2:raise ValueError('Inconsistent OHLC bounds')


@dataclass(frozen = True)
class SymbolConfig:
    leverage: float = 1.0
    isolated: bool = True
    allocation_ratio: float = 1.0
    max_allocation: float = math.inf
    price_precision: int = 2
    quantity_precision: int = 3
    quote_precision: int = 8
    market_fee: float = 0.0005
    limit_fee: float = 0.0002
    order_type: str = 'MARKET'
    order_offset: float = 0.0
    fsl_immediate: float | None = None
    fsl_close: float | None = None
    post_stop_loss_reentry: bool = True
    # (notional lower bound, upper bound, rate, cumulative amount).
    maintenance_tiers: tuple | None = None
    direction: str = 'BOTH'
    symbol: str | None = None
    _default_maintenance_tiers: bool = field(init=False,repr=False,compare=False)

    def __post_init__(self):
        default = self.maintenance_tiers is None
        object.__setattr__(self,'_default_maintenance_tiers',default)
        if self.symbol is not None and (not isinstance(self.symbol,str) or not self.symbol):
            raise ValueError('SymbolConfig symbol must be a nonempty string')
        if default:
            object.__setattr__(self,'maintenance_tiers',_symbol_maintenance_tiers(self.symbol))

    def values(self):
        if self.direction not in ('BOTH', 'LONG', 'SHORT'):
            raise ValueError('Invalid allowed trading direction')
        if self.order_type not in ('MARKET', 'LIMIT', 'ADAPTIVE'):
            raise ValueError('Only MARKET, LIMIT and ADAPTIVE TEF orders are supported')
        numbers = (self.leverage, self.allocation_ratio,
                   self.market_fee, self.limit_fee, self.order_offset)
        if not all(math.isfinite(x) for x in numbers) or self.leverage < 1:
            raise ValueError('Symbol settings must be finite and leverage >= 1')
        if not 0 <= self.allocation_ratio <= 1 or math.isnan(self.max_allocation) or self.max_allocation <= 0:
            raise ValueError('Invalid allocation settings')
        if any(not isinstance(p, int) or not 0 <= p <= 12 for p in
               (self.price_precision, self.quantity_precision, self.quote_precision)):
            raise ValueError('Decimal precision must be an integer from 0 to 12')
        if min(self.market_fee, self.limit_fee, self.order_offset) < 0:
            raise ValueError('Fees and order offset must be nonnegative')
        for stop in (self.fsl_immediate, self.fsl_close):
            if stop is not None and (not math.isfinite(stop) or not 0 <= stop <= 1):
                raise ValueError('Stops must be None or a ratio in [0, 1]')
        return (self.leverage, int(self.isolated), self.allocation_ratio,
                self.max_allocation, 10.0**self.price_precision,
                10.0**self.quantity_precision, 10.0**self.quote_precision,
                self.market_fee, self.limit_fee,
                ('MARKET', 'LIMIT', 'ADAPTIVE').index(self.order_type),
                self.order_offset, -1 if self.fsl_immediate is None else self.fsl_immediate,
                -1 if self.fsl_close is None else self.fsl_close,
                int(self.post_stop_loss_reentry))


def _symbol_maintenance_tiers(symbol):
    """Resolve only Research defaults; explicit tables never enter this helper."""
    if symbol is not None:
        from common.trade_core import margin
        rows=margin._LEVERAGEMARGINTABLE.get(symbol)
        if rows is not None:
            return tuple((row[1],row[2],row[4],row[5]) for row in rows)
        import warnings
        warnings.warn('[Research account] No common maintenance-margin table for '+repr(symbol)+
            '; retaining the legacy default table. Set maintenance_tiers explicitly for another contract.',
            UserWarning,stacklevel=3)
    return ((0.0,1e30,0.005,0.0),)


def resolve_symbol_config(config,symbol=None):
    """Bind a default table once a trusted entry point knows the ordered symbol."""
    if not isinstance(config,SymbolConfig):
        raise TypeError('Account settings must be SymbolConfig instances')
    if symbol is not None and (not isinstance(symbol,str) or not symbol):
        raise ValueError('Account symbol must be a nonempty string')
    if config.symbol is not None and symbol is not None and config.symbol!=symbol:
        raise ValueError('SymbolConfig symbol does not match the ordered market symbol')
    selected=config.symbol if symbol is None else symbol
    if selected is None or config.symbol==selected:
        return config
    return replace(config,symbol=selected,maintenance_tiers=(
        _symbol_maintenance_tiers(selected) if config._default_maintenance_tiers else config.maintenance_tiers))


def event_buffer_bytes(bars, symbols, model_state_size, contract, max_handlers=4, *, account_snapshots=True):
    """Exact bytes for event, shared-model, metadata and per-bar account outputs.

    Includes independent account-history snapshots when requested. Callers
    reserving only required outputs use account_snapshots=False. Report
    aggregation scratch space is owned by the report implementation.
    """
    if contract not in ('intent', 'target', 'orders'):
        raise ValueError('Unknown CUDA strategy contract')
    slots = max_handlers + 2 if contract == 'orders' else (2 if contract == 'intent' else 3)
    return bars * (symbols * (slots * 17 + model_state_size + 3) + 4 +
                   (symbols * 4 + 2 if account_snapshots else 0)) * 8


@dataclass
class GPUContinuation:
    """Opaque account/model checkpoint before the overlapping final decision.

    The next window starts with the preceding window's final bar. Only the
    checkpoint and that one input row are retained, never the preceding window.
    """
    buffer: torch.Tensor
    bar_offset: int
    signature: tuple
    candidates: torch.Tensor
    last_prices: torch.Tensor
    last_analysis: torch.Tensor
    last_depth: torch.Tensor
    last_timestamp: torch.Tensor
    trade_count: torch.Tensor
    last_liquidity: torch.Tensor = None
    financial_parameters: torch.Tensor = None
    last_financial_analysis: torch.Tensor = None


@dataclass
class GPUResult:
    stats: torch.Tensor
    positions: torch.Tensor
    events: torch.Tensor = None
    event_states: torch.Tensor = None
    event_tracker: torch.Tensor = None
    account_history: torch.Tensor = None
    continuation: GPUContinuation = None
    previous_trade_count: torch.Tensor = None

    def fill_events(self):
        """Return actual GPU fills in chronological symbol/phase execution order.

        This performs one device-to-host transfer, never strategy evaluation.
        Timestamp indices address the prepared price window.
        """
        if self.events is None:
            raise ValueError('This evaluation did not record fill events')
        active = self.events[self.events[..., 0] != 0].detach().cpu().tolist()
        previous = 0 if self.previous_trade_count is None else self.previous_trade_count.item()
        if len(active) != int(self.field('trade_count')[0].item() - previous):
            raise ValueError('GPU fill trace count does not match execution statistics')
        for row in active:
            if (not all(math.isfinite(value) for value in row[:10]) or row[0] != 1 or
                    row[4] not in (-1, 1) or row[5] <= 0 or row[6] <= 0 or
                    row[7] not in (0, 1) or row[8] not in (0, 1) or
                    row[9] not in range(6) or
                    row[1] != int(row[1]) or not 0 <= row[1] < self.events.shape[0] or
                    row[2] != int(row[2]) or not 0 <= row[2] < self.events.shape[1] or
                    row[3] not in range(4)):
                raise ValueError('GPU fill trace contains an invalid event')
        return tuple({
            'index': int(row[1]), 'symbol_index': int(row[2]),
            'logic_source': ('ENTRY', 'EXIT', 'CLEAR', 'FSLIMMED', 'FSLCLOSE', 'LIQUIDATION')[int(row[9])],
            'phase': int(row[3]), 'side': 'BUY' if row[4] > 0 else 'SELL',
            'price': row[5], 'quantity': row[6],
            'liquidation': bool(row[7]),
            'order_type': 'LIMIT' if row[8] else 'MARKET',
        } for row in active)

    def field(self, name):
        return self.stats[:, STAT_FIELDS.index(name)]


class GPUSimulator:
    def evaluate(self, prices, analysis, candidates, configs, *, initial_balance = 1000.0,
                 strategy = None, precision = None, consider_slippage = False, trace = None,
                 block_size = None, record_events = False, _allow_pipeline = True, depth = None, timestamps = None, operation = 'simulation',
                 continuation = None, return_continuation = False, _account_snapshot_max_bytes = None,
                 partial_limit_fills = False, liquidity = None, engine_precision = None,
                 analysis_precision = None, inference_precision = None, _candidate_precision_prepared = False,
                 symbol_names = None):
        """Evaluate [C,P] or [C,S,P] candidates against shared [S,T,F] data.

        All symbols share one quote wallet; isolated and CROSS margin may mix.
        Optional depth [S,T,13] supplies twelve ordered notional bins and source.
        Persistent order strategies use absolute int64 timestamps [T]. Missing
        OHLC is rejected; no CPU computation or fallback supplies results.
        Allocation uses CPU's 0.95 base allocatable ratio. Optional FP64 single
        evaluation events retain actual fills for the ordinary simulation ledger.
        Continuation supports event-recorded simulation and unrecorded batched
        optimization, with one independent checkpoint per candidate. A nonfinal
        window requests return_continuation=True and defers its last decision;
        the following window repeats that final input bar exactly once.
        """
        from .precision import (resolve_precision_groups,announce_precision_adjustments,
            require_precision,strategy_precision_source,get_precision)
        from .strategy_precision import require_strategy_precision
        continuing = continuation is not None or return_continuation
        if type(partial_limit_fills) is not bool:
            raise ValueError('partial_limit_fills must be a boolean')
        if _account_snapshot_max_bytes is not None and (type(_account_snapshot_max_bytes) is not int or _account_snapshot_max_bytes < 0):
            raise ValueError('_account_snapshot_max_bytes must be a nonnegative integer or None')
        if type(return_continuation) is not bool:
            raise ValueError('return_continuation must be a boolean')
        if continuing and not ((operation == 'simulation' and record_events) or
                               (operation == 'optimization' and not record_events)):
            raise ValueError('Continuation requires recorded simulation or unrecorded optimization')
        if continuation is not None and not isinstance(continuation, GPUContinuation):
            raise ValueError('continuation must be a GPUContinuation checkpoint')
        bar_offset = 0 if continuation is None else continuation.bar_offset
        if type(bar_offset) is not int or bar_offset < 0:
            raise ValueError('Invalid continuation bar offset')
        legacy=get_precision() if precision is None and engine_precision is None and analysis_precision is None else precision
        groups=resolve_precision_groups(operation,legacy,engine_precision=engine_precision,
            analysis_precision=analysis_precision,inference_precision=inference_precision)
        announce_precision_adjustments(groups)
        strategy_bits,engine_bits=groups.analysis,groups.engine
        precision=groups.engine_carrier
        if engine_bits==16 and not _candidate_precision_prepared:
            raise ValueError('enginePrecision FP16 requires SimulationObjective variable-float candidate metadata; '
                             'prices, quantities, orders, balances and statistics remain FP64')
        if block_size is not None and (type(block_size) is not int or block_size<32 or block_size%32):
            raise ValueError('block_size must be a positive multiple of 32, or None for the default')
        if not isinstance(prices, torch.Tensor) or prices.device.type != 'cuda':
            raise ValueError('prices must be a CUDA tensor; no CPU fallback is performed')
        if prices.ndim != 3 or prices.shape[2] != 4 or prices.shape[1] < 2:
            raise ValueError('prices must have shape [symbols, bars >= 2, OHLC=4]')
        require_precision(operation,engine_bits,device=prices.device)
        require_precision('simulation',64,device=prices.device)
        strategy_bits = require_precision(operation,strategy_bits,device=prices.device)
        symbols, bars, _ = prices.shape
        if continuing and bar_offset+bars > 2147483647:
            raise ValueError('Continuation exceeds CUDA int32 bar index range')
        automatic_block = block_size is None
        if block_size is None:
            block_size=64 if symbols==1 else 128
        if len(configs) != symbols or not configs:
            raise ValueError('One SymbolConfig per symbol is required')
        if symbol_names is not None:
            if (isinstance(symbol_names,(str,bytes)) or len(symbol_names)!=symbols or
                    any(not isinstance(name,str) or not name for name in symbol_names) or
                    len(set(symbol_names))!=symbols):
                raise ValueError('symbol_names must identify every ordered market symbol exactly once')
        configs=tuple(resolve_symbol_config(config,None if symbol_names is None else symbol_names[index])
                      for index,config in enumerate(configs))
        multi_cross = symbols > 1 and any(not c.isolated for c in configs)
        if sum(c.allocation_ratio for c in configs) > 1.0 + 1e-12:
            raise ValueError('Shared-wallet allocation ratios must sum to <= 1')
        if not math.isfinite(initial_balance) or initial_balance <= 0:
            raise ValueError('initial_balance must be positive and finite')
        strategy = strategy or target_strategy()
        if continuing and operation == 'optimization' and getattr(strategy,'continuation_safe',False) is not True:
            raise ValueError('Optimization continuation requires developer-declared continuation_safe strategy callbacks')
        components = getattr(strategy, 'symbol_strategies', ())
        if components and len(components) != symbols:
            raise ValueError('Mixed strategy descriptors must match the ordered symbol count')
        strategy_source = require_strategy_precision(strategy, strategy_bits)
        if strategy.contract == 'intent' and (partial_limit_fills or any(config.order_type != 'MARKET' for config in configs)):
            # Preserve the strategy's calculations and explicit handler type.
            # An unspecified type inherits the per-symbol user configuration.
            order_types = ''.join(f'symbol=={index}?{("MARKET", "LIMIT", "ADAPTIVE").index(config.order_type)}:'
                                  for index, config in enumerate(configs)) + '0'
            strategy_source += '''
__device__ void strategy_orders(const real* prices,const real* analysis,const real* parameters,
 real* state,int symbol,int t,int bars,int features,const AccountSnapshot* account,
 OrderIntent* handlers,int* count) {
 OrderIntent intent={};intent.order_type=-1;
 strategy_intent(prices,analysis,parameters,state,symbol,t,bars,features,account,&intent);
 *count=0;
 if(intent.action==0||(account->pending_action!=0&&intent.action!=4)) return;
 if((intent.action==2||intent.action==3)&&intent.direction==0) intent.direction=account->quantity>0?-1:1;
 if(intent.order_type<0) intent.order_type=THETA_INHERITED_ORDER_TYPE;
 handlers[0]=intent;*count=1;
}
'''.replace('THETA_INHERITED_ORDER_TYPE', '(' + order_types + ')')
            strategy = replace(strategy, contract='orders', max_handlers=1)
        if strategy.contract not in ('target','intent','orders'):
            raise ValueError('CUDA strategy contract must be target, intent or orders')
        if strategy.contract == 'orders' and (type(strategy.max_handlers) is not int or not 1 <= strategy.max_handlers <= 32):
            raise ValueError('Persistent orders require max_handlers between 1 and 32')
        if strategy.state_size < 1 or strategy.parameter_count < 1:
            raise ValueError('Strategy state and parameter counts must be positive')
        dtype = torch.float32 if precision == 32 else torch.float64
        strategy_dtype = torch.float64 if strategy_bits == 64 else torch.float32
        bridge = dtype != strategy_dtype
        device = prices.device
        from .financial_inputs import financial_input_layout,financial_input_bytes,pack_financial_inputs,financial_feature_row
        raw_candidates,raw_analysis = candidates,analysis
        candidate_shape = candidates.shape if isinstance(candidates,torch.Tensor) else torch.as_tensor(candidates,dtype=torch.float64).shape
        if (len(candidate_shape) not in (2,3) or not candidate_shape[0] or
                candidate_shape[-1]!=strategy.parameter_count or len(candidate_shape)==3 and candidate_shape[1]!=symbols):
            raise ValueError('candidates must have shape [C,P] or [C,S,P] matching the strategy')
        analysis_shape = analysis.shape if isinstance(analysis,torch.Tensor) else torch.as_tensor(analysis,dtype=torch.float64).shape
        if tuple(analysis_shape)!=(symbols,bars,strategy.feature_count):
            raise ValueError('analysis shape does not match strategy feature contract')
        parameter_symbols = symbols if len(candidate_shape)==3 else 1
        financial_layout = financial_input_layout(strategy,symbols,parameter_symbols)
        financial_active = bridge and bool(financial_layout['parameter_count'] or financial_layout['feature_count'])
        financial_parameters = financial_analysis = None
        if financial_active:
            required = financial_input_bytes(strategy,symbols,bars,candidate_shape[0],parameter_symbols,continuing=continuing)
            if required>torch.cuda.mem_get_info(device)[0]:
                raise MemoryError('Original financial input buffers exceed available CUDA memory')
            financial_parameters,financial_analysis = pack_financial_inputs(financial_layout,candidates,analysis,device=device)
        def tensor(value):
            return torch.as_tensor(value, dtype = dtype, device = device).contiguous()
        prices=tensor(prices)
        analysis=torch.as_tensor(analysis,dtype=strategy_dtype,device=device).contiguous()
        strategy_prices=prices.to(dtype=strategy_dtype) if bridge else prices
        if bridge and not bool(torch.isfinite(strategy_prices).all()):
            raise ValueError('Prices overflow the selected analysis/strategy precision carrier')
        if partial_limit_fills:
            if (not isinstance(liquidity, torch.Tensor) or liquidity.device != device or
                    liquidity.shape != (symbols, bars, 3) or liquidity.dtype != torch.float64):
                raise ValueError('Partial LIMIT fills require CUDA FP64 liquidity [symbols,bars,3]: volume, taker-buy volume, source')
            liquidity = liquidity.contiguous()
        if consider_slippage:
            if not isinstance(depth, torch.Tensor) or depth.device != device or depth.shape != (symbols, bars, 13):
                raise ValueError('Depth slippage requires CUDA depth [symbols,bars,13] on the price device')
            depth = tensor(depth)
            valid_source = (depth[...,12] >= 0) & (depth[...,12] <= 4) & (depth[...,12] == depth[...,12].trunc())
            usable = (depth[...,12] != 1) & (depth[...,12] != 2)
            valid_bins = torch.isfinite(depth[...,:12]).all(-1) & (depth[...,:12] >= 0).all(-1)
            if not bool((valid_source & (~usable | valid_bins)).all().item()):
                raise ValueError('Depth contains invalid source codes or liquidity bins')

        if strategy.contract == 'orders' or (continuing and timestamps is not None):
            if timestamps is None:
                timestamps = torch.arange(bar_offset, bar_offset+bars, dtype=torch.int64, device=device)
            elif not isinstance(timestamps, torch.Tensor) or timestamps.device != device or timestamps.shape != (bars,) or timestamps.dtype != torch.int64:
                raise ValueError('Order timestamps must be a CUDA int64 [bars] tensor on the price device')
            timestamps = timestamps.contiguous()
            if not bool((timestamps[1:] > timestamps[:-1]).all().item()):
                raise ValueError('Order timestamps must increase strictly')
        candidates=torch.as_tensor(candidates,dtype=strategy_dtype,device=device)
        if financial_active and financial_layout['parameter_count']:
            if isinstance(raw_candidates,torch.Tensor) and candidates.data_ptr()==raw_candidates.data_ptr():
                candidates=candidates.clone()
            # Financial callback slots are supplied through their original FP64
            # sidecar, never the selected-precision parameter array.
            for symbol,indices in enumerate(financial_layout['parameter_indices']):
                if indices:
                    if candidates.ndim==2:candidates[:,list(indices)]=1
                    else:candidates[:,symbol,list(indices)]=1
        if analysis.shape != (symbols, bars, strategy.feature_count):
            raise ValueError('analysis shape does not match strategy feature contract')
        if candidates.ndim == 2:
            parameter_symbols = 1
        elif candidates.ndim == 3 and candidates.shape[1] == symbols:
            parameter_symbols = symbols
        else:
            raise ValueError('candidates must have shape [C,P] or [C,S,P]')
        if candidates.shape[-1] != strategy.parameter_count or not candidates.shape[0]:
            raise ValueError('Candidate parameter count does not match strategy')
        indices = getattr(strategy, 'fp16_parameter_indices', ()) if strategy_bits == 16 else None
        positive = getattr(strategy, 'fp16_positive_parameters', ()) if strategy_bits == 16 else ()
        if indices is not None and any(type(index) is not int or not 0 <= index < strategy.parameter_count for index in (*indices,*positive)):
            raise ValueError('Invalid FP16 strategy parameter metadata')
        if strategy_bits == 16 and any(type(index) is not int or not 0 <= index < component.parameter_count
                for component in components for index in (*component.fp16_parameter_indices,*component.fp16_positive_parameters)):
            raise ValueError('Invalid mixed FP16 strategy parameter metadata')
        parameter_stride=strategy.parameter_count
        if parameter_stride>2147483647:
            raise ValueError('Candidate parameter count exceeds the CUDA int32 index range')
        if (symbols==1 and candidates.ndim==2 and candidates.layout==torch.strided
                and candidates.stride(1)==1 and
                parameter_stride<=candidates.stride(0)<=2147483647):
            parameter_stride=candidates.stride(0)
            # Retain the original storage offset; expose only the span from the
            # first parameter to the last, so the launch sees a contiguous view
            # without materializing a packed candidate copy. Validation below
            # visits logical columns and never examines inter-row padding.
            span=(candidates.shape[0]-1)*parameter_stride+strategy.parameter_count
            parameter_buffer=candidates.as_strided((span,),(1,))
        else:
            candidates=candidates.contiguous()
            parameter_buffer=candidates
        _validate_data(prices,candidates,precision,int(strategy.name=='example_momentum'),
                       parameter_buffer,parameter_stride,fp16_parameters=indices,fp16_positive=positive,
                       symbol_strategies=components,parameter_symbols=parameter_symbols)
        execution_analysis = analysis
        if components and any(component.feature_count != strategy.feature_count for component in components):
            # The callback ABI's features argument is both its declared width
            # and row stride. Preserve both for callbacks that iterate fields;
            # no source rewriting or padded fields enter their calculations.
            from .mixed_strategies import analysis_layout
            head, offsets, width = analysis_layout(components)
            needed = bars * width * analysis.element_size()
            if needed >= int(torch.cuda.mem_get_info(device)[0] * .7):
                raise MemoryError('Mixed strategy execution inputs exceed current CUDA-memory budget')
            execution_analysis = torch.empty((bars * width,), dtype=strategy_dtype, device=device)
            for index, (component, offset) in enumerate(zip(components, offsets)):
                count = bars * component.feature_count
                begin = bars * (head + offset)
                execution_analysis[begin:begin + count].view(bars, component.feature_count).copy_(
                    analysis[index, :, :component.feature_count])
        config_values=[c.values() for c in configs]
        config_tensor = tensor(config_values)
        max_tiers = max(len(c.maintenance_tiers) for c in configs)
        if not max_tiers or any(not c.maintenance_tiers for c in configs):
            raise ValueError('Maintenance tiers must not be empty')
        tiers = []
        for c in configs:
            rows = list(c.maintenance_tiers)
            for lo, hi, rate, amount in rows:
                if not all(math.isfinite(v) for v in (lo,hi,rate,amount)) or not (0 <= lo < hi and 0 <= rate < 1 and amount >= 0):
                    raise ValueError('Invalid maintenance tier')
            tiers.append(rows + [rows[-1]]*(max_tiers-len(rows)))
        tier_tensor = tensor(tiers)
        count = candidates.shape[0]
        split_account_history = False
        if record_events and count != 1:
            raise ValueError('Event recording requires one candidate')
        if record_events:
            free_bytes, _ = torch.cuda.mem_get_info(device)
            event_bytes = event_buffer_bytes(bars, symbols, strategy.state_size, strategy.contract, strategy.max_handlers,
                                             account_snapshots=False)
            if event_bytes > free_bytes * 0.8:
                raise MemoryError('GPU fill event trace exceeds available device memory budget')
            snapshot_bytes = bars * (symbols * 4 + 2) * 8
            snapshot_budget = int(free_bytes * 0.8) - event_bytes
            if _account_snapshot_max_bytes is not None:
                snapshot_budget = min(snapshot_budget, _account_snapshot_max_bytes)
            split_account_history = operation == 'simulation' and snapshot_bytes <= snapshot_budget
        event_slots = strategy.max_handlers + 2 if strategy.contract == 'orders' else (2 if strategy.contract == 'intent' else 3)
        events = torch.zeros((bars, symbols, event_slots, 17), dtype=torch.float64, device=device) if record_events else None
        event_states = torch.empty((bars, symbols, strategy.state_size), dtype=torch.float64, device=device) if record_events else None
        event_tracker = torch.empty((bars, symbols, 3), dtype=torch.float64, device=device) if record_events else None
        account_history = torch.empty((bars, 4), dtype=torch.float64, device=device) if record_events else None
        account_snapshots = torch.empty((bars, symbols * 4 + 2), dtype=torch.float64, device=device) if split_account_history else None
        if trace is not None:
            if (count!=1 or not isinstance(trace,torch.Tensor) or
                    trace.device!=device or trace.dtype!=torch.float64 or
                    trace.shape!=(bars,symbols+2) or not trace.is_contiguous()):
                raise ValueError('trace requires one candidate and contiguous CUDA float64 [bars,symbols+2] on the price device')
        state_size=strategy.state_size+(3 if strategy.contract in ('intent','orders') else 0)
        # OrderIntent occupies at most 64 bytes (FP64 alignment). Only pending
        # accepted orders persist; emitted handler batches are rebuilt per bar.
        continuation_bytes = 512 + symbols * ((8 + state_size + 3) * 8 + 128) if continuing else 0
        continuation_allocation = count * continuation_bytes
        signature = (strategy.name, strategy_source, strategy.contract, strategy.max_handlers,
                     strategy.state_size, strategy.parameter_count, strategy.feature_count,
                     strategy_bits,engine_bits,groups.inference,tuple(config_values),tuple(c.direction for c in configs),
                     tuple(tuple(tuple(row) for row in table) for table in tiers),
                     initial_balance, consider_slippage, tuple(candidates.shape), str(device)) if continuing else None
        if continuing:
            signature += ('account_carrier',precision,financial_layout['parameter_indices'],financial_layout['feature_indices'])
        if continuing and partial_limit_fills:
            signature += ('partial_limit_fills',)
        if continuing and operation == 'optimization':
            signature += ('optimization',)
        if continuing and timestamps is not None:
            signature += ('timestamps',)
        if continuation is not None:
            if continuation.signature != signature:
                raise ValueError('Continuation strategy, precision, candidates or account settings changed')
            if (not isinstance(continuation.buffer,torch.Tensor) or continuation.buffer.device != device
                    or continuation.buffer.dtype != torch.uint8 or continuation.buffer.shape != (continuation_allocation,)
                    or not continuation.buffer.is_contiguous()):
                raise ValueError('Invalid continuation device storage')
            def same(left, right):
                return left.shape == right.shape and bool(((left == right) | (torch.isnan(left) & torch.isnan(right))).all().item())
            if not same(candidates, continuation.candidates):
                raise ValueError('Continuation candidate parameters changed')
            if financial_active:
                if (continuation.financial_parameters is None or continuation.last_financial_analysis is None or
                        not same(financial_parameters,continuation.financial_parameters) or
                        not same(financial_feature_row(financial_layout,financial_analysis,bars,0),continuation.last_financial_analysis)):
                    raise ValueError('Continuation original financial inputs changed')
            if not same(prices[:,0], continuation.last_prices) or not same(analysis[:,0], continuation.last_analysis):
                raise ValueError('Continuation requires the previous final price and analysis bar as overlap')
            if consider_slippage and not same(depth[:,0], continuation.last_depth):
                raise ValueError('Continuation depth overlap changed')
            if partial_limit_fills and (continuation.last_liquidity is None or not same(liquidity[:,0], continuation.last_liquidity)):
                raise ValueError('Continuation liquidity overlap changed')
            if timestamps is not None and (continuation.last_timestamp is None or
                    not torch.equal(timestamps[:1], continuation.last_timestamp)):
                raise ValueError('Continuation timestamp overlap changed')
        continuation_buffer = torch.empty((continuation_allocation,), device=device, dtype=torch.uint8) if return_continuation else None
        compact = 2 <= symbols <= 4 and symbols * state_size <= 64
        pipelined = (_allow_pipeline and not continuing and not record_events and automatic_block and compact and count==1 and strategy.contract=='target'
                     and getattr(strategy,'independent_targets',False))
        if pipelined:
            block_size=32*(symbols+1)
        unit_market = compact and all(config.leverage == 1 and config.isolated and config.order_type == 'MARKET'
                                      and config.fsl_immediate is None and config.fsl_close is None for config in configs)
        target_all_market = strategy.contract == 'target' and all(config.order_type == 'MARKET' for config in configs)
        positions = (torch.empty if symbols==1 or compact else torch.zeros)((count, symbols, 8), device = device, dtype = dtype)
        states = (torch.empty((1,),device=device,dtype=dtype) if symbols==1 or compact else
                  torch.zeros((count, symbols, state_size), device = device, dtype = dtype))
        stats = torch.empty((count, len(STAT_FIELDS)), device = device, dtype = torch.float64)
        specialization=''
        if symbols==1:
            def literal(value):
                value=float(value)
                if math.isinf(value):
                    return '((real)__int_as_float(0x7f800000))'
                return '((real)'+repr(value)+')'
            specialization=('#define THETA_SPECIALIZED 1\n'+
                            f'#define THETA_SAME_STOPS {int(config_values[0][11]==config_values[0][12])}\n')
            specialization+='\n'.join(f'#define THETA_CONFIG_{i} {literal(value)}' for i,value in enumerate(configs[0].values()))+'\n'
            specialization+='#define THETA_TIER_VALUES '+','.join(literal(value) for row in tiers[0] for value in row)+'\n'
        elif compact:
            def multi_literal(value):
                value=float(value)
                if math.isinf(value):
                    return '((real)__int_as_float(0x7f800000))'
                return '((real)'+repr(value)+')'
            # Only validated symbol settings enter the source/cache key. Candidate
            # parameters and history remain runtime inputs, as in the generic path.
            expression='((pointer)[index])'
            for index in reversed(range(14)):
                values=[multi_literal(row[index]) for row in config_values]
                if all(value==values[0] for value in values):
                    expression=f'((index)=={index}?{values[0]}:{expression})'
            specialization=('#define THETA_MULTI_SPECIALIZED 1\n'+
                            '#define THETA_MULTI_CONFIG(pointer,index) '+expression+'\n')
            # target_lot only receives quantity scales from these configurations.
            # Preserve Python's decimal-unit literal rather than taking 1/scale.
            quantities=sorted({c.quantity_precision for c in configs})
            expression=f'((real)1e-{quantities[-1]})'
            for digits in reversed(quantities[:-1]):
                expression=(f'((scale)=={multi_literal(10.0**digits)}?'+
                            f'((real)1e-{digits}):'+expression+')')
            specialization+='#define THETA_MULTI_QUANTITY_UNIT(scale) '+expression+'\n'
            # Leave room in constant memory even for double precision; oversized
            # custom tier tables retain the original global-memory fallback.
            if symbols*max_tiers*4<=4096:
                specialization+='#define THETA_MULTI_TIERS 1\n'
                specialization+='#define THETA_MULTI_TIER_VALUES '+','.join(
                    multi_literal(value) for table in tiers for row in table for value in row)+'\n'
        if bridge:
            from .strategy_bridge import build_strategy_bridge
            strategy_source=build_strategy_bridge(strategy,strategy_source,strategy_bits)
        source = ('typedef ' + ('float' if precision == 32 else 'double') + ' real;\n' +
                  'typedef '+('double' if strategy_bits==64 else 'float')+' strategy_real;\n'+
                  f'#define THETA_ENGINE_PRECISION {engine_bits}\n#define THETA_STRATEGY_TYPED 1\n#define THETA_STRATEGY_BRIDGE {int(bridge)}\n'+
                  f'#define THETA_FINANCIAL_INPUTS {int(financial_active)}\n#define FINANCIAL_PARAMETER_COUNT {financial_layout["parameter_count"]}\n'+
                  '#define FINANCIAL_PARAMETER_OFFSET(s) ('+''.join(f'(s)=={i}?{offset}:' for i,offset in enumerate(financial_layout['parameter_offsets']))+'-1)\n'+
                  '#define FINANCIAL_FEATURE_OFFSET(s) ('+''.join(f'(s)=={i}?{offset}:' for i,offset in enumerate(financial_layout['feature_offsets']))+'0)\n'+
                  '#define FINANCIAL_FEATURE_COUNT(s) ('+''.join(f'(s)=={i}?{width}:' for i,width in enumerate(financial_layout['feature_counts']))+'0)\n'+
                  f'#define FIXED_SYMBOLS {symbols}\n#define FIXED_STATE_SIZE {state_size}\n#define FIXED_TIERS {max_tiers}\n' +
                  f'#define THETA_COMPACT {int(compact)}\n#define THETA_UNIT_MARKET {int(unit_market)}\n' +
                  f'#define THETA_TARGET_ALL_MARKET {int(target_all_market)}\n' +
                  f'#define THETA_PIPELINED {int(pipelined)}\n' +
                  f'#define THETA_SIMULATION_LEDGER {int(record_events and operation == "simulation")}\n' +
                  f'#define THETA_ACCOUNT_HISTORY_SPLIT {int(split_account_history)}\n' +
                  f'#define STRATEGY_INTENT {int(strategy.contract in ("intent","orders"))}\n#define STRATEGY_ORDERS {int(strategy.contract == "orders")}\n#define MAX_HANDLERS {strategy.max_handlers}\n' +
                  '#define THETA_ALLOWED_SIDE(s) (' + ''.join(f'(s)=={i}?{1 if c.direction == "LONG" else -1 if c.direction == "SHORT" else 0}:' for i,c in enumerate(configs)) + '0)\n' +
                  f'#define THETA_MULTI_CROSS {int(multi_cross)}\n#define THETA_SLIPPAGE {int(consider_slippage)}\n#define EVENT_SLOTS {event_slots}\n#define MODEL_STATE_SIZE {strategy.state_size}\n#define TRACE_MOMENTUM {int(strategy.name == "example_momentum")}\n#define TRACE_PATHFINDER {int(strategy.name == "PATHFINDER")}\n' +
                  f'#define THETA_MIXED_STRATEGIES {int(bool(components))}\n' +
                  '#define THETA_TRANSIENT_ORDER(s) (' + ('||'.join('(s)=='+str(index) for index,component in enumerate(components)
                      if strategy.contract == 'orders' and component.contract == 'target') or '0') + ')\n' +
                  '#define THETA_MOMENTUM_SYMBOL(s) (' + ('||'.join('(s)=='+str(index) for index,component in enumerate(components)
                      if component.name == 'example_momentum') or '0') + ')\n' +
                  f'#define WRITE_EVENTS {int(record_events)}\n#define WRITE_TRACE {int(trace is not None)}\n' + specialization +
                  f'#define THETA_PARTIAL_LIMIT {int(partial_limit_fills)}\n' +
                  f'#define THETA_CONTINUATION {int(continuing)}\n#define THETA_CONTINUATION_BYTES {continuation_bytes}\n' +
                  strategy_precision_source(strategy_bits) + INTENT_CONTRACT + strategy_source + '\n' + Path(__file__).with_name('simulation.cu').read_text(encoding = 'utf-8').replace('// THETA_ORDER_HELPERS', Path(__file__).with_name('orders.cuh').read_text(encoding='utf-8')))
        kernel = compile_kernel(source, 'simulate_candidates', device = device)
        if pipelined and block_size>kernel.maxBlock:
            # Automatic optimization must preserve the original default launch
            # when the device/compiler cannot accommodate one warp per role.
            source=source.replace('#define THETA_PIPELINED 1\n','#define THETA_PIPELINED 0\n',1)
            kernel=compile_kernel(source,'simulate_candidates',device=device)
            block_size=128
        if block_size>kernel.maxBlock:
            raise ValueError('block_size exceeds this CUDA kernel maximum of '+str(kernel.maxBlock))
        scalar = ctypes.c_float if precision == 32 else ctypes.c_double
        continuation_arguments = ((continuation.buffer if continuation is not None else stats,
            continuation_buffer if continuation_buffer is not None else stats,
            ctypes.c_int(continuation is not None), ctypes.c_int(return_continuation), ctypes.c_int(bar_offset))
            if continuing else ())
        if partial_limit_fills:
            continuation_arguments += (liquidity,)
        if bridge:
            continuation_arguments += (strategy_prices,)
        if financial_active:
            continuation_arguments += (financial_parameters,financial_analysis)
        account_arguments = (account_snapshots,) if split_account_history else ()
        kernel((count+block_size-1)//block_size, block_size, (prices, execution_analysis, parameter_buffer, config_tensor, tier_tensor,
               positions, states, stats, depth if consider_slippage else stats, timestamps if strategy.contract == 'orders' else stats, trace if trace is not None else stats, events if events is not None else stats,
               event_states if event_states is not None else stats, event_tracker if event_tracker is not None else stats,
               account_history if account_history is not None else stats) + account_arguments + (
               ctypes.c_int(count), ctypes.c_int(symbols), ctypes.c_int(bars),
               ctypes.c_int(strategy.feature_count), ctypes.c_int(parameter_stride),
               ctypes.c_int(parameter_symbols), ctypes.c_int(state_size), ctypes.c_int(max_tiers),
               scalar(initial_balance)) + continuation_arguments)
        if split_account_history:
            account_kernel = compile_kernel(source, 'finish_account_history', device=device)
            start_bar = int(continuation is None)
            account_block = min(128, account_kernel.maxBlock)
            account_kernel((bars - start_bar + account_block - 1) // account_block, account_block,
                (account_snapshots, account_history, prices, config_tensor, tier_tensor,
                 ctypes.c_int(bars), ctypes.c_int(start_bar)))
        if strategy.contract == 'orders' and not bool(torch.isfinite(stats).all().item()):
            raise RuntimeError('CUDA order strategy emitted invalid handler count or nonfinite execution result')
        if pipelined and stats[0, STAT_FIELDS.index('liquidation_count')].item() > 0:
            # Producer targets predate account execution, so a liquidation cannot
            # invalidate already computed future model states in that schedule.
            # Recompute only affected runs with serial GPU strategy/account state.
            return self.evaluate(prices, analysis, candidates, configs,
                initial_balance=initial_balance, strategy=strategy, precision=strategy_bits,
                consider_slippage=consider_slippage, trace=trace, block_size=128,
                record_events=record_events, _allow_pipeline=False, depth=depth, timestamps=timestamps, operation=operation,
                partial_limit_fills=partial_limit_fills, liquidity=liquidity,engine_precision=engine_bits,
                analysis_precision=strategy_bits,inference_precision=groups.inference,
                _candidate_precision_prepared=_candidate_precision_prepared)
        saved = None
        if return_continuation:
            saved = GPUContinuation(continuation_buffer, bar_offset+bars-1, signature,
                candidates.clone(), prices[:,-1].clone(), analysis[:,-1].clone(),
                depth[:,-1].clone() if consider_slippage else None,
                timestamps[-1:].clone() if timestamps is not None else None,
                (stats[0,STAT_FIELDS.index('trade_count')] if count==1 else stats[:,STAT_FIELDS.index('trade_count')]).clone(),
                liquidity[:,-1].clone() if partial_limit_fills else None,
                financial_parameters.clone() if financial_active else None,
                financial_feature_row(financial_layout,financial_analysis,bars,bars-1) if financial_active else None)
        return GPUResult(stats, positions, events, event_states, event_tracker, account_history,
                         saved, continuation.trade_count if continuation is not None else None)
