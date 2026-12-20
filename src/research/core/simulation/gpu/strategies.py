"""CUDA strategy contracts; private strategy source stays in user data."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen = True)
class CUDAStrategy:
    name: str
    source: str
    parameter_count: int
    feature_count: int
    state_size: int
    contract: str = 'target'
    # Explicit promise: targets depend only on this symbol's inputs, strategy
    # state and previous direction/target, with no account/global side effects.
    independent_targets: bool = False
    # Maximum handlers emitted per decision for the persistent orders ABI.
    max_handlers: int = 4
    # Legacy descriptor fields retained for installed trusted registrations;
    # arithmetic always uses source with the engine dtype.
    fp16_source: object = None
    fp16_parameter_indices: tuple = ()
    fp16_positive_parameters: tuple = ()
    # Empty for the unchanged homogeneous ABI. Mixed simulations retain each
    # actual trusted descriptor in the original market/position order.
    symbol_strategies: tuple = ()
    # Trusted opt-in: current input row plus saved state is sufficient after a
    # chunk boundary; no local-t initialization or preceding-array access.
    continuation_safe: bool = False
    # Engine-precision amount/price/time slots. Callbacks read their compact row
    # through AccountSnapshot; nonfinancial parameters/features keep their dtype.
    strategy_parameter_indices: tuple = ()
    integer_parameter_indices: tuple = ()
    protected_parameter_indices: tuple = ()
    protected_feature_indices: tuple = ()


# AccountSnapshot is read-only and scoped to the current symbol. Wallet values
# are shared across every symbol in the candidate. Intents expire each bar.
INTENT_CONTRACT = '''
#ifndef THETA_ENGINE_REAL_DEFINED
typedef real engine_real;
#endif
struct AccountSnapshot {
 engine_real quantity, entry_price, isolated_wallet, allocated_balance;
 engine_real cross_wallet, wallet_balance, available_balance, current_price, leverage;
 engine_real stop_side;
 // Persistent-orders ABI only; zero for the original intent ABI.
 engine_real pending_action, pending_direction, pending_quantity, pending_price;
 engine_real pending_order_type;
 long long timestamp;
 const engine_real* financial_parameters;
 const engine_real* financial_analysis;
};
struct OrderIntent {
 int action; // 0 HOLD, 1 ENTRY, 2 CLEAR, 3 EXIT, 4 CANCEL
 int direction; // ENTER: +1 BUY, -1 SELL
 engine_real quantity;
 int order_type; // 0 MARKET, 1 LIMIT
 engine_real price; // LIMIT: <=0 selects configured offset; MARKET uses decision close
 int size_type; // 0 QUANTITY, 1 AMOUNT, 2 POSITION_RATIO, 3 TARGET_EXPOSURE
 long long expiration; // absolute epoch seconds; 0 means no handler expiration
 int reduce_only;
};
'''


def target_strategy():
    """Shared analysis columns are direction (-1/1) and target exposure (0..1)."""
    return CUDAStrategy('target', '''
__device__ void strategy_step(const real* prices, const real* analysis,
    const real* p, real* state, int symbol, int t, int bars, int features,
    real* direction, real* target) {
    const real* a = analysis + ((long long)symbol*bars+t)*features;
    *direction = a[0]; *target = fmin((real)1, fmax((real)0, a[1]*p[0]));
}
''', 1, 2, 1, fp16_parameter_indices=(0,), strategy_parameter_indices=(0,), continuation_safe=True)


def momentum_strategy():
    """Public example_momentum decision port with inherited order settings.

    Parameters are [threshold, quantity]; analysis is [relative OPENTIME]. Its baseline,
    duplicate timestamp handling, entry/hold/opposite-clear rules follow the
    existing Python example. The engine retains LIMIT/ADAPTIVE requests as
    pending orders when those order settings are selected.
    """
    return CUDAStrategy('example_momentum','''
__device__ void strategy_intent(const real* prices,const real* analysis,const real* p,
 real* state,int symbol,int t,int bars,int features,const AccountSnapshot* account,OrderIntent* order) {
 real timestamp=analysis[((long long)symbol*bars+t)*features];
 real close=prices[((long long)symbol*bars+t)*4+3];
 if(state[0]==0) {state[0]=close;state[1]=timestamp;return;}
 if(timestamp<=state[1]) return;
 real change=close/state[0]-(real)1;
 state[0]=close;state[1]=timestamp;
 if(account->quantity!=0) {
  if((account->quantity>0&&change<=-p[0])||(account->quantity<0&&change>=p[0])) order->action=2;
  return;
 }
 if(change>=p[0] || change<=-p[0]) {
  order->action=1;order->direction=change>=p[0]?1:-1;
  order->quantity=account->financial_parameters?account->financial_parameters[0]:(engine_real)p[1];
 }
}''',2,1,2,contract='intent',
        fp16_parameter_indices=(0,),strategy_parameter_indices=(0,),fp16_positive_parameters=(0,),continuation_safe=True,protected_parameter_indices=(1,))


def pathfinder_strategy(project_path):
    """Load the local private implementation, never copy it into tracked source.

    Features: closed_1h, closed_1m, close, MST, STS.
    Parameters: the 24 entries of local PATHFINDER's DESCRIPTOR, in that order.
    """
    path = Path(project_path) / 'sys/data/common/trading_strategies/tef/functions/pathfinder_gpu.cuh'
    return CUDAStrategy('PATHFINDER', path.read_text(encoding = 'utf-8'), 24, 5, 16,
                        independent_targets=True,
                        fp16_parameter_indices=tuple(range(24)),strategy_parameter_indices=tuple(range(24)),continuation_safe=True)


def order_batch_strategy(max_handlers=4):
    """Executable example of the persistent-orders CUDA ABI.

    Each bar's features contain ``max_handlers`` contiguous records of eight
    numbers: action, direction, size_value, order_type, price, size_type,
    expiry_after_seconds, reduce_only. Action zero ends this decision's batch.
    This example adds expiry_after_seconds to the exact int64 account timestamp;
    zero means none. The emitted ABI expiration is an absolute int64 timestamp. The single numeric parameter is reserved and does not affect orders.

    A locally registered StrategySpec can return this CUDAStrategy from its
    trusted factory, with parameter_names=('reserved',) and matching FeatureSpec
    columns. Normal simulation and optimization both resolve the same registry.
    The account snapshot exposes pending_action/direction/quantity/price/type so
    a custom strategy can emit cancellation and replacement batches explicitly.
    """
    if type(max_handlers) is not int or not 1 <= max_handlers <= 32:
        raise ValueError('max_handlers must be between 1 and 32')
    return CUDAStrategy('order_batch', r'''
__device__ void strategy_orders(const real* prices,const real* analysis,const real* parameters,
    real* state,int symbol,int t,int bars,int features,const AccountSnapshot* account,
    OrderIntent* handlers,int* count) {
    const real* row=analysis+((long long)symbol*bars+t)*features;
    *count=0;
    for(int k=0;k<MAX_HANDLERS;k++) {
        const real* input=row+k*8;
        if(input[0]==0) break;
        OrderIntent* output=handlers+k;
        output->action=(int)input[0];output->direction=(int)input[1];
        const engine_real* financial=account->financial_analysis?account->financial_analysis+k*3:0;
        output->quantity=financial?financial[0]:(engine_real)input[2];output->order_type=(int)input[3];
        output->price=financial?financial[1]:(engine_real)input[4];
        output->size_type=(int)input[5];
        engine_real expiry=financial?financial[2]:(engine_real)input[6];
        output->expiration=expiry==0?0:account->timestamp+(long long)expiry;
        output->reduce_only=(int)input[7];
        (*count)++;
    }
}
''',1,max_handlers*8,1,contract='orders',max_handlers=max_handlers,continuation_safe=True,
    protected_feature_indices=tuple(slot*8+column for slot in range(max_handlers) for column in (2,4,6)))
