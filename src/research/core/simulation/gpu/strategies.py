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


# AccountSnapshot is read-only and scoped to the current symbol. Wallet values
# are shared across every symbol in the candidate. Intents expire each bar.
INTENT_CONTRACT = '''
struct AccountSnapshot {
 real quantity, entry_price, isolated_wallet, allocated_balance;
 real cross_wallet, wallet_balance, available_balance, current_price, leverage;
 real stop_side;
};
struct OrderIntent {
 int action; // 0 HOLD, 1 ENTER explicit quantity, 2 CLEAR full position
 int direction; // ENTER: +1 BUY, -1 SELL
 real quantity;
 int order_type; // 0 MARKET, 1 LIMIT
 real price; // LIMIT requires a positive price; MARKET uses decision close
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
''', 1, 2, 1)


def momentum_strategy():
    """Public example_momentum decision port for one-bar MARKET requests.

    Parameters are [threshold, quantity]; analysis is [relative OPENTIME]. Its baseline,
    duplicate timestamp handling, entry/hold/opposite-clear rules follow the
    existing Python example. This example does not implement resting orders.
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
  order->action=1;order->direction=change>=p[0]?1:-1;order->quantity=p[1];
 }
}''',2,1,2,contract='intent')


def pathfinder_strategy(project_path):
    """Load the local private implementation, never copy it into tracked source.

    Features: closed_1h, closed_1m, close, MST, STS.
    Parameters: the 24 entries of local PATHFINDER's DESCRIPTOR, in that order.
    """
    path = Path(project_path) / 'sys/data/common/trading_strategies/tef/functions/pathfinder_gpu.cuh'
    return CUDAStrategy('PATHFINDER', path.read_text(encoding = 'utf-8'), 24, 5, 16,
                        independent_targets=True)
