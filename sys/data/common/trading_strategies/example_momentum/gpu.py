"""Trusted CUDA metadata for the public momentum example."""
from research.core.simulation.gpu.strategy_registry import FeatureSpec, StrategySpec
from research.core.simulation.gpu.strategies import CUDAStrategy
import math
from pathlib import Path

STRATEGY_NAME = Path(__file__).parent.name


def momentum_strategy():
    """Public example_momentum decision port with inherited order settings.

    Parameters are [threshold, quantity]; analysis is [relative OPENTIME]. Its baseline,
    duplicate timestamp handling, entry/hold/opposite-clear rules follow the
    existing Python example. The engine retains LIMIT/ADAPTIVE requests as
    pending orders when those order settings are selected.
    """
    return CUDAStrategy(STRATEGY_NAME,'''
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
 }
__device__ void strategy_intent_tracked(const real* prices,const real* analysis,const real* p,
 real* state,int symbol,int t,int bars,int features,const AccountSnapshot* account,OrderIntent* order,real* tv,int pending_tracking) {
 real previous_close=state[0],previous_timestamp=state[1];
 strategy_intent(prices,analysis,p,state,symbol,t,bars,features,account,order);
 tv[0]=(real)nan("");tv[1]=0;tv[2]=0;
 real stamp=analysis[((long long)symbol*bars+t)*features];
 if(previous_close!=0){if(stamp<=previous_timestamp)tv[1]=1;else{
 tv[0]=(real)account->current_price/previous_close-(real)1;tv[1]=2;
 int action=order->action;
 if(pending_tracking==THETA_TRACKER_ENTRY_REPRESENTATIVE&&(account->pending_action!=0||action!=1))action=0;
 if(pending_tracking==THETA_TRACKER_PENDING_ORDERS&&account->pending_action!=0)tv[1]=3;
 else if(account->quantity!=0){tv[1]=action==2?4:5;if(action==2)tv[2]=2;}
 else if(action==1){tv[1]=order->direction>0?6:7;tv[2]=order->direction;}}}
}
''',2,1,2,contract='intent',
        fp16_parameter_indices=(0,),strategy_parameter_indices=(0,),fp16_positive_parameters=(0,),continuation_safe=True,protected_parameter_indices=(1,), positive_parameter_indices=(0,1),
        relative_time_feature_indices=(0,),intent_tracker_callback='strategy_intent_tracked',representative_intent_actions=(1,2))


def build(project_path):
    return momentum_strategy()


GPU_STRATEGY = StrategySpec(STRATEGY_NAME, build, ('threshold', 'quantity'),
    (FeatureSpec('timestamp', 0, 'timestamp', 0, closed = False),))


def decode_tracker(state, metadata, timestamp):
    if len(state) < 2 or metadata is None:
        raise ValueError('Momentum reporting requires decision tracker snapshots.')
    reasons = ('baseline', 'duplicate_or_out_of_order_minute', 'below_threshold', 'open_order_pending',
               'opposite_threshold', 'position_held', 'positive_threshold', 'negative_threshold')
    return {'strategyState': {STRATEGY_NAME: {'previousClose': state[0],
        'previousTimestamp': float(timestamp), 'lastDecisionTimestamp': float(timestamp),
        'lastChange': None if math.isnan(metadata[0]) else metadata[0],
        'lastSignal': {0: None, 1: 'LONG', -1: 'SHORT', 2: 'CLEAR'}[int(metadata[2])],
        'lastReason': reasons[int(metadata[1])]}}}


GPU_TRACKER_DECODER = decode_tracker
