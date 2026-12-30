"""Trusted GPU registrations owned by the installed TEF strategy."""
from pathlib import Path

from research.core.simulation.gpu.strategies import CUDAStrategy
from research.core.simulation.gpu.strategy_registry import FeatureSpec, StrategySpec


PATHFINDER_PARAMETERS = ('MST_Deadzone', 'MST_Bias', 'Swap_Ratio_S', 'Swap_Ratio_L',
    'Acc_Threshold_S', 'Acc_Threshold_L', 'TP_Threshold_S', 'TP_Threshold_L',
    'Impulse_Span_S', 'Impulse_Span_L', 'Acc_Step_S', 'Acc_Step_L', 'TP_Step_S', 'TP_Step_L',
    'Acc_MSTGain_S', 'Acc_MSTGain_L', 'TP_MSTGain_S', 'TP_MSTGain_L', 'Consec_Gain_S',
    'Consec_Gain_L', 'Price_Gain_S', 'Price_Gain_L', 'Loss_Threshold_S', 'Loss_Threshold_L')


def pathfinder_strategy(project_path):
    # The private implementation remains an external, local-only source file.
    path = Path(project_path) / 'sys/data/common/trading_strategies/tef/functions/pathfinder_gpu.cuh'
    source = path.read_text(encoding='utf-8') + r'''
__device__ void strategy_step_tracked(const real* prices,const real* analysis,const real* parameters,
 real* state,int symbol,int t,int bars,int features,real* direction,real* target,real* tracker) {
 strategy_step(prices,analysis,parameters,state,symbol,t,bars,features,direction,target);
 const real* a=analysis+((long long)symbol*bars+t)*features;
 if(!isnan(a[2])&&state[4]>(real).5&&state[6]>(real).5){
  real biased=state[3]+parameters[1];
  tracker[0]=biased>parameters[0]?1:(biased < -parameters[0]?-1:0);
 }
}
'''
    return CUDAStrategy('PATHFINDER', source, 24, 5, 16, independent_targets=True,
        fp16_parameter_indices=tuple(range(24)), strategy_parameter_indices=tuple(range(24)),
        continuation_safe=True, target_tracker_callback='strategy_step_tracked')


def decode_tracker(state, metadata, timestamp):
    if len(state) < 16 or metadata is None:
        raise ValueError('PATHFINDER reporting requires model and MODE snapshots.')
    return {'teff_model': {'tefVal_prev': state[0],
        'tefDir_prev': 'LONG' if state[1] > 0 else 'SHORT',
        'MODE': int(metadata[0]), 'LASTDIR': int(state[2]),
        'MST_last': state[3] if state[4] else None,
        'STS_last': state[5] if state[6] else None,
        'AVGENTRY': state[14] if state[14] else None,
        'CYC_ACTIVE': bool(state[7]), 'CYC_SIDE': int(state[8]),
        'CYC_PEAK': state[9], 'CYC_BASE': state[10], 'CYC_MAX': state[11],
        'NBUY': int(state[12]), 'NSELL': int(state[13])}}


GPU_STRATEGIES = (StrategySpec('PATHFINDER', pathfinder_strategy, PATHFINDER_PARAMETERS,
    (FeatureSpec('closed_1h', 5, 'closed', 0), FeatureSpec('closed_1m', 0, 'closed', 0),
     FeatureSpec('close', 0, 'kline', 5), FeatureSpec('MST', 5, 'indicator', 'MST', 'MST'),
     FeatureSpec('STS', 0, 'indicator', 'S', 'STS')), tef_function_type='PATHFINDER',
     export_columns=('CLOSED_5','CLOSED_0','KLINE_CLOSEPRICE','5_MST_0_MST','0_STS_S')),)
GPU_TRACKER_DECODERS = {'PATHFINDER': decode_tracker}
TEF_NAMES = ('MMACDDEFAULT', 'SPDDEFAULT', 'BSCALPHA', 'BSCBETA', 'BSCDELTA', 'CGALPHA')


def register_gpu(registry, project_path):
    from research.core.simulation.gpu.tef import register_tefs
    register_tefs(registry, project_path, TEF_NAMES)
