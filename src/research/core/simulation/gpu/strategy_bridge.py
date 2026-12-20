"""Typed strategy callbacks; engine amounts never pass through half storage."""
from .strategies import INTENT_CONTRACT
from .precision import strategy_precision_source


def build_strategy_bridge(strategy, source, bits):
    """Use FP32 callback arithmetic and state inside an FP64 account kernel.

    State is stored in the account carrier between decisions. Each value is an
    exact widened FP32 value; the original callback only sees its own FP32
    state, prices, features and parameters. Financial snapshot/order fields keep
    their original double values independently of callback arithmetic.
    """
    common='const strategy_real* prices,const strategy_real* analysis,const strategy_real* parameters,real* state,int symbol,int t,int bars,int features'
    arguments='prices,analysis,parameters,local,symbol,t,bars,features'
    load='strategy_real local[MODEL_STATE_SIZE];for(int k=0;k<MODEL_STATE_SIZE;k++)local[k]=(strategy_real)state[k];'
    save='for(int k=0;k<MODEL_STATE_SIZE;k++)state[k]=(real)local[k];'
    pieces=['namespace theta_selected_strategy {\ntypedef strategy_real real;\n',
        strategy_precision_source(bits),INTENT_CONTRACT,source,'\n}\n']
    fields=('quantity','entry_price','isolated_wallet','allocated_balance','cross_wallet','wallet_balance',
            'available_balance','current_price','leverage','stop_side','pending_action','pending_direction',
            'pending_quantity','pending_price','pending_order_type')
    snapshot='theta_selected_strategy::AccountSnapshot snapshot={'+','.join('account->'+name for name in fields)+',account->timestamp,account->financial_parameters,account->financial_analysis};'
    order_fields=('action','direction','quantity','order_type','price','size_type','expiration','reduce_only')
    copy_order=lambda dst,src: ''.join(dst+'.'+name+'='+src+'.'+name+';' for name in order_fields)
    if strategy.contract=='target':
        pieces.append('__device__ void strategy_step('+common+',real* direction,real* target){'+load+
            'strategy_real d=(strategy_real)*direction,v=(strategy_real)*target;theta_selected_strategy::strategy_step('
            +arguments+',&d,&v);'+save+'*direction=(real)d;*target=(real)v;}\n')
    elif strategy.contract=='intent':
        pieces.append('__device__ void strategy_intent('+common+',const AccountSnapshot* account,OrderIntent* order){'+load+snapshot+
            'theta_selected_strategy::OrderIntent output={};theta_selected_strategy::strategy_intent('+arguments+',&snapshot,&output);'+save+
            copy_order('(*order)','output')+'}\n')
    else:
        pieces.append('__device__ void strategy_orders('+common+',const AccountSnapshot* account,OrderIntent* handlers,int* count){'+load+snapshot+
            'theta_selected_strategy::OrderIntent output[MAX_HANDLERS]={};theta_selected_strategy::strategy_orders('+arguments+',&snapshot,output,count);'+save+
            'if(*count>=0&&*count<=MAX_HANDLERS)for(int k=0;k<*count;k++){'+copy_order('handlers[k]','output[k]')+'}}\n')
    if getattr(strategy,'symbol_strategies',()):
        pieces.append('__device__ void strategy_tracker(const real* state,int symbol,real* values){'+load+
            'strategy_real output[3];theta_selected_strategy::strategy_tracker(local,symbol,output);'
            'for(int k=0;k<3;k++)values[k]=(real)output[k];}\n')
        pieces.append('__device__ void strategy_target(const real* state,int symbol,real* direction,real* target){'+load+
            'strategy_real d=(strategy_real)*direction,v=(strategy_real)*target;theta_selected_strategy::strategy_target(local,symbol,&d,&v);'
            '*direction=(real)d;*target=(real)v;}\n')
        pieces.append('__device__ void strategy_set_target(real* state,int symbol,real direction,real target){'+load+
            'theta_selected_strategy::strategy_set_target(local,symbol,(strategy_real)direction,(strategy_real)target);'+save+'}\n')
    return ''.join(pieces)
