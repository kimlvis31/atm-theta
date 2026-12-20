"""Compose installed CUDA callbacks in memory without changing their formulas.

One account kernel still visits symbols in market order. Equal target contracts
keep the target execution path; heterogeneous contracts dispatch each symbol to
its original target phases or persistent order handler execution path.
Private source is neither persisted nor reconstructed in this module.
"""
import re

from .strategies import CUDAStrategy
from .strategy_precision import require_strategy_precision


def analysis_layout(strategies):
    """Keep adjusted callback base pointers inside the execution allocation."""
    offsets, width, head = [], 0, 0
    for index, value in enumerate(strategies):
        offsets.append(width)
        head = max(head, index * value.feature_count - width)
        width += value.feature_count
    return head, tuple(offsets), head + width


def mixed_strategy(strategies, configs):
    strategies, configs = tuple(strategies), tuple(configs)
    if not strategies or len(strategies) != len(configs):
        raise ValueError('Mixed strategies require one descriptor and configuration per symbol')
    if any(not isinstance(value, CUDAStrategy) or value.symbol_strategies for value in strategies):
        raise TypeError('Mixed components must be ordinary trusted CUDA strategies')
    if any(value.contract not in ('target', 'intent', 'orders') for value in strategies):
        raise ValueError('Unsupported mixed strategy contract')
    if any(value.state_size < 1 or value.parameter_count < 1 or value.feature_count < 1 for value in strategies):
        raise ValueError('Mixed strategy dimensions must be positive')
    if any(value.contract == 'orders' and not 1 <= value.max_handlers <= 32 for value in strategies):
        raise ValueError('Mixed order handler capacity must be between 1 and 32')
    contract = 'target' if all(value.contract == 'target' for value in strategies) else 'orders'
    # The original component state always starts at offset zero, so its existing
    # report decoder sees exactly its own fields. Only mixed bookkeeping follows.
    tracker = max(value.state_size + (2 if contract == 'orders' and value.contract == 'target' else 0)
                  for value in strategies)
    handlers = max(value.max_handlers if value.contract == 'orders' else 1
                   for value in strategies)
    def source(bits):
        namespaces, declarations, bindings = {}, [], []
        for value in strategies:
            body = require_strategy_precision(value, bits)
            key = (value.name, body, value.contract, value.max_handlers)
            if key not in namespaces:
                name = 'theta_component_' + str(len(namespaces))
                namespaces[key] = name
                # A component's capacity must not silently become another
                # component's larger MAX_HANDLERS setting.
                body = re.sub(r'\bMAX_HANDLERS\b', str(value.max_handlers), body)
                declarations.append('namespace ' + name + ' {\n' + body + '\n}\n')
            bindings.append(namespaces[key])
        common = ('const real* prices,const real* analysis,const real* parameters,real* state,'
                  'int symbol,int t,int bars,int features')
        if contract == 'target':
            declaration = '__device__ void strategy_step(' + common + ',real* direction,real* target){\n'
        else:
            declaration = ('__device__ void strategy_orders(' + common + ',const AccountSnapshot* account,'
                           'OrderIntent* handlers,int* count){\n*count=0;\n')
        head, offsets, _ = analysis_layout(strategies)
        adjustments = {}
        for index,(value,offset) in enumerate(zip(strategies,offsets)):
            adjustments.setdefault(head+offset-index*value.feature_count,[]).append(index)
        if len(adjustments)==1:
            adjustment = str(next(iter(adjustments)))
        else:
            adjustment = 'theta_analysis_offset(symbol)'
            declarations.append('__device__ long long theta_analysis_offset(int symbol){switch(symbol){'+
                ''.join(''.join('case '+str(index)+':' for index in indices)+'return '+str(offset)+'LL;'
                        for offset,indices in adjustments.items())+'}return 0;}\n')
        cases = {}
        for index, (value, namespace, config) in enumerate(zip(strategies, bindings, configs)):
            call = namespace + '::'
            arguments = 'prices,component_analysis,parameters,state,symbol,t,bars,' + str(value.feature_count)
            lines = ['const real* component_analysis=analysis+(long long)bars*(' + adjustment + ');']
            if value.contract == 'target':
                if contract == 'target':
                    lines.append(call + 'strategy_step(' + arguments + ',direction,target);')
                else:
                    offset = value.state_size
                    lines.extend((call + 'strategy_step(' + arguments + ',state+' + str(offset) + ',state+' + str(offset + 1) + ');',
                        'real direction=state[' + str(offset) + '];',
                        'real target=fmin((real)1,fmax((real)-1,state[' + str(offset + 1) + ']));',
                        'state[' + str(offset + 1) + ']=target;'))
                if value.name == 'PATHFINDER':
                    # This is the existing public engine's report metadata hook.
                    lines.append('const real* a=component_analysis+((long long)symbol*bars+t)*' + str(value.feature_count) + ';'
                        'if(!isnan(a[2])&&state[4]>(real).5&&state[6]>(real).5){'
                        'real biased=state[3]+parameters[1];state[' + str(tracker) + ']='
                        'biased>parameters[0]?1:(biased < -parameters[0]?-1:0);}')
            elif value.contract == 'intent':
                if value.name == 'example_momentum':
                    lines.append('real previous_close=state[0],previous_timestamp=state[1];')
                lines.extend(('OrderIntent intent={};intent.order_type=-1;',
                    call + 'strategy_intent(' + arguments + ',account,&intent);'))
                if value.name == 'example_momentum':
                    lines.append('real* tv=state+' + str(tracker) + ';tv[0]=(real)nan("");tv[1]=0;tv[2]=0;'
                        'real stamp=component_analysis[((long long)symbol*bars+t)*' + str(value.feature_count) + '];'
                        'if(previous_close!=0){if(stamp<=previous_timestamp)tv[1]=1;else{'
                        'tv[0]=(real)account->current_price/previous_close-(real)1;tv[1]=2;'
                        'if(account->pending_action!=0)tv[1]=3;'
                        'else if(account->quantity!=0){tv[1]=intent.action==2?4:5;if(intent.action==2)tv[2]=2;}'
                        'else if(intent.action==1){tv[1]=intent.direction>0?6:7;tv[2]=intent.direction;}}}')
                lines.extend(('if(intent.action==0||(account->pending_action!=0&&intent.action!=4))return;',
                    'if((intent.action==2||intent.action==3)&&intent.direction==0)'
                    'intent.direction=account->quantity>0?-1:1;',
                    'if(intent.order_type<0)intent.order_type=' + str(('MARKET', 'LIMIT', 'ADAPTIVE').index(config.order_type)) + ';',
                    'handlers[0]=intent;*count=1;'))
            else:
                lines.extend((call + 'strategy_orders(' + arguments + ',account,handlers,count);',
                              'if(*count<0||*count>' + str(value.max_handlers) + ')*count=-1;'))
            lines.append('return;')
            # Group only byte-identical wrappers after resolving namespaces,
            # field/state dimensions, report hooks and inherited order types.
            # Each original source factory was still evaluated above; mutable
            # factories cannot become an implicit source-cache contract.
            cases.setdefault('\n'.join(lines),[]).append(index)
        declarations.append(declaration + 'switch(symbol){\n'+
            ''.join(''.join('case '+str(index)+':\n' for index in indices)+'{\n'+body+'\n}\n'
                    for body,indices in cases.items())+'}\n}\n')
        declarations.append('__device__ void strategy_tracker(const real* state,int symbol,real* values){'
                            'for(int k=0;k<3;k++)values[k]=state[' + str(tracker) + '+k];}\n')
        target_states = {}
        for index,value in enumerate(strategies):
            if contract=='orders' and value.contract=='target':
                target_states.setdefault(value.state_size,[]).append(index)
        declarations.append('__device__ void strategy_target(const real* state,int symbol,real* direction,real* target){switch(symbol){'+
            ''.join(''.join('case '+str(index)+':' for index in indices)+'*direction=state['+str(offset)+
                    '];*target=state['+str(offset+1)+'];return;' for offset,indices in target_states.items())+'}}\n')
        declarations.append('__device__ void strategy_set_target(real* state,int symbol,real direction,real target){switch(symbol){'+
            ''.join(''.join('case '+str(index)+':' for index in indices)+'state['+str(offset)+
                    ']=direction;state['+str(offset+1)+']=target;return;' for offset,indices in target_states.items())+'}}\n')
        return ''.join(declarations)
    return CUDAStrategy('mixed_registered', source(64), max(value.parameter_count for value in strategies),
        max(value.feature_count for value in strategies), tracker + 3, contract=contract,
        independent_targets=contract == 'target' and all(value.independent_targets for value in strategies),
        max_handlers=handlers, fp16_source=lambda original: source(16), symbol_strategies=strategies,
        continuation_safe=all(value.continuation_safe for value in strategies))
