"""CUDA lowering of installed, trusted scalar TEF functions.

Only the explicitly supported scalar syntax is accepted. Source and generated
CUDA remain in memory, including private models. There is no CPU execution or
evaluation of a user supplied expression. JSON only selects registered names.
"""
import ast
import math
from pathlib import Path


_DICTIONARIES = ('linearizedAnalysis', 'tcTracker_model')


def _key(node):
    if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
        raise ValueError('TEF CUDA dictionary keys must be literal strings')
    return node.value


class ScalarTEF:
    """A closed, fail-closed scalar subset, shared by public/private models."""
    def __init__(self, path):
        self.path = Path(path)
        tree = ast.parse(self.path.read_text(encoding='utf-8-sig'))
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'getTEF']
        if len(functions) != 1:
            raise ValueError('Installed TEF must define one getTEF function')
        self.function = functions[0]
        if tuple(arg.arg for arg in self.function.args.args) != ('params', 'linearizedAnalysis', 'tcTracker_model'):
            raise ValueError('Unsupported installed TEF function signature')
        self.constants = {}
        descriptor = None
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name == 'DESCRIPTOR':
                    descriptor = node.value
                try:
                    value = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    continue
                if type(value) in (bool, int, float):
                    self.constants[name] = value
        if not isinstance(descriptor, (ast.List, ast.Tuple)):
            raise ValueError('Installed TEF DESCRIPTOR must be a literal sequence')
        self.parameter_names = []
        self.parameter_bounds = {}
        self.strategy_parameter_indices = []
        self.integer_parameter_indices = []
        for entry in descriptor.elts:
            if not isinstance(entry, ast.Dict):
                raise ValueError('Installed TEF descriptor entries must be dictionaries')
            fields = {_key(key): value for key, value in zip(entry.keys, entry.values)}
            self.parameter_names.append(_key(fields['name']))
            conversion=fields.get('str_to_val')
            casts={node.func.id for node in ast.walk(conversion) if isinstance(node,ast.Call)
                   and isinstance(node.func,ast.Name)} if conversion is not None else set()
            column=len(self.parameter_names)-1
            if 'int' in casts or 'bool' in casts:
                self.integer_parameter_indices.append(column)
            elif 'float' in casts:
                self.strategy_parameter_indices.append(column)
            else:
                raise ValueError('TEF parameter precision requires explicit float/int conversion')
            constants = [abs(value.value) for value in ast.walk(fields['isAcceptable'])
                         if isinstance(value, ast.Constant) and type(value.value) in (int, float)]
            self.parameter_bounds[len(self.parameter_names) - 1] = max(constants) if constants else None
        self.parameters = {}
        self.inputs = {}
        self.state = {}
        self.locals = set()
        self.assignments = {}
        for node in ast.walk(self.function):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                self.locals.add(node.id)
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        self.assignments.setdefault(target.id, []).append(node.value)
                if isinstance(node.value, ast.Name) and node.value.id == 'params':
                    target, = node.targets
                    if not isinstance(target, ast.Tuple) or any(not isinstance(value, ast.Name) for value in target.elts):
                        raise ValueError('TEF parameters must use scalar tuple unpacking')
                    self.parameters = {value.id: index for index, value in enumerate(target.elts)}
        # Walk in source order so state snapshots retain initialization order.
        outer = self
        class Keys(ast.NodeVisitor):
            def visit_Subscript(self, node):
                if isinstance(node.value, ast.Name) and node.value.id in _DICTIONARIES:
                    collection = outer.inputs if node.value.id == 'linearizedAnalysis' else outer.state
                    collection.setdefault(_key(node.slice), len(collection))
                self.generic_visit(node)
            def visit_Call(self, node):
                if (isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                        and node.func.value.id in _DICTIONARIES and node.func.attr == 'get'):
                    collection = outer.inputs if node.func.value.id == 'linearizedAnalysis' else outer.state
                    collection.setdefault(_key(node.args[0]), len(collection))
                self.generic_visit(node)
        Keys().visit(self.function)
        if len(self.parameters) != len(self.parameter_names):
            raise ValueError('Installed TEF descriptor and parameter tuple disagree')
        self.local_names = self.locals - set(self.parameters)
        self.bounds = {}
        for _ in range(len(self.assignments) + 1):
            changed = False
            for name, values in self.assignments.items():
                bounds = [self.bound(value) for value in values]
                if all(value is not None for value in bounds):
                    value = max(bounds)
                    if self.bounds.get(name) != value:
                        self.bounds[name] = value
                        changed = True
            if not changed:
                break
        self.initial_state_types = {}
        for node in ast.walk(self.function):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                for target in node.targets:
                    if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and target.value.id == 'tcTracker_model':
                        self.initial_state_types.setdefault(_key(target.slice), self._kind(node.value))
        self.state_types = {}
        for node in ast.walk(self.function):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and target.value.id == 'tcTracker_model':
                        self.state_types.setdefault(_key(target.slice), set()).add(self._kind(node.value))
        # Lower now to reject unsupported syntax during registration, before IO.
        self.source = self.cuda()

    def bound(self, node):
        """Conservative absolute bound; unknown/raw prices remain protected."""
        if isinstance(node, ast.Constant):
            if type(node.value) in (bool, int, float):
                return abs(node.value)
            return 1 if node.value in ('LONG', 'SHORT') else None
        if isinstance(node, ast.Name):
            if node.id in self.parameters:
                return self.parameter_bounds[self.parameters[node.id]]
            if node.id in self.constants:
                return abs(self.constants[node.id])
            return self.bounds.get(node.id)
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == 'tcTracker_model':
            return 1 if _key(node.slice) in ('tefVal_prev', 'tefDir_prev') else None
        if isinstance(node, (ast.Compare, ast.BoolOp)):
            return 1
        if isinstance(node, ast.UnaryOp):
            return 1 if isinstance(node.op, ast.Not) else self.bound(node.operand)
        if isinstance(node, ast.IfExp):
            values = (self.bound(node.body), self.bound(node.orelse))
            return max(values) if all(value is not None for value in values) else None
        if isinstance(node, ast.BinOp):
            left, right = self.bound(node.left), self.bound(node.right)
            if left is None or right is None:
                return None
            if isinstance(node.op, (ast.Add, ast.Sub)):
                return left + right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.BitXor):
                return 1
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else node.func.attr if isinstance(node.func, ast.Attribute) else None
            if name == 'tanh':
                return 1
            if name in ('abs', 'round'):
                return self.bound(node.args[0])
            if name in ('min', 'max'):
                values = [self.bound(value) for value in node.args]
                return max(values) if all(value is not None for value in values) else None
        return None

    def _kind(self, node, seen=frozenset()):
        if isinstance(node, ast.Constant):
            return 'direction' if isinstance(node.value, str) else 'bool' if type(node.value) is bool else 'number'
        if isinstance(node, (ast.Compare, ast.BoolOp)) or isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return 'bool'
        if isinstance(node, ast.IfExp):
            kinds = {self._kind(node.body, seen), self._kind(node.orelse, seen)}
            return next(iter(kinds)) if len(kinds) == 1 else 'number'
        if isinstance(node, ast.Name) and node.id not in seen:
            values = self.assignments.get(node.id, ())
            kinds = {self._kind(value, seen | {node.id}) for value in values}
            return next(iter(kinds)) if len(kinds) == 1 else 'number'
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == 'tcTracker_model':
            return self.initial_state_types.get(_key(node.slice), 'number')
        return 'number'

    def expression(self, node):
        expr = lambda value: self.expression(value)
        if isinstance(node, ast.Constant):
            if node.value is None:
                return '((real)nan(""))'
            if isinstance(node.value, str):
                if node.value not in ('LONG', 'SHORT'):
                    raise ValueError('Unsupported TEF string value')
                return '((real)' + ('1' if node.value == 'LONG' else '-1') + ')'
            if type(node.value) in (bool, int, float):
                value = int(node.value) if isinstance(node.value, bool) else node.value
                if not math.isfinite(value):
                    raise ValueError('TEF CUDA literal must be finite')
                return '((real)' + repr(value) + ')'
        if isinstance(node, ast.Name):
            if node.id in self.parameters:
                return 'parameters[' + str(self.parameters[node.id]) + ']'
            if node.id in self.local_names:
                return 'v_' + node.id
            if node.id in self.constants:
                return expr(ast.Constant(self.constants[node.id]))
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            collection = self.inputs if node.value.id == 'linearizedAnalysis' else self.state if node.value.id == 'tcTracker_model' else None
            if collection is not None:
                return ('a' if node.value.id == 'linearizedAnalysis' else 'st') + '[' + str(collection[_key(node.slice)]) + ']'
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id in _DICTIONARIES and node.func.attr == 'get':
                if len(node.args) != 2 or node.keywords:
                    raise ValueError('TEF CUDA get requires one literal key and default')
                access = ast.Subscript(node.func.value, node.args[0], ast.Load())
                return expr(access)
            name = node.func.id if isinstance(node.func, ast.Name) else node.func.attr if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == 'math' else None
            allowed = {'abs': ('fabs', 1), 'pow': ('pow', 2), 'tanh': ('tanh', 1), 'min': ('tef_min', 2), 'max': ('tef_max', 2), 'round': ('tef_round', 2)}
            if name in allowed and len(node.args) == allowed[name][1] and not node.keywords:
                # Division/transcendental inputs retain full FP32 arithmetic.
                arguments = [self.expression(value) if name in ('pow', 'tanh') else expr(value) for value in node.args]
                return allowed[name][0] + '(' + ','.join(arguments) + ')'
        if isinstance(node, ast.IfExp):
            return '(' + expr(node.test) + '?' + expr(node.body) + ':' + expr(node.orelse) + ')'
        if isinstance(node, ast.UnaryOp):
            operator = {ast.Not: '!', ast.USub: '-', ast.UAdd: '+'}.get(type(node.op))
            if operator:
                return '(' + operator + expr(node.operand) + ')'
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.BitXor):
                return '((' + expr(node.left) + '!=0)!=(' + expr(node.right) + '!=0))'
            operator = {ast.Add: '+', ast.Sub: '-', ast.Mult: '*', ast.Div: '/'}.get(type(node.op))
            if operator:
                left, right = (expr(value) for value in (node.left,node.right))
                return '(' + left + operator + right + ')'
        if isinstance(node, ast.BoolOp):
            return '(' + ('&&' if isinstance(node.op, ast.And) else '||').join(expr(value) for value in node.values) + ')'
        if isinstance(node, ast.Compare):
            result = []
            for left, op, right in zip((node.left,) + tuple(node.comparators), node.ops, node.comparators):
                if isinstance(op, (ast.Is, ast.IsNot)):
                    if not isinstance(right, ast.Constant) or right.value is not None:
                        raise ValueError('TEF CUDA identity comparisons require None')
                    result.append(('!' if isinstance(op, ast.IsNot) else '') + 'isnan(' + expr(left) + ')')
                else:
                    operator = {ast.Lt: '<', ast.LtE: '<=', ast.Gt: '>', ast.GtE: '>=', ast.Eq: '==', ast.NotEq: '!='}.get(type(op))
                    if not operator:
                        raise ValueError('Unsupported TEF CUDA comparison')
                    result.append('(' + expr(left) + operator + expr(right) + ')')
            return '(' + '&&'.join(result) + ')'
        raise ValueError('Unsupported installed TEF CUDA expression: ' + type(node).__name__)

    def statements(self, statements):
        lines = []
        for node in statements:
            if isinstance(node, ast.Assign):
                if isinstance(node.value, ast.Name) and node.value.id == 'params':
                    continue
                if len(node.targets) != 1:
                    raise ValueError('Unsupported TEF chained assignment')
                value = self.expression(node.value)
                lines.append(self.expression(node.targets[0]) + '=' + value + ';')
            elif isinstance(node, ast.If):
                initializing = (isinstance(node.test, ast.UnaryOp) and isinstance(node.test.op, ast.Not)
                    and isinstance(node.test.operand, ast.Name) and node.test.operand.id == 'tcTracker_model')
                condition = 'st[' + str(len(self.state)) + ']==0' if initializing else self.expression(node.test)
                body = self.statements(node.body)
                if initializing:
                    body += '\nst[' + str(len(self.state)) + ']=1;'
                lines.append('if(' + condition + '){\n' + body + '\n}')
                if node.orelse:
                    lines.append('else{\n' + self.statements(node.orelse) + '\n}')
            elif isinstance(node, ast.Return):
                if not isinstance(node.value, ast.Tuple) or len(node.value.elts) != 2:
                    raise ValueError('TEF CUDA returns must contain direction and exposure')
                direction_node, value_node = node.value.elts
                direction = '((real)0)' if isinstance(direction_node, ast.Constant) and direction_node.value is None else self.expression(direction_node)
                value = self.expression(value_node)
                lines.append('*direction=' + direction + ';*target=' + value + ';return;')
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                continue
            else:
                raise ValueError('Unsupported installed TEF CUDA statement: ' + type(node).__name__)
        return '\n'.join(lines)

    def cuda(self):
        header = r'''
__device__ real tef_min(real a,real b){return b<a?b:a;}
__device__ real tef_max(real a,real b){return b>a?b:a;}
// Recover the exact multiplication remainder to avoid an intermediate binary
// tie changing Python's decimal round-to-even decision.
__device__ real tef_round(real x,real digits){
 real scale=pow((real)10,digits),product=x*scale;
 real integral=floor(product),fraction=product-integral;
 real result=nearbyint(product);
 if(fraction==(real)0.5){
  real error=fma(x,scale,-product);
  if(error>0)result=integral+1;else if(error<0)result=integral;
 }
 return (real)(result/scale);
}
'''
        declarations = ''.join('real v_' + name + '=0;\n' for name in sorted(self.local_names))
        return header + '''
__device__ void strategy_step(const real* prices,const real* analysis,const real* parameters,
 real* st,int symbol,int t,int bars,int features,real* direction,real* target){
 const real* a=analysis+((long long)symbol*bars+t)*features;
''' + declarations + self.statements(self.function.body) + '\n}\n'

    def decode(self, state, metadata, timestamp):
        if len(state) < len(self.state) + 1:
            raise ValueError('TEF tracker snapshot is incomplete')
        model = {}
        if state[len(self.state)] != 0:
            for name, index in self.state.items():
                value = state[index]
                kinds = self.state_types.get(name, set())
                if math.isnan(value):
                    model[name] = None
                elif kinds == {'direction'}:
                    model[name] = 'LONG' if value > 0 else 'SHORT'
                else:
                    model[name] = bool(value) if kinds == {'bool'} else value
        return {'teff_model': model}


def _feature(key):
    from .strategy_registry import FeatureSpec
    if key.startswith('CLOSED_'):
        return FeatureSpec(key, int(key[7:]), 'closed', 0)
    if key.startswith('KLINE_'):
        columns = {'OPENPRICE': 2, 'HIGHPRICE': 3, 'LOWPRICE': 4, 'CLOSEPRICE': 5}
        if key[6:] not in columns:
            raise ValueError('Unsupported TEF base field: ' + key)
        return FeatureSpec(key, 0, 'kline', columns[key[6:]], closed=False)
    interval, code, *fields = key.split('_')
    if not fields or not interval.isdecimal():
        raise ValueError('Unsupported TEF analysis key: ' + key)
    analysis_code = code + '_' + fields.pop(0) if fields[0].isdecimal() else code
    requested = '_'.join(fields)
    from .plugins import plugins
    plugin = plugins().get(code)
    matches = [field for field in getattr(plugin, 'FIELDS', ()) if field.replace('_', '') == requested.replace('_', '')]
    if len(matches) != 1:
        raise ValueError('Installed TEF analysis field is not registered: ' + key)
    return FeatureSpec(key, int(interval), 'indicator', matches[0], code,
                       (('analysisCode', analysis_code),), closed=False, linearized=True)


def register_tefs(registry, project_path, names):
    from .strategy_registry import StrategySpec
    from .strategies import CUDAStrategy
    from .reports import register_tracker_decoder
    root = Path(project_path).resolve() / 'sys/data/common/trading_strategies/tef/functions'
    for name in names:
        if not isinstance(name, str) or not name or not name.replace('_', '').isalnum():
            raise ValueError('TEF registration requires a safe module name')
        path = root / ('teff_' + name + '.py')
        if not path.is_file():
            continue
        if path.is_symlink() or path.resolve().parent != root:
            raise ValueError('Installed TEF source escapes its trusted directory')
        model = ScalarTEF(path)
        def build(project, model=model, name=name):
            return CUDAStrategy(name, model.source, len(model.parameter_names), len(model.inputs),
                len(model.state) + 1, independent_targets=True,
                fp16_parameter_indices=tuple(model.strategy_parameter_indices),
                strategy_parameter_indices=tuple(model.strategy_parameter_indices),
                integer_parameter_indices=tuple(model.integer_parameter_indices),continuation_safe=True)
        registry.register(StrategySpec(name, build, tuple(model.parameter_names), tuple(_feature(key) for key in model.inputs),
                                       tef_function_type=name))
        register_tracker_decoder(name, model.decode)
