"""Explicit native-half strategy support and protected FP32 callback bridge.

Private source is transformed in memory only; this module contains no private
strategy implementation. Unknown source layouts fail rather than silently use
an unverified lower-precision implementation.
"""
import re
import hashlib


def require_strategy_precision(strategy, bits):
    if bits not in (16, 32, 64):
        raise ValueError('Strategy precision must be 16, 32 or 64')
    if bits != 16:
        return strategy.source
    selected = getattr(strategy, 'fp16_source', None)
    if selected is None:
        raise NotImplementedError('Strategy has no explicit native FP16 implementation: ' + strategy.name)
    source = selected(strategy.source) if callable(selected) else selected
    if not isinstance(source, str) or not source.strip():
        raise ValueError('FP16 implementation must provide CUDA source')
    return source


_TOKEN = re.compile(r'\s*(?:([A-Za-z_]\w*)|((?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)|(==|!=|<=|>=|&&|\|\||.))')
_PRECEDENCE = {'||':1,'&&':2,'==':3,'!=':3,'<':4,'>':4,'<=':4,'>=':4,'+':5,'-':5,'*':6,'/':6,'%':6}
_HALF = {'+':'add','-':'sub','*':'mul','>':'gt','<':'lt','>=':'ge','<=':'le'}


def _half_expression(source, comparisons=False):
    tokens = [next(value for value in match.groups() if value is not None) for match in _TOKEN.finditer(source)]
    index = 0
    def expression(minimum=0):
        nonlocal index
        if index >= len(tokens):
            raise ValueError('Incomplete CUDA expression')
        token=tokens[index];index+=1
        if token in ('+','-','!'):
            left='('+token+expression(7)+')'
        elif token=='(':
            if index+1<len(tokens) and tokens[index] in ('real','float','double','int') and tokens[index+1]==')':
                cast=tokens[index];index+=2;left='(('+cast+')('+expression(7)+'))'
            else:
                left='('+expression()+')'
                if index>=len(tokens) or tokens[index]!=')': raise ValueError('Unbalanced CUDA expression')
                index+=1
        else:
            left=token
        while index<len(tokens):
            token=tokens[index]
            if token=='[':
                index+=1;sub=expression()
                if tokens[index]!=']':raise ValueError('Unbalanced CUDA index')
                index+=1;left+='['+sub+']';continue
            if token=='(':
                index+=1;args=[]
                if tokens[index]!=')':
                    while True:
                        args.append(expression())
                        if tokens[index]!=',':break
                        index+=1
                if tokens[index]!=')':raise ValueError('Unbalanced CUDA call')
                index+=1;left+='('+','.join(args)+')';continue
            if token=='?' and minimum==0:
                index+=1;yes=expression()
                if tokens[index]!=':':raise ValueError('Invalid CUDA conditional')
                index+=1;no=expression();left='('+left+'?'+yes+':'+no+')';continue
            precedence=_PRECEDENCE.get(token,-1)
            if precedence<minimum or precedence<0:break
            index+=1;right=expression(precedence+1)
            if token in ('+','-','*') or (comparisons and token in ('>','<','>=','<=')):
                left='theta_half_'+_HALF[token]+'((float)('+left+'),(float)('+right+'))'
            else:left='('+left+token+right+')'
        return left
    result=expression()
    if index!=len(tokens):raise ValueError('Unsupported CUDA expression syntax')
    return result


def _split_declarators(text):
    result=[];begin=0;depth=0
    for index,char in enumerate(text):
        if char in '([':depth+=1
        elif char in ')]':depth-=1
        elif char==',' and depth==0:result.append(text[begin:index]);begin=index+1
    result.append(text[begin:]);return result


def pathfinder_fp16_source(source):
    normalized=source.replace('\r\n','\n')
    if hashlib.sha256(normalized.encode('utf-8')).hexdigest() != '4ec415ee0e61dd43faad7adee69f5f2c7fd854be4f29c444ab22a6d55e197d4a':
        raise NotImplementedError('Installed private PATHFINDER source is not the verified FP16 layout')
    selected={'mb':False,'mode':False,'step':False}
    def declaration(match):
        parts=[]
        for part in _split_declarators(match.group(1)):
            assignment=re.match(r'(\s*)([A-Za-z_]\w*)(\s*=)(.*)',part,re.S)
            if assignment and assignment.group(2) in selected:
                name=assignment.group(2)
                expression=_half_expression(assignment.group(4),comparisons=name=='mode')
                part=assignment.group(1)+name+assignment.group(3)+expression
                selected[name]=True
            parts.append(part)
        return 'real '+','.join(parts)+';'
    result=re.sub(r'\breal\s+([^;{}]+);',declaration,source)
    swaps=0
    def position_assignment(match):
        nonlocal swaps
        value=match.group(1)
        if '*' not in value:return match.group(0)
        try: rewritten=_half_expression(value)
        except (ValueError,IndexError):return match.group(0)
        swaps+=1
        return 'position='+rewritten+';'
    result=re.sub(r'\bposition\s*=\s*([^;]+);',position_assignment,result)
    if not all(selected.values()) or not swaps:
        raise NotImplementedError('Installed PATHFINDER layout has no verified native FP16 specialization')
    return result



def target_fp16_source(source):
    expected='a[1]*p[0]'
    if source.count(expected)!=1:
        raise NotImplementedError('Target source has no verified native FP16 layout')
    return source.replace(expected,'theta_half_mul((float)a[1],(float)p[0])')


def momentum_fp16_source(source):
    replacements={'change>=p[0]':'theta_half_ge((float)change,(float)p[0])',
                  'change<=-p[0]':'theta_half_le((float)change,-(float)p[0])'}
    for original,replacement in replacements.items():
        if original not in source:
            raise NotImplementedError('Momentum source has no verified native FP16 layout')
        source=source.replace(original,replacement)
    return source
