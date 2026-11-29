"""Compute function graphs from expressions instead of guessing their SVG curves."""
import ast
import math
import operator
import re
import xml.etree.ElementTree as ET

FUNCTIONS={name:getattr(math,name) for name in ('sin','cos','tan','exp','log','log10','sqrt','sinh','cosh','tanh','fabs')}
BINARY={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv,ast.Pow:operator.pow}


def expression(source,variable):
    source=source.replace('^','**')
    if len(source)>300 or not re.fullmatch('[A-Za-z][A-Za-z0-9_]*',variable):raise ValueError('Invalid graph expression or variable.')
    try:tree=ast.parse(source,mode='eval').body
    except SyntaxError:raise ValueError('Graph expression is not valid mathematical syntax.') from None
    if sum(1 for _ in ast.walk(tree))>100:raise ValueError('Graph expression is too complex.')
    allowed=(ast.Constant,ast.Name,ast.UnaryOp,ast.BinOp,ast.Call,ast.Load,ast.UAdd,ast.USub,*BINARY)
    for node in ast.walk(tree):
        if not isinstance(node,allowed):raise ValueError('Graph expression uses an unsupported operation.')
        if isinstance(node,ast.Constant) and type(node.value) not in (int,float):raise ValueError('Graph constants must be numbers.')
        if isinstance(node,ast.Name) and node.id not in (variable,'pi','e',*FUNCTIONS):raise ValueError('Unknown graph variable or function.')
        if isinstance(node,ast.Call) and (not isinstance(node.func,ast.Name) or node.func.id not in FUNCTIONS or len(node.args)!=1 or node.keywords):raise ValueError('Unsupported graph function call.')
    def evaluate(node,x):
        if isinstance(node,ast.Constant) and type(node.value) in (int,float):return node.value
        if isinstance(node,ast.Name) and node.id in (variable,'pi','e'):return x if node.id==variable else getattr(math,node.id)
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):return evaluate(node.operand,x)*(1 if isinstance(node.op,ast.UAdd) else -1)
        if isinstance(node,ast.BinOp) and type(node.op) in BINARY:
            a,b=evaluate(node.left,x),evaluate(node.right,x)
            if isinstance(node.op,ast.Pow) and abs(b)>100:raise ValueError('Graph exponent is too large.')
            return BINARY[type(node.op)](a,b)
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in FUNCTIONS and len(node.args)==1 and not node.keywords:
            return FUNCTIONS[node.func.id](evaluate(node.args[0],x))
        raise ValueError('Graph expression uses an unsupported operation.')
    def function(x):
        try:y=float(evaluate(tree,x))
        except (OverflowError,ZeroDivisionError,TypeError,ValueError):return None
        if not math.isfinite(y) or abs(y)>1e12:return None
        return y
    return function


def ticks(low,high):
    span=high-low;raw=span/5;base=10**math.floor(math.log10(raw))
    step=next((factor*base for factor in (1,2,2.5,5,10) if factor*base>=raw),10*base)
    first=math.ceil(low/step)*step
    return [first+i*step for i in range(max(0,min(12,math.floor((high-first)/step)+1)))]


def expand_functions(root):
    meanings=[]
    graphs=[node for node in root.iter() if node.get('data-function') is not None]
    # A computed graph owns its axes, labels and zero markers. Discard manually
    # guessed duplicates outside the declarative chart, not its mathematical data.
    if len(graphs)==1:
        for child in list(root):root.remove(child)
        root.append(graphs[0])
        graphs[0].attrib.pop('transform',None)
    for group in list(root.iter()):
        source=group.get('data-function')
        if source is None:continue
        if group.tag.rsplit('}',1)[-1]!='g' or not group.get('id'):raise ValueError('A function graph requires a named SVG g element.')
        variable=group.get('data-variable','x');f=expression(source,variable)
        try:domain=list(map(float,re.split('[, ]+',group.get('data-domain','').strip())))
        except ValueError:raise ValueError('Function graph domain must contain two numbers.') from None
        if len(domain)!=2 or not all(math.isfinite(v) for v in domain) or not domain[0]<domain[1] or max(map(abs,domain))>1e6:raise ValueError('Function graph needs a finite increasing domain.')
        lo,hi=domain;raw=[(lo+(hi-lo)*i/800,f(lo+(hi-lo)*i/800)) for i in range(801)]
        values=[y for _,y in raw if y is not None]
        if len(values)<2:raise ValueError('Function is not real-valued in its graph domain.')
        bottom,top=min(0,min(values)),max(0,max(values));span=max(top-bottom,1e-12) if top!=bottom else 1
        bottom-=span*.12;top+=span*.15
        sx=lambda x:150+(x-lo)/(hi-lo)*760
        sy=lambda y:410-(y-bottom)/(top-bottom)*350
        ox=sx(min(hi,max(lo,0)));oy=sy(0)
        identifier=group.get('id');x_label=group.get('data-x-label',variable);y_label=group.get('data-y-label','f('+variable+')')
        attributes={k:v for k,v in group.attrib.items() if not k.startswith('data-')}
        group.clear();group.attrib.update(attributes)
        def add(tag,**attrs):return ET.SubElement(group,tag,{k.replace('_','-'):str(v) for k,v in attrs.items()})
        def text(x,y,value,anchor='middle'):
            node=add('text',x=x,y=y,font_size=28,fill='#20395a',text_anchor=anchor);node.text=value;return node
        def line(x1,y1,x2,y2,**attrs):return add('line',x1=x1,y1=y1,x2=x2,y2=y2,stroke='#20395a',stroke_width=3,**attrs)
        fmt=lambda n:format(0 if abs(n)<1e-9 else n,'.5g')
        line(150,oy,930,oy,id=identifier+'-x-axis');line(ox,430,ox,45,id=identifier+'-y-axis')
        add('path',d=f'M922 {oy-6} L930 {oy} L922 {oy+6}',fill='none',stroke='#20395a',stroke_width=3)
        add('path',d=f'M{ox-6} 53 L{ox} 45 L{ox+6} 53',fill='none',stroke='#20395a',stroke_width=3)
        text(930,480,x_label,'end');text(30,35,y_label,'start')
        for x in ticks(lo,hi):
            line(sx(x),oy-4,sx(x),oy+4);text(sx(x),oy+32,fmt(x))
        for y in ticks(bottom,top):
            if abs(y)<1e-9:continue
            line(ox-4,sy(y),ox+4,sy(y));text(ox-14,sy(y)+9,fmt(y),'end')
        parts=[];previous=None;roots=[]
        for x,y in raw:
            if y is None:previous=None;continue
            if previous is None:parts.append(f'M{sx(x):.4f} {sy(y):.4f}')
            else:
                px,py=previous
                # Avoid drawing a bridge across a sampled asymptote.
                if abs(y-py)>span*.5:parts.append(f'M{sx(x):.4f} {sy(y):.4f}')
                else:parts.append(f'L{sx(x):.4f} {sy(y):.4f}')
                if py*y<0:
                    a,b=px,x
                    for _ in range(35):
                        mid=(a+b)/2;my=f(mid)
                        if my is None:break
                        if f(a)*my<=0:b=mid
                        else:a=mid
                    if my is not None and abs(my)<span*1e-7:roots.append((a+b)/2)
            if abs(y)<span*1e-10:roots.append(x)
            previous=x,y
        add('path',id=identifier+'-curve',d=' '.join(parts),fill='none',stroke='#087f82',stroke_width=4)
        meanings.append({'id':identifier+'-curve','purpose':f'Computed curve {y_label} = {source}, over {variable} from {fmt(lo)} to {fmt(hi)}'})
        unique=[]
        for x in roots:
            if not any(abs(x-v)<(hi-lo)*1e-6 for v in unique):unique.append(x)
        for i,x in enumerate(unique[:12]):
            name=f'{identifier}-zero-{i}'
            add('circle',id=name,cx=sx(x),cy=oy,r=6,fill='#20395a')
            meanings.append({'id':name,'purpose':f'Zero of {source} at {variable} = {fmt(x)}'})
    return meanings
