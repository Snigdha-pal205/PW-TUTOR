"""Place SVG labels clear of rendered strokes, preserving geometry and target IDs."""
import copy
import json
import math
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET
import pipeline_cache

VERSION=1
IDENTITY=(1.,0.,0.,1.)


def multiply(left,right):
    a,b,c,d=left;e,f,g,h=right
    return a*e+c*f,b*e+d*f,a*g+c*h,b*g+d*h


def linear_transform(source):
    matrix=IDENTITY
    for name,values in re.findall(r'([A-Za-z]+)\s*\(([^)]*)\)',source or ''):
        nums=[float(v) for v in re.findall(r'[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?',values)]
        current=IDENTITY
        if name=='matrix' and len(nums)==6:current=tuple(nums[:4])
        elif name=='scale' and nums:current=(nums[0],0.,0.,nums[1] if len(nums)>1 else nums[0])
        elif name=='rotate' and nums:
            angle=math.radians(nums[0]);co,si=math.cos(angle),math.sin(angle);current=(co,si,-si,co)
        elif name=='skewX' and nums:current=(1.,0.,math.tan(math.radians(nums[0])),1.)
        elif name=='skewY' and nums:current=(1.,math.tan(math.radians(nums[0])),0.,1.)
        matrix=multiply(matrix,current)
    return matrix


def visible_text(root):
    result=[]
    def walk(node,blocked=False):
        blocked=blocked or node.tag in ('defs','marker','clipPath')
        if node.tag=='text' and not blocked:result.append(node)
        for child in node:walk(child,blocked)
    walk(root)
    return result


def stroke_layer(root):
    layer=copy.deepcopy(root)
    def walk(node,blocked=False):
        blocked=blocked or node.tag in ('defs','marker','clipPath')
        for child in list(node):
            if child.tag=='text':node.remove(child);continue
            walk(child,blocked)
        if not blocked and node.tag in ('path','rect','circle','ellipse','polygon','polyline'):
            # Node captions may sit inside a large filled box; its outline is
            # the obstacle. Small filled point markers remain obstacles too.
            try:small=node.tag=='circle' and float(node.get('r','100'))<=12
            except ValueError:small=False
            if not small:
                node.set('fill','none')
                if node.get('style'):
                    node.set('style',re.sub(r'(?:^|;)\s*fill\s*:[^;]*','',node.get('style')))
    walk(layer)
    return layer


def arrange_labels(root):
    from svg_diagram import _isolate
    labels=visible_text(root)
    if not labels:return []
    if len(labels)>128:return ['The SVG contains more labels than the automatic placement budget.']
    used={n.get('id') for n in root.iter() if n.get('id')}
    for index,node in enumerate(labels):
        if not node.get('id'):
            name=f'__layout_text_{index}'
            while name in used:name+='x'
            used.add(name);node.set('id',name)
    markup=ET.tostring(root,encoding='unicode')
    key=pipeline_cache.key_for('svg-label-layout-v1',VERSION,markup)
    placement=pipeline_cache.read('svg-label-layout',key)
    if not isinstance(placement,dict):
        payload={'mode':'layout','svg':markup,'geometry':ET.tostring(stroke_layer(root),encoding='unicode'),
                 'labels':[{'id':node.get('id'),'svg':_isolate(root,node.get('id'))} for node in labels]}
        try:
            result=subprocess.run(['node',str(Path(__file__).with_name('svg_render.cjs'))],input=json.dumps(payload),
                                  text=True,capture_output=True,check=True,timeout=40,cwd=Path(__file__).parent)
            placement=json.loads(result.stdout)
        except (OSError,ValueError,subprocess.SubprocessError) as error:
            raise ValueError('SVG label placement could not complete.') from error
        pipeline_cache.write('svg-label-layout',key,placement)
    if placement.get('transform'):
        group=ET.Element('g',{'transform':placement['transform']})
        for child in list(root):root.remove(child);group.append(child)
        root.append(group)
    parents={}
    def matrices(node,parent):
        if node.tag=='text':parents[node.get('id')]=parent
        current=multiply(parent,linear_transform(node.get('transform')))
        for child in node:matrices(child,current)
    matrices(root,IDENTITY)
    by_id={node.get('id'):node for node in labels}
    for move in placement.get('moves',[]):
        dx,dy=move['dx'],move['dy']
        if abs(dx)+abs(dy)<.01:continue
        node=by_id[move['id']];a,b,c,d=parents[move['id']];det=a*d-b*c
        if abs(det)<1e-10:continue
        x=(d*dx-c*dy)/det;y=(-b*dx+a*dy)/det
        node.set('transform',f'translate({x:.6f} {y:.6f}) '+node.get('transform',''))
    return placement.get('issues',[])
