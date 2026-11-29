"""An atomic SVG diagram with semantic targets measured from its rendered ink."""
import base64
import copy
from io import BytesIO
import json
import math
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET
from PIL import Image
import pipeline_cache

VERSION = 8
ROOT=Path(__file__).resolve().parent
TAGS={'svg','g','defs','path','rect','circle','ellipse','line','polyline','polygon','text','tspan','marker','linearGradient','radialGradient','stop','clipPath','title','desc'}


def _local(value):return value.rsplit('}',1)[-1]


def sanitize_svg(markup):
    if not isinstance(markup,str) or not 0<len(markup)<524288:
        raise ValueError('An SVG diagram needs a bounded SVG document.')
    if re.search(r'<!DOCTYPE|<!ENTITY',markup,re.I):raise ValueError('SVG document declarations are not allowed.')
    try:root=ET.fromstring(markup)
    except ET.ParseError as error:raise ValueError(f'Invalid SVG markup: {error}') from None
    if _local(root.tag)!='svg':raise ValueError('SVG diagrams must have an svg root.')
    ids=set()
    for node in root.iter():
        if _local(node.tag) not in TAGS:raise ValueError(f'Unsupported SVG element {_local(node.tag)!r}.')
        node.tag=_local(node.tag)
        for attr,value in list(node.attrib.items()):
            name=_local(attr)
            if name.lower().startswith('on') or name in ('href','src') or '@import' in value:
                raise ValueError('Executable content and external resources are not allowed in SVG.')
            if any(not token.strip().strip('\"\'').startswith('#') for token in re.findall(r'url\((.*?)\)',value,re.I)):
                raise ValueError('SVG references must point to definitions inside the diagram.')
            if attr!=name:node.attrib.pop(attr);node.set(name,value)
        name=node.get('id')
        if name:
            if name in ids:raise ValueError(f'Duplicate SVG element ID {name!r}.')
            ids.add(name)
    values=re.split(r'[ ,]+',root.get('viewBox','0 0 1000 500').strip())
    try:box=list(map(float,values))
    except ValueError:raise ValueError('SVG viewBox must contain four numbers.') from None
    if len(box)!=4 or not all(math.isfinite(v) for v in box) or min(box[2:])<=0:
        raise ValueError('SVG viewBox must define a finite, positive drawing area.')
    if box!=[0,0,1000,500]:
        x,y,w,h=box;scale=min(1000/w,500/h)
        group=ET.Element('g',{'transform':f'translate({(1000-w*scale)/2} {(500-h*scale)/2}) scale({scale}) translate({-x} {-y})'})
        for child in list(root):root.remove(child);group.append(child)
        root.append(group)
    root.set('viewBox','0 0 1000 500');root.set('width','1000');root.set('height','500')
    root.set('xmlns','http://www.w3.org/2000/svg')
    root.attrib.setdefault('font-family','Arial');root.attrib.setdefault('font-size','32')
    normalize_open_strokes(root)
    normalize_markers(root)
    return root


def normalize_open_strokes(root):
    """Open teaching strokes have no implicit polygon fill; explicit paint wins."""
    def visit(node, inherited):
        paint=dict(inherited)
        paint.update({k:node.get(k) for k in ('fill','stroke') if node.get(k) is not None})
        style=dict(part.split(':',1) for part in node.get('style','').split(';') if ':' in part)
        paint.update({k.strip():v.strip() for k,v in style.items() if k.strip() in ('fill','stroke')})
        commands=re.findall(r'[A-Za-z]',node.get('d',''))
        open_path=node.tag=='path' and commands and commands[-1].upper()!='Z'
        if (open_path or node.tag=='polyline') and 'fill' not in paint and paint.get('stroke','none')!='none':
            node.set('fill','none')
        for child in node:visit(child,paint)
    visit(root,{})


def normalize_markers(root):
    # resvg's auto-start-reverse handling differs from browser SVG. Normalize
    # simple triangular arrowheads and let auto orient them to the path tangent.
    for marker in root.iter('marker'):
        children=list(marker)
        arrow=False
        if len(children)==1:
            child=children[0]
            if child.tag=='path':
                arrow=''.join(re.findall('[A-Za-z]',child.get('d',''))).upper() in ('MLL','MLLZ')
            elif child.tag=='polygon':arrow=len(re.findall(r'[-+]?(?:\d*\.)?\d+',child.get('points','')))==6
        if marker.get('orient')=='auto-start-reverse':marker.set('orient','auto')
        if not arrow:continue
        color=children[0].get('fill',marker.get('fill','#20395a'))
        identifier=marker.get('id')
        marker.clear();marker.attrib.update(id=identifier,viewBox='0 0 12 12',markerWidth='4',markerHeight='4',refX='10',refY='6',orient='auto',markerUnits='strokeWidth')
        ET.SubElement(marker,'path',{'d':'M1 1 L10 6 L1 11 Z','fill':color})


def _isolate(root,identifier):
    def walk(node):
        if node.get('id')==identifier or node.tag=='defs':return copy.deepcopy(node)
        children=[value for child in node if (value:=walk(child)) is not None]
        if not children:return None
        clone=ET.Element(node.tag,dict(node.attrib));clone.text=node.text;clone.extend(children)
        return clone
    isolated=walk(root)
    if isolated is None:raise ValueError(f'Unknown SVG target {identifier!r}.')
    return ET.tostring(isolated,encoding='unicode')


def compile_svg(spec):
    root=sanitize_svg(spec.get('svg',spec.get('markup')))
    function_graphs=[dict(n.attrib) for n in root.iter() if n.get('data-function') is not None]
    from function_graph import expand_functions
    function_objects=expand_functions(root)
    source_svg=ET.tostring(root,encoding='unicode')
    from svg_label_layout import arrange_labels
    label_issues=arrange_labels(root)
    available={n.get('id'):n for n in root.iter() if n.get('id') and not n.get('id').startswith('__layout_text_') and n.tag not in ('svg','defs','marker','clipPath','linearGradient','radialGradient','stop')}
    objects=spec.get('objects')
    if function_objects and isinstance(objects,list):
        objects=[o for o in objects if isinstance(o,dict) and o.get('id') in available]
    if not objects:objects=[{'id':name,'purpose':name} for name in available]
    objects=list(objects) if isinstance(objects,list) else objects
    if isinstance(objects,list):
        named={o.get('id') for o in objects if isinstance(o,dict)}
        objects.extend(o for o in function_objects if o['id'] not in named)
    if not isinstance(objects,list) or not 1<=len(objects)<=48:raise ValueError('SVG needs 1–48 named teaching objects for laser references.')
    targets=[];names=set()
    for item in objects:
        if not isinstance(item,dict) or item.get('id') not in available:raise ValueError('An SVG laser target references a missing element ID.')
        name=item['id']
        if name in names:raise ValueError('SVG teaching-object IDs must be unique.')
        names.add(name);targets.append({'id':name,'svg':_isolate(root,name)})
    markup=ET.tostring(root,encoding='unicode')
    key=pipeline_cache.key_for('svg-render-v8',markup,objects)
    cached=pipeline_cache.read('svg-render',key)
    png=pipeline_cache.ROOT/'svg-render'/f'{key}.png'
    if isinstance(cached,dict) and png.is_file():return cached,png
    try:
        result=subprocess.run(['node',str(ROOT/'svg_render.cjs')],input=json.dumps({'svg':markup,'targets':targets}),
                              text=True,capture_output=True,timeout=40,cwd=ROOT,check=True)
        data=json.loads(result.stdout)
    except (subprocess.SubprocessError,OSError,ValueError) as error:
        detail=getattr(error,'stderr',None) or str(error)
        if 'Error: ' in detail:detail=detail.split('Error: ',1)[1].split('\n',1)[0]
        raise ValueError(f'SVG rendering could not complete: {detail[:350]}') from None
    if data['full'].get('empty'):raise ValueError('The generated SVG has no visible drawing.')
    if any(t.get('empty') for t in data['targets']):raise ValueError('An SVG target has no visible ink; use IDs on visible geometry or labels.')
    png.parent.mkdir(parents=True,exist_ok=True)
    png.write_bytes(base64.b64decode(data['full'].pop('png')))
    data['objects']=objects
    data['function_graphs']=function_graphs
    data['source_svg']=source_svg
    data['svg']=markup
    data['label_issues']=label_issues
    pipeline_cache.write('svg-render',key,data)
    return data,png


def expand_svg(spec):
    data,path=compile_svg(spec);prefix=spec['id']
    common={'diagram_component':True,'preserve_aspect':True,'svg_component':True,'svg_function_graphs':data.get('function_graphs',[]),'purpose':spec.get('purpose','explanatory diagram')}
    bounds=data['full']['bounds']
    out=[{'id':prefix,'op':'svg','points':[bounds[:2],bounds[2:]],'svg_file':str(path),**common}]
    meanings={o['id']:o for o in data['objects']}
    for target in data['targets']:
        box=target['bounds'];info=meanings[target['id']]
        out.append({'id':f"{prefix}-{target['id']}",'op':'rect','points':[box[:2],box[2:]],
                    **common,'svg_target':True,'svg_focus':target['focus'],
                    'purpose':info.get('purpose',info.get('label',target['id']))})
    return out


def load_image(path,bounds):
    with Image.open(path) as source:return source.convert('RGBA').crop(tuple(map(round,bounds)))


def empty_svg(spec):
    if spec.get('op')!='svg' or spec.get('svg_component'):return False
    try:root=sanitize_svg(spec.get('svg',spec.get('markup')))
    except ValueError:return False
    return not any(n.tag not in ('svg','g','defs','title','desc') or n.get('data-function') for n in root.iter())
