"""Data-driven schematics and physical-variable graphs; no question templates."""
import math
import json
import re

VERSION = 2


def representation_issues(actions,question):
    """A numerical physical quantity is not automatically a Cartesian point."""
    import re
    if not any(isinstance(a,dict) and a.get('op')=='coordinate_plot' for a in actions):return []
    coordinates=re.search(r'\(\s*[-+−]?\d+(?:\.\d+)?\s*,\s*[-+−]?\d+(?:\.\d+)?\s*\)',question)
    geometry=re.search(r'\b(coordinates?|cartesian|abscissa|ordinate)\b',question,re.I)
    return [] if coordinates or geometry else ['A coordinate_plot is unsupported here: the question supplies no Cartesian coordinates. Use an apparatus schematic, physical-variable graph or spatial sketch as appropriate.']


def combine_schematics(actions):
    """Lay out all panels together; repeated model panels must not overlap."""
    systems=[a for a in actions if isinstance(a,dict) and a.get('op')=='schematic']
    if len(systems)<2:return actions
    panels=[];seen=set()
    for system in systems:
        if not isinstance(system.get('panels'),list):return actions
        for panel in system.get('panels',[]):
            if not isinstance(panel,dict):return actions
            signature=json.dumps({k:v for k,v in panel.items() if k!='id'},sort_keys=True)
            if signature not in seen:
                seen.add(signature);panels.append(panel)
    merged={**systems[0],'panels':panels}
    return [merged]+[a for a in actions if not isinstance(a,dict) or a.get('op')!='schematic']


def _lines(value):
    if isinstance(value,str):return value.splitlines() or [value]
    if isinstance(value,list) and all(isinstance(s,str) for s in value):return value
    raise ValueError('Diagram labels must be text or an array of text lines.')


def expand_schematic(spec):
    panels=spec.get('panels')
    if not isinstance(panels,list) or not 1<=len(panels)<=3:
        raise ValueError('A schematic needs one to three panels.')
    out=[];prefix=spec['id']
    def add(name,op,points,**fields):
        out.append({'id':name,'op':op,'points':points,'diagram_component':True,
                    'diagram_layout_version':VERSION,'purpose':spec.get('purpose','system relationships'),**fields})
    def text(name,box,lines,purpose=None):
        add(name,'label',[[(box[0]+box[2])/2,(box[1]+box[3])/2]],
            text=' · '.join(lines),diagram_lines=lines,diagram_text_box=[[box[0],box[1]],[box[2],box[3]]],
            purpose=purpose or ' '.join(lines))
    count=len(panels);pitch=940/count
    for panel_index,panel in enumerate(panels):
        name=f'{prefix}-{panel.get("id",panel_index)}';nodes=panel.get('nodes',[])
        if not isinstance(nodes,list) or not 1<=len(nodes)<=12:
            raise ValueError('A schematic panel needs 1–12 nodes.')
        left=30+panel_index*pitch;right=left+pitch-30
        if panel.get('title'):text(name+'-title',(left,12,right,54),_lines(panel['title']))
        ranks=sorted({node.get('rank',i) for i,node in enumerate(nodes)})
        lanes=sorted({node.get('lane',0) for node in nodes})
        boxes={};row_pitch=400/len(ranks)
        for rank in ranks:
            row=[node for i,node in enumerate(nodes) if node.get('rank',i)==rank]
            row.sort(key=lambda n:n.get('lane',0))
            col_pitch=(right-left)/len(lanes)
            for col,node in enumerate(row):
                key=node.get('id')
                if not isinstance(key,str) or not key or key in boxes:raise ValueError('Schematic node IDs must be unique.')
                col=lanes.index(node.get('lane',0))
                cx=left+col_pitch*(col+.5);cy=72+row_pitch*(ranks.index(rank)+.5)
                w=min(col_pitch-24,(right-left)*.76);h=min(160,row_pitch-28)
                box=(cx-w/2,cy-h/2,cx+w/2,cy+h/2);boxes[key]=box
                content=_lines(node.get('lines',node.get('label',key)))
                meaning=f"{panel.get('title','System')}: {' '.join(content)}"
                add(name+'-'+key,'ellipse' if node.get('shape')=='circle' else 'rect',[[box[0],box[1]],[box[2],box[3]]],purpose=meaning)
                if len(content)>2:
                    content=[f'{content[0]} ({content[1]})',' · '.join(content[2:])]
                text(name+'-'+key+'-label',(box[0]+5,box[1]+4,box[2]-5,box[3]-4),content,meaning)
        for i,edge in enumerate(panel.get('edges',[])):
            if edge.get('from') not in boxes or edge.get('to') not in boxes:
                raise ValueError('A schematic connection refers to an unknown node.')
            a,b=boxes[edge['from']],boxes[edge['to']]
            ca=((a[0]+a[2])/2,(a[1]+a[3])/2);cb=((b[0]+b[2])/2,(b[1]+b[3])/2)
            dx,dy=cb[0]-ca[0],cb[1]-ca[1]
            if dx==dy==0:raise ValueError('A schematic connection must join distinct nodes.')
            vertical=abs(dy)>=abs(dx)
            if vertical:
                start=[ca[0],a[3] if dy>0 else a[1]];end=[cb[0],b[1] if dy>0 else b[3]]
            else:
                start=[a[2] if dx>0 else a[0],ca[1]];end=[b[0] if dx>0 else b[2],cb[1]]
            eid=name+'-'+str(edge.get('id',f'edge-{i}'))
            # Orthogonal routes terminate on node borders, never inside boxes.
            if vertical and abs(start[0]-end[0])>1:
                mid=(start[1]+end[1])/2;route=[start,[start[0],mid],[end[0],mid],end]
            elif not vertical and abs(start[1]-end[1])>1:
                mid=(start[0]+end[0])/2;route=[start,[mid,start[1]],[mid,end[1]],end]
            else:route=[start,end]
            meaning=f"{panel.get('title','System')}: {edge.get('label','connection')} from {edge['from']} to {edge['to']}"
            add(eid,'stroke',route,purpose=meaning)
            if edge.get('directed',True):
                before=route[-2];length=math.dist(before,end);span=min(18,length*.65)
                tail=[end[k]+(before[k]-end[k])*span/length for k in (0,1)]
                add(eid+'-arrow','arrow',[tail,end],independent_vector=True,purpose=meaning)
            label=edge.get('label')
            if label and math.dist(start,end)<80:
                words=set(re.findall(r'[^\W_]+',str(label).casefold()))
                endpoints=[node for node in nodes if node['id'] in (edge['from'],edge['to'])]
                if words and any(words.issubset(set(re.findall(r'[^\W_]+',' '.join(_lines(node.get('lines',node.get('label',node['id'])))).casefold()))) for node in endpoints):
                    # A short port-to-port link has no room for duplicate text;
                    # its endpoint already names the quantity for the laser.
                    label=None
            if label:
                mid=[(start[k]+end[k])/2 for k in (0,1)]
                anchor=[mid[0]+12,mid[1]] if vertical else [mid[0],mid[1]-15]
                candidates=([{'point':mid,'align':'right'},{'point':mid,'align':'left'}] if vertical else
                            [{'point':[mid[0],min(a[1],b[1])-18],'align':'center'},
                             {'point':[mid[0],max(a[3],b[3])+18],'align':'center'}])
                add(eid+'-label','label',[anchor],text=str(label),label_target=mid,diagram_label_positions=candidates)
    return out


def expand_graph(spec):
    """Different physical axes get independent scales and explicitly named units."""
    out=[];prefix=spec['id'];paths=spec.get('paths',[])
    if not isinstance(paths,list) or not 1<=len(paths)<=12:raise ValueError('A graph needs 1–12 paths.')
    nodes=[p for path in paths for p in path.get('points',[])]
    if not nodes or not all(isinstance(p,list) and len(p)==2 and all(type(v) in (int,float) and math.isfinite(v) for v in p) for p in nodes):
        raise ValueError('Graph paths need finite mathematical coordinate pairs.')
    xspec,yspec=spec.get('x_axis',{}),spec.get('y_axis',{})
    if not xspec.get('label') or not yspec.get('label'):raise ValueError('Graph axes need physical quantity labels.')
    def domain(axis,values):
        explicit=axis.get('range')
        if explicit is not None:
            if not isinstance(explicit,list) or len(explicit)!=2 or not all(type(v) in (int,float) and math.isfinite(v) for v in explicit) or explicit[0]>=explicit[1]:raise ValueError('Invalid graph axis range.')
            return explicit
        low=min(0,min(values));high=max(values)
        if low==high:high=low+1
        return [low,high+(high-low)*.18]
    xs,ys=zip(*nodes);xr=domain(xspec,xs);yr=domain(yspec,ys)
    left,top,right,bottom=120,70,900,410
    def point(p):return [left+(p[0]-xr[0])/(xr[1]-xr[0])*(right-left),bottom-(p[1]-yr[0])/(yr[1]-yr[0])*(bottom-top)]
    def add(name,op,points,**fields):
        out.append({'id':f'{prefix}-{name}','op':op,'points':points,'diagram_component':True,
                    'diagram_layout_version':VERSION,'purpose':spec.get('purpose','physical-variable graph'),**fields})
    add('x-axis','arrow',[[left,bottom],[right+25,bottom]],independent_vector=True)
    add('y-axis','arrow',[[left,bottom],[left,top-20]],independent_vector=True)
    for name,axis,target,role in (('x',xspec,[right+25,bottom],'axis_x'),('y',yspec,[left,top-20],'axis_y')):
        label=str(axis['label'])+(f" ({axis['unit']})" if axis.get('unit') else '')
        add(name+'-label','label',[target],text=label,label_target=target,plot_label={'role':role})
        if axis.get('ticks') is True:
            lo,hi=xr if name=='x' else yr
            for i in range(5):
                value=lo+(hi-lo)*i/4
                p=point([value,yr[0]]) if name=='x' else point([xr[0],value])
                tick=[[p[0],p[1]-4],[p[0],p[1]+4]] if name=='x' else [[p[0]-4,p[1]],[p[0]+4,p[1]]]
                add(f'{name}-tick-{i}','stroke',tick)
                add(f'{name}-number-{i}','label',[p],text=f'{value:g}',label_target=p,plot_label={'role':f'tick_{name}'})
    for i,path in enumerate(paths):
        points=[point(p) for p in path['points']]
        name=str(path.get('id',f'path-{i}'));kind=path.get('op','stroke')
        kind={'line':'stroke','polyline':'stroke','arrow':'stroke'}.get(kind,kind)
        if kind not in ('stroke','curve') or len(points)<2:raise ValueError('Invalid graph path.')
        add(name,kind,points,style=path.get('style','solid'))
        if path.get('directed'):
            if kind=='curve':
                add(name+'-arrow','arrow',[],path=f'{prefix}-{name}',fraction=.5,length=24,independent_vector=True)
            else:
                a,b=points[len(points)//2-1:len(points)//2+1];norm=math.dist(a,b)
                if norm:
                    mid=[(a[k]+b[k])/2 for k in (0,1)];v=[(b[k]-a[k])/norm for k in (0,1)]
                    add(name+'-arrow','arrow',[[mid[k]-10*v[k] for k in (0,1)],[mid[k]+10*v[k] for k in (0,1)]],independent_vector=True)
        if path.get('label'):
            mid=points[len(points)//2]
            add(name+'-label','label',[[mid[0]+18,mid[1]-22]],text=str(path['label']),label_target=mid)
    return out
