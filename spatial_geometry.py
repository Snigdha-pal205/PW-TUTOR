"""Project explicit 3D vertices, edges and markers into stable 2D diagram objects."""
import math

VERSION = 1


def expand_wireframe(spec):
    vertices=spec.get('vertices',[]);markers=spec.get('markers',[]);edges=spec.get('edges',[])
    if not isinstance(vertices,list) or not 1<=len(vertices)<=32:
        raise ValueError('wireframe3d needs 1–32 vertices with id and xyz.')
    if not isinstance(markers,list) or len(markers)>64 or not isinstance(edges,list) or len(edges)>96:
        raise ValueError('wireframe3d markers and edges must be bounded arrays.')
    xyz={}
    for item in vertices+markers:
        name=item.get('id');point=item.get('xyz')
        if not isinstance(name,str) or not name or name in xyz:
            raise ValueError('3D points need unique, nonempty IDs.')
        if not isinstance(point,list) or len(point)!=3 or not all(type(n) in (int,float) and math.isfinite(n) for n in point):
            raise ValueError('Each 3D point needs three finite coordinates in xyz.')
        xyz[name]=point
    view=spec.get('view',{})
    azimuth=view.get('azimuth',35);elevation=view.get('elevation',22)
    if not all(type(n) in (int,float) and math.isfinite(n) for n in (azimuth,elevation)):
        raise ValueError('The 3D view angles must be finite numbers.')
    a,e=math.radians(azimuth),math.radians(elevation)
    def project(p):
        x,y,z=p
        return [x*math.cos(a)-z*math.sin(a),-y*math.cos(e)+(x*math.sin(a)+z*math.cos(a))*math.sin(e)]
    projected={name:project(p) for name,p in xyz.items()}
    xs,ys=zip(*projected.values());xmin,xmax=min(xs),max(xs);ymin,ymax=min(ys),max(ys)
    if max(xmax-xmin,ymax-ymin)<1e-9:raise ValueError('The 3D structure has no visible extent.')
    scale=min(760/max(1e-9,xmax-xmin),350/max(1e-9,ymax-ymin))
    def screen(name):
        x,y=projected[name];return [500+(x-(xmin+xmax)/2)*scale,250+(y-(ymin+ymax)/2)*scale]
    prefix=spec['id'];out=[]
    def add(name,op,points,**fields):
        out.append({'id':f'{prefix}-{name}','op':op,'points':points,
                    'diagram_component':True,'preserve_aspect':True,'spatial_layout_version':VERSION,
                    'purpose':spec.get('purpose','3D spatial structure'),**fields})
    for i,edge in enumerate(edges):
        if isinstance(edge,list) and len(edge)==2:edge={'from':edge[0],'to':edge[1]}
        start,end=edge.get('from'),edge.get('to')
        if start not in xyz or end not in xyz:raise ValueError('A 3D edge refers to an unknown vertex.')
        add(str(edge.get('id',f'edge-{i}')),'arrow' if edge.get('directed') else 'stroke',
            [screen(start),screen(end)],style=edge.get('style','solid'),independent_vector=True)
    # Markers are supplied as mathematical locations, not inferred from a topic name.
    points=[p for p in vertices if p.get('show',False)]+markers
    for item in points:
        name=item['id'];x,y=screen(name);radius=item.get('radius',9)
        if type(radius) not in (int,float) or not math.isfinite(radius) or not 2<=radius<=35:
            raise ValueError('A 3D marker radius must be between 2 and 35 drawing units.')
        add(name,'ellipse',[[x-radius,y-radius],[x+radius,y+radius]],
            style=item.get('style','solid'),guide=item.get('hidden',False),
            purpose=item.get('purpose',item.get('label',name)))
        if item.get('label'):
            add(name+'-label','label',[[x+18,y-18]],text=str(item['label']),label_target=[x,y],
                purpose=item.get('purpose',str(item['label'])))
    return out
