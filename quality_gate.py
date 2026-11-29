"""Conservative pre-export checks and persistent, inspectable review evidence."""

import html
import ast
import json
import math
from pathlib import Path
import re
import notation


REVIEW_EXIT_CODE = 3
PROFILES = ("coordinate_distance_2d", "concave_mirror_minimum_separation")


class ReviewRequired(RuntimeError):
    pass


def issue(code, message, objects=()):
    return {"code": code, "message": message, "objects": list(objects)}


def _point(action):
    points = action.get("points", [])
    if not points:
        raise ValueError("Missing geometric coordinates.")
    if action.get("op") in ("ellipse", "rect"):
        return tuple((a+b)/2 for a,b in zip(points[0], points[1]))
    return tuple(points[0])


def _line(action):
    points = action.get("points", [])
    if len(points) < 2:
        raise ValueError("A required line or arrow is missing.")
    return tuple(points[0]), tuple(points[-1])


def _vector(a, b):
    return b[0]-a[0], b[1]-a[1]


def _dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def _unit(vector):
    norm = math.hypot(*vector)
    if not math.isfinite(norm) or norm < 1e-8:
        raise ValueError("A required geometric direction has zero length.")
    return tuple(value/norm for value in vector)


def _answer(text):
    if re.match(r"\s*\([A-Ea-e1-9]\)",text):
        raise ValueError("Answer choices cannot substitute for a stated final answer.")
    if re.search(r"\bzero\b", text, re.I) and re.search(r"\b(ans|answer|result|distance)\b|=",text,re.I):
        return 0.0
    values = re.findall(r"(?:=|≈)\s*([-+−]?\d+(?:\.\d+)?)\b", text)
    if not values:
        raise ValueError("The final answer is not an explicit numeric equality.")
    value=float(values[-1].replace("−", "-"))
    if not math.isfinite(value):
        raise ValueError("The displayed result is not finite.")
    return value


def _arithmetic(text, bindings):
    text=notation.display_math(text).replace("−","-").replace("×","*").replace("÷","/")
    text=text.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉","0123456789"))
    supers="⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻"
    text=re.sub(f"[{supers}]+",lambda m:"**("+m[0].translate(str.maketrans(supers,"0123456789+-"))+")",text)
    text=re.sub(r"√\s*([\[(])","sqrt(",text)
    text=re.sub(r"√\s*(\d+(?:\.\d+)?)",r"sqrt(\1)",text)
    text=text.replace("[","(").replace("]",")").replace("^","**")
    text=re.sub(r"\|([^|]+)\|",r"abs(\1)",text)
    text=re.sub(r"(?<=\d)(?=[A-Za-z])","*",text)
    tree=ast.parse(text.strip(),mode="eval")
    if len(list(ast.walk(tree)))>120:
        raise ValueError("Equation is outside the arithmetic verifier's complexity limit.")
    def value(node):
        if isinstance(node,ast.Expression):return value(node.body)
        if isinstance(node,ast.Constant) and type(node.value) in (int,float):return float(node.value)
        if isinstance(node,ast.Name) and node.id in bindings:return bindings[node.id]
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
            return value(node.operand)*(1 if isinstance(node.op,ast.UAdd) else -1)
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and len(node.args)==1 and not node.keywords:
            if node.func.id=="sqrt":return math.sqrt(value(node.args[0]))
            if node.func.id=="abs":return abs(value(node.args[0]))
        if isinstance(node,ast.BinOp):
            a,b=value(node.left),value(node.right)
            if not all(math.isfinite(v) and abs(v)<=1e12 for v in (a,b)):
                raise ValueError("Arithmetic operands exceed the verified range.")
            if isinstance(node.op,ast.Add):return a+b
            if isinstance(node.op,ast.Sub):return a-b
            if isinstance(node.op,ast.Mult):return a*b
            if isinstance(node.op,ast.Div):return a/b
            if isinstance(node.op,ast.Pow) and abs(b)<=12:return a**b
        raise ValueError("Equation contains an unsupported expression or undefined symbol.")
    answer=value(tree)
    if not isinstance(answer,(int,float)) or not math.isfinite(answer):
        raise ValueError("Equation has no finite real value.")
    return answer


def _equations(objects, bindings):
    problems=[]
    for name,action in objects.items():
        text=notation.display_math(action.get("text","")).replace("≈","=")
        if "=" not in text:
            continue
        for claim in re.split(r"[,;⇒→]",text):
            if "=" not in claim:
                continue
            claim=re.sub(r"^\s*(?:given|answer|ans|result)\s*:\s*","",claim,flags=re.I)
            claim=re.sub(r"\s+(?:units?|cm|mm|m)\.?\s*$","",claim,flags=re.I)
            parts=claim.split("=")
            try:
                values=[_arithmetic(part,bindings) for part in parts]
                if any(not math.isclose(values[0],v,rel_tol=1e-5,abs_tol=1e-6) for v in values[1:]):
                    raise ValueError("The equation or intermediate calculation is false for the question's values.")
            except (ValueError,SyntaxError,TypeError,ZeroDivisionError,OverflowError) as error:
                problems.append(issue("EQUATION_NOT_VERIFIED",str(error),[name]))
    return problems


def validate_science(plan, question, contract):
    """Check narrowly supported relationships against actual diagram coordinates.

    A contract is an interpretation supplied by a reviewer, not a proof of the
    interpretation. Missing or unsupported interpretations always require review.
    """
    objects = {action.get("id"): action for action in plan.get("actions", [])}
    problems = []
    profile = contract.get("profile") if isinstance(contract, dict) else None
    if profile not in PROFILES:
        return [issue("UNVERIFIED_SCOPE", "This question type has no implemented scientific verifier; human review is required.")]
    try:
        refs = contract["objects"]
        if not isinstance(refs,dict):
            raise ValueError("Scientific object references must form a mapping.")
        verified = set(refs.values())
        allowed_points = []
        scale = 1
        def obj(name):
            value = refs.get(name)
            if not isinstance(value, str) or value not in objects:
                raise ValueError(f"Missing diagram/answer reference: {name}.")
            return objects[value]
        answer = _answer(obj("answer").get("text", ""))
        if profile == "coordinate_distance_2d":
            wording=question.casefold()
            if (not all(word in wording for word in ("distance","between")) or
                    re.search(r"\b(midpoint|manhattan|taxicab|route|surface|sphere|along|if|provided)\b",wording)):
                raise ValueError("This verifier only covers unconstrained Euclidean distance between two explicit 2D points.")
            number = r"[-+−]?\d+(?:\.\d+)?"
            pairs = re.findall(rf"\(\s*({number})\s*,\s*({number})\s*\)", question)
            if len(pairs) != 2:
                raise ValueError("This verifier requires exactly two explicit 2D coordinate pairs in the question.")
            a,b = [tuple(float(v.replace("−", "-")) for v in pair) for pair in pairs]
            if not math.isclose(answer, math.dist(a,b), rel_tol=1e-6, abs_tol=1e-6):
                problems.append(issue("WRONG_DISTANCE", "The displayed distance does not equal the distance between the question's coordinates."))
            bindings={"x1":a[0],"y1":a[1],"x2":b[0],"y2":b[1],
                      "d":math.dist(a,b),"D":math.dist(a,b),"distance":math.dist(a,b)}
            x0,x1 = _line(obj("x_axis")); y0,y1 = _line(obj("y_axis"))
            ex,ey = _unit(_vector(x0,x1)), _unit(_vector(y0,y1))
            if abs(_dot(ex,ey)) > .03:
                raise ValueError("Coordinate axes are not perpendicular.")
            cross = ex[0]*ey[1]-ex[1]*ey[0]
            delta = _vector(x0,y0)
            t = (delta[0]*ey[1]-delta[1]*ey[0])/cross
            origin = tuple(x0[k]+t*ex[k] for k in (0,1))
            pa,pb = _point(obj("point_a")), _point(obj("point_b"))
            scales = []
            for point,coordinate in ((pa,a),(pb,b)):
                vector = _vector(origin,point)
                for axis,value in zip((ex,ey),coordinate):
                    projected = _dot(vector,axis)
                    if abs(value) > 1e-8:
                        scales.append(projected/value)
                    elif abs(projected)>2:
                        raise ValueError("A plotted point disagrees with its zero coordinate.")
            if not scales or min(scales)<=0 or max(scales)-min(scales)>.06*max(scales):
                raise ValueError("The plotted points do not share the coordinate axes' scale or direction.")
            scale=sum(scales)/len(scales)
            for coordinate,point in ((a,pa),(b,pb)):
                labels=[]
                for action in objects.values():
                    if action.get("op")!="label":
                        continue
                    printed=re.findall(rf"\(\s*({number})\s*,\s*({number})\s*\)",action.get("text",""))
                    if any(tuple(float(v.replace("−","-")) for v in pair)==coordinate for pair in printed):
                        labels.append(action)
                if not any(math.dist(_point(label),point)<2*scale for label in labels):
                    raise ValueError("A plotted point has no nearby label with the question's coordinates.")
            allowed_points=[origin,pa,pb,
                            tuple(origin[k]+a[0]*scale*ex[k]+b[1]*scale*ey[k] for k in (0,1)),
                            tuple(origin[k]+b[0]*scale*ex[k]+a[1]*scale*ey[k] for k in (0,1))]
        else:
            text = question.casefold()
            if not all(term in text for term in ("concave", "minimum", "distance", "real object", "real image")):
                raise ValueError("The question is outside the implemented real-object/real-image minimum-separation case.")
            if re.search(r"\b(if|provided|given|restricted|when|only|beyond|within|not|never|always)\b|[<>]", text):
                raise ValueError("Additional constraints on the mirror problem require human interpretation.")
            pole,focus,centre = (_point(obj(name)) for name in ("pole","focus","centre"))
            axis = _unit(_vector(pole,centre)); f = math.dist(pole,focus)
            scale=f
            ax0,ax1=_line(obj("axis"))
            axis_direction=_unit(_vector(ax0,ax1))
            if abs(axis[0]*axis_direction[1]-axis[1]*axis_direction[0])>.03:
                raise ValueError("The drawn principal axis does not agree with the focus/centre direction.")
            mirror=obj("mirror")
            if min(math.dist(pole,p) for p in mirror.get("points",[]))>.06*f:
                raise ValueError("The pole is not on the drawn mirror.")
            if f < 1 or abs(_dot(_vector(pole,focus),axis)-f)>.03*f:
                raise ValueError("The focus is not on the principal axis in front of the mirror.")
            if abs(math.dist(pole,centre)-2*f)>.06*f:
                raise ValueError("The centre of curvature is not at twice the focal distance.")
            ob,ot = _line(obj("object")); ib,it = _line(obj("image"))
            u,v = _dot(_vector(pole,ob),axis),_dot(_vector(pole,ib),axis)
            normal = (-axis[1],axis[0])
            oh,ih = _dot(_vector(ob,ot),normal),_dot(_vector(ib,it),normal)
            if min(u,v)<=f or abs(f*(1/u+1/v)-1)>.04:
                raise ValueError("Object/image positions do not satisfy the mirror equation for a real image.")
            if oh*ih>=0 or abs(abs(ih/oh)-v/u)>.08:
                raise ValueError("Image direction or size disagrees with mirror magnification.")
            if abs(u-2*f)>.06*f or abs(v-2*f)>.06*f or answer!=0:
                raise ValueError("The zero-separation witness must put both object and image at the centre of curvature.")
            rays = contract.get("rays", [])
            if not isinstance(rays,list) or not all(isinstance(ray,dict) for ray in rays):
                raise ValueError("Ray checks must be explicit incident/reflected object pairs.")
            if len({(ray.get("incident"),ray.get("reflected")) for ray in rays})<2:
                raise ValueError("At least two complete incident/reflected ray pairs are needed to validate this ray diagram.")
            hits=[]
            for ray in rays:
                verified.update((ray["incident"],ray["reflected"]))
                incident, reflected = objects[ray["incident"]],objects[ray["reflected"]]
                start,hit = _line(incident); hit2,end = _line(reflected)
                if max(math.dist(start,ot),math.dist(hit,hit2),math.dist(end,it))>.06*f:
                    raise ValueError("A ray does not connect the object, mirror and image at shared endpoints.")
                if abs(math.dist(centre,hit)-2*f)>.08*f:
                    raise ValueError("A ray hits a point inconsistent with the spherical mirror surface.")
                hits.append(hit)
                distances=[]
                for a,b in zip(mirror["points"],mirror["points"][1:]):
                    vector=_vector(a,b);length2=_dot(vector,vector)
                    t=max(0,min(1,_dot(_vector(a,hit),vector)/length2)) if length2 else 0
                    distances.append(math.dist(hit,tuple(a[k]+t*vector[k] for k in (0,1))))
                if not distances or min(distances)>.05*f:
                    raise ValueError("A reflected ray does not hit the drawn mirror path.")
                for action in (incident,reflected):
                    a,b=_line(action);direction=_unit(_vector(a,b))
                    if any(abs(_vector(a,p)[0]*direction[1]-_vector(a,p)[1]*direction[0])>.03*f for p in action["points"]):
                        raise ValueError("A light ray bends between the object, mirror or image.")
                incoming = _unit(_vector(start,hit)); n = _unit(_vector(centre,hit))
                expected = tuple(incoming[k]-2*_dot(incoming,n)*n[k] for k in (0,1))
                outgoing = _unit(_vector(hit2,end))
                if _dot(expected,outgoing)<math.cos(math.radians(5)):
                    raise ValueError("A reflected ray violates the law of reflection.")
            if max(math.dist(a,b) for a in hits for b in hits)<.02*f:
                raise ValueError("The two ray pairs are duplicate paths at the same mirror point.")
            bindings={"f":1,"u":u/f,"v":v/f,"d":abs(u-v)/f,"dmin":0}
            for name,action in objects.items():
                if re.search(r"\b[uv]\s*=\s*[-+]?\d+(?:\.\d+)?\s*(?:[,;]|$)",action.get("text","")):
                    problems.append(issue("MIRROR_UNITS_UNKNOWN","A numeric object/image distance is not grounded in a given focal length.",[name]))
        problems.extend(_equations(objects,bindings))
        for name,action in objects.items():
            if name in verified or action.get("op") in ("write","label") or action.get("presentation_zone")=="separator":
                continue
            points=action.get("points",[])
            if profile=="coordinate_distance_2d" and points:
                if action.get("op")=="ellipse" and min(math.dist(_point(action),p) for p in allowed_points)<.08*scale:
                    continue
                if action.get("op") in ("stroke","arrow") and all(min(math.dist(point,p) for p in allowed_points)<.08*scale for point in (points[0],points[-1])):
                    continue
            if action.get("op")=="stroke" and len(points)==2 and math.dist(*points)<.25*scale:
                continue
            problems.append(issue("UNVERIFIED_GEOMETRY","A diagram object is outside the implemented scientific contract.",[name]))
    except (ValueError,KeyError,TypeError,IndexError,ZeroDivisionError,OverflowError) as error:
        problems.append(issue("SCIENCE_NOT_VERIFIED", str(error)))
    return problems


def _coverage(intervals, start, end):
    spans=sorted((max(start,a),min(end,b)) for a,b in intervals if b>start and a<end)
    covered=0
    cursor=start
    for a,b in spans:
        covered+=max(0,b-max(a,cursor))
        cursor=max(cursor,b)
    return covered/max(.001,end-start)


def inspect_render(board, plan, timeline, transcript, duration):
    problems = [issue("TIMELINE", value) for value in timeline.issues]
    indices = {index:action for _,index,action in timeline.events}
    rendered = getattr(board,"rendered_marks",{})
    for _,index,action in timeline.events:
        if action["op"] in ("write","label","stroke","arrow","ellipse","rect"):
            if action.get("presentation_zone")=="separator":
                continue
            if index not in rendered:
                problems.append(issue("MISSING_MARK","A planned annotation did not render.",[action.get("id",str(index))]))
    regions = []
    width,height = board.background.size
    for index,rows in board.written_regions.items():
        action = indices.get(index,{})
        for row in rows:
            text = row["text"]
            name = action.get("id",str(index))
            if re.search(r"\\|(?:Rightarrow|rightarrow|Leftarrow|\\frac|\\text)",text):
                problems.append(issue("RAW_NOTATION","Unrendered equation notation is visible.",[name]))
            if re.search(r"=\s*[-+]?\d+(?:\.\d+)?\s+[-+]?\d+(?:\.\d+)?\s*$",text):
                problems.append(issue("AMBIGUOUS_RESULT","An equation ends with adjacent unexplained numeric results.",[name]))
            if row["size"] < 16*height/720:
                problems.append(issue("SMALL_TEXT","Text is too small for the output resolution.",[name]))
            box = (row["x"],row["y"],row["x"]+row["positions"][-1],row["y"]+row["size"]+4)
            zone = action.get("presentation_zone")
            boundary = getattr(board,"presentation_regions",{}).get(zone,(0,0,width,height))
            if zone=="panel_title":
                boundary=(0,0,width,height)
            if any((box[0]<boundary[0]-3,box[1]<boundary[1]-3,box[2]>boundary[2]+3,box[3]>boundary[3]+3)):
                problems.append(issue("TEXT_OUTSIDE_REGION","Text leaves its reserved slide area.",[name]))
            regions.append((index,name,box,row["start"],row["until"] or duration))
    for i,(index,name,a,start,end) in enumerate(regions):
        for other,other_name,b,begin,stop in regions[i+1:]:
            if (index==other or start>=stop or begin>=end or
                    a==b and board.written_regions.get(index) is board.written_regions.get(other)):
                continue
            overlap=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
            if overlap> .12*min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])):
                problems.append(issue("TEXT_OVERLAP","Two visible labels or equations overlap.",[name,other_name]))
    if plan.get("diagram_required") and not getattr(board,"rendered_paths",{}):
        problems.append(issue("DIAGRAM_MISSING","The required diagram has no rendered geometry."))
    reading_end=plan.get("reading_end")
    explanation_start=transcript[reading_end-1]["offsets"]["to"]/1000 if type(reading_end)is int and 1<=reading_end<=len(transcript) else 0
    if duration-explanation_start>3 and not board.reference_pointers:
        problems.append(issue("LASER_MISSING","There is no grounded explanation pointer track."))
    elif duration-explanation_start>3 and _coverage(
            [(p.get("start",0),p.get("end",0)) for p in board.reference_pointers],explanation_start,duration)<.5:
        problems.append(issue("LASER_GAPS","Grounded explanation pointers cover less than half of the explanation; inspect the missing references."))
    if explanation_start>3 and not board.reading_lasers:
        problems.append(issue("READING_LASER_MISSING","Question reading has no aligned laser targets."))
    elif explanation_start>3 and _coverage(
            [(p[3],p[3]+p[4]) for p in board.reading_lasers],0,explanation_start)<.5:
        problems.append(issue("READING_LASER_GAPS","Aligned reading laser targets cover less than half of the question-reading span."))
    for _,index,action in timeline.events:
        if action["op"] not in ("write","label","stroke","arrow","ellipse","rect"):
            continue
        mark=rendered.get(index)
        last=action.get("end_chunk")
        if mark and type(last)is int and 1<=last<=len(transcript) and "deferred_from_reading" not in action:
            if mark["ready"]>transcript[last-1]["offsets"]["to"]/1000+.2:
                problems.append(issue("LATE_REVEAL","An annotation finishes after its supporting speech span.",[action.get("id",str(index))]))
    bad=[entry for entry in transcript if entry.get("unreliable") and entry["offsets"]["to"]-entry["offsets"]["from"]>=500]
    if bad:
        problems.append(issue("UNCLEAR_SPEECH",f"{len(bad)} speech intervals cannot supply reliable synchronization cues."))
    unique = {(p["code"],p["message"],tuple(p["objects"])):p for p in problems}
    return list(unique.values())


def write_review(output, board, timeline, transcript, duration, problems, audit, inputs=None):
    output=Path(output)
    folder=output.with_name(output.stem+"-review")
    folder.mkdir(parents=True,exist_ok=True)
    starts=sorted(start for start,_,action in timeline.events if action["op"] in ("write","label","stroke","arrow","ellipse","rect"))
    times={min(duration-.01,max(0,duration*.08)),max(0,duration-.01)}
    if starts:
        for fraction in (0,.25,.5,.75,1):
            times.add(min(duration-.01,starts[min(len(starts)-1,int((len(starts)-1)*fraction))]+1))
    frames=[]
    for index,at in enumerate(sorted(times)):
        path=folder/f"frame-{index+1}.png";board.frame(at).save(path)
        frames.append({"time":round(at,3),"file":path.name})
    status="needs_review" if problems else "passed"
    report={"status":status,"scope":"automated checks; not a guarantee for arbitrary questions",
            "issues":problems,"scientific_review":audit,"frames":frames,"inputs":inputs or {}}
    json_path=output.with_name(output.stem+"-review.json")
    json_path.write_text(json.dumps(report,ensure_ascii=False,indent=2))
    title="Needs review — final video not exported" if problems else "Automated checks passed"
    details="".join(f"<li><strong>{html.escape(p['code'])}</strong>: {html.escape(p['message'])} "
                    f"{html.escape(', '.join(map(str,p['objects'])))}</li>" for p in problems)
    pictures="".join(f'<figure><img src="{html.escape(folder.name)}/{f["file"]}"><figcaption>{f["time"]:.2f} s</figcaption></figure>' for f in frames)
    page=f'''<!doctype html><meta charset="utf-8"><title>Lesson review</title>
<style>body{{font:16px system-ui;max-width:1400px;margin:30px auto;padding:0 24px;color:#172e53}}li{{margin:12px 0}}img{{width:100%;border:1px solid #ccd5df}}figure{{margin:24px 0}}pre{{white-space:pre-wrap;background:#f3f6fa;padding:20px}}h1{{color:{'#a52f31' if problems else '#00675c'}}}</style>
<h1>{title}</h1><p>These are the actual rendered frames. A supported scientific contract and independent review are required before automatic export. Passing automated checks does not guarantee correctness for every question.</p>
<ul>{details}</ul><h2>Scientific review</h2><pre>{html.escape(json.dumps(audit,ensure_ascii=False,indent=2))}</pre><h2>Rendered evidence</h2>{pictures}'''
    html_path=output.with_name(output.stem+"-review.html");html_path.write_text(page)
    return report,html_path
