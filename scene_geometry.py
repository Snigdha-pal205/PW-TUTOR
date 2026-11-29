"""Resolve generated diagram objects and their shared geometric relationships."""

import math


SCENE_PROMPT = """Design the complete explanatory diagram for this lesson before
choosing animation timings. Use the question image and the entire narration.
Return JSON with actions containing named diagram objects, and issues listing
uncertain relationships. Every object needs id, op, purpose (what it teaches),
and covers (the IDs of content-inventory diagram items it represents).
Design the FINISHED diagram from the complete inventory before any timing.
Include the details that support the reasoning: labels, named points, directions,
measurements, angle marks, auxiliary construction, connections and distinct states
when the question and transcript support them. Each inventory detail must be
covered by at least one object. A single large outline cannot cover missing
labels, direction markers or construction details.
An empty actions array is valid only when the inventory requires no diagram.
Use only stroke, curve, arrow, ellipse, rect, label and molecule.
Use one shared coordinate system, 1000 wide by 500 high. Leave room for labels.
Use style "dashed" for auxiliary construction where that distinction helps.
Use guide true for secondary construction paths. Keep labels and letter symbols
consistent with the written solution. Do not simplify away small but important
details just to minimize the number of objects.
No timestamps or phrase numbers in this design stage.

Points can be [x,y] or {"ref":"object-id","anchor":"center","offset":[dx,dy]}.
Available anchors are start, end, center, top, bottom, left and right.
A referenced object must occur earlier in the actions array.
For strokes/polygons use points in their connected order. Close closed outlines
by repeating the first point. For curves use 4, 7 or 10 cubic control points.
For rectangles and ellipses use opposite corners. Labels have one point and text.
An arrow may use points directly, or origin plus direction and length.
origin is a point or reference. direction is a numeric [dx,dy] vector or
{"parallel_to":"object-id","reverse":false} or
{"perpendicular_to":"object-id","reverse":false}.
length is positive. The compiler normalizes the direction and computes its tip.
Molecules use atoms [{id,label,point:[x,y]}] and bonds [[id,id,order]].

Identify the actual objects, physical connections and geometric relationships.
Attach an arrow to the object it acts on. Preserve exact shared endpoints.
Use several named paths for complex structures. Avoid generic prose diagrams
when the explanation depends on a spatial arrangement.
Only include geometry justified by the question or explanation.
Return actions [] if a diagram adds no useful information.
"""


def normalize_scene_ids(objects):
    """Supply bookkeeping IDs without changing model-generated geometry."""
    if not isinstance(objects, list):
        return objects

    def identifier(value):
        if isinstance(value, str) and value.strip():
            return value.strip()
        if type(value) is int:
            return str(value)
        return None

    reserved = {name for item in objects if isinstance(item, dict)
                if (name := identifier(item.get("id"))) is not None}

    def references(value):
        if isinstance(value, list):
            return [references(item) for item in value]
        if not isinstance(value, dict):
            return value
        return {key: (identifier(item) if identifier(item) is not None else item)
                if key in ("ref", "path", "parallel_to", "perpendicular_to")
                else references(item) for key, item in value.items()}

    normalized = []
    for index, raw in enumerate(objects, 1):
        if not isinstance(raw, dict):
            normalized.append(raw)
            continue
        item = references(raw)
        name = identifier(raw.get("id"))
        if name is None:
            base = f"scene-object-{index}"
            name = base
            suffix = 2
            while name in reserved:
                name = f"{base}-{suffix}"
                suffix += 1
            reserved.add(name)
        item["id"] = name
        normalized.append(item)
    return normalized


def normalize_scene_operations(objects):
    """Accept equivalent primitive spellings, not invented scientific templates."""
    aliases={'line':'stroke','polyline':'stroke','rectangle':'rect','circle':'ellipse','text':'label',
             'wireframe':'wireframe3d','wireframe_3d':'wireframe3d','wireframe-3d':'wireframe3d','svg_diagram':'svg'}
    if not isinstance(objects,list):return objects
    result=[]
    for raw in objects:
        if not isinstance(raw,dict):result.append(raw);continue
        item=dict(raw);op=item.get('op')
        if isinstance(op,str):item['op']=aliases.get(op.strip().lower(),op.strip().lower())
        children=next((item[field] for field in ('actions','objects','primitives')
                       if isinstance(item.get(field),list)),None)
        if (item.get('op') in ('group','spatial','scene','diagram') and children is not None
                and not any(field in item for field in ('transform','scale','translate','rotation'))
                and all(isinstance(child,dict) and 'op' in child for child in children)):
            result.extend(normalize_scene_operations(children));continue
        known=('stroke','curve','arrow','ellipse','rect','label','molecule','coordinate_plot','graph','schematic','wireframe3d','svg')
        vertices=item.get('vertices')
        if (item.get('op') not in known and isinstance(vertices,list) and vertices
                and all(isinstance(v,dict) and isinstance(v.get('xyz'),list) and len(v['xyz'])==3 for v in vertices)
                and isinstance(item.get('edges'),list)):
            item['op']='wireframe3d'
        result.append(item)
    return result


def resolve_scene(objects):
    """Compile a model-generated scene without topic-specific geometry."""
    resolved = {}
    issues = []
    if not isinstance(objects, list):
        return {}, ["The diagram scene must contain an array of objects."]
    objects = normalize_scene_ids(normalize_scene_operations(objects))
    from diagram_primitives import combine_schematics
    objects = combine_schematics(objects)
    expanded = []
    for raw in objects:
        compiled_svg = False
        if isinstance(raw,dict) and raw.get('op')=='svg' and raw.get('svg_component') and raw.get('svg_file'):
            from pathlib import Path
            import pipeline_cache
            candidate=Path(raw['svg_file']).resolve()
            allowed=(pipeline_cache.ROOT/'svg-render').resolve()
            compiled_svg=candidate.parent==allowed and candidate.suffix=='.png' and candidate.is_file()
        if isinstance(raw, dict) and not compiled_svg and raw.get("op") in ("coordinate_plot","schematic","graph","wireframe3d","svg"):
            try:
                from coordinate_plot import expand_plot
                from diagram_primitives import expand_schematic,expand_graph
                from spatial_geometry import expand_wireframe
                from svg_diagram import expand_svg
                factory={"coordinate_plot":expand_plot,"schematic":expand_schematic,"graph":expand_graph,'wireframe3d':expand_wireframe,'svg':expand_svg}[raw['op']]
                expanded.extend(factory(raw))
            except (ValueError,TypeError,KeyError,AttributeError,OverflowError) as error:
                issues.append(f"Diagram {raw.get('id')!r} ({raw.get('op')}): {error}")
        else:
            expanded.append(raw)
    objects = expanded

    def point(value):
        if isinstance(value, list) and len(value) == 2:
            if all(type(n) in (int, float) and math.isfinite(n) for n in value):
                return value[:]
            raise ValueError("Coordinates must be finite numbers.")
        if not isinstance(value, dict) or not isinstance(value.get("ref"), str):
            raise ValueError("A diagram point has no coordinates or object reference.")
        target = resolved.get(value["ref"])
        if target is None or not target.get("points"):
            raise ValueError("A diagram point references an unavailable object.")
        points = target["points"]
        xs, ys = zip(*points)
        center = [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2]
        anchors = {
            "start": points[0], "end": points[-1], "center": center,
            "top": [center[0], min(ys)], "bottom": [center[0], max(ys)],
            "left": [min(xs), center[1]], "right": [max(xs), center[1]],
        }
        anchor_name = value.get("anchor", "center")
        anchor = anchors.get(anchor_name) if isinstance(anchor_name, str) else None
        if anchor is None:
            raise ValueError("A diagram point uses an unknown anchor.")
        offset = point(value.get("offset", [0, 0]))
        return [a + b for a, b in zip(anchor, offset)]

    for raw in objects[:192]:
        name = raw.get("id") if isinstance(raw, dict) else None
        try:
            if not isinstance(name, str) or not name.strip() or name in resolved:
                raise ValueError("Diagram objects need unique, nonempty IDs.")
            op = raw.get("op")
            if op not in ("stroke", "curve", "arrow", "ellipse", "rect", "label", "molecule", "svg"):
                raise ValueError(f"Unsupported diagram operation {op!r}. Use svg for a complete freeform diagram; legacy stroke, curve, arrow, ellipse, rect, label, molecule, coordinate_plot, graph, schematic and wireframe3d are also supported. A scientific topic name or 'spatial' is not a drawing operation.")
            item = {key: raw[key] for key in ("id", "op", "text", "atoms", "bonds", "purpose", "covers", "style", "guide", "independent_vector", "plot_component", "plot_layout_version", "plot_label", "diagram_component", "diagram_layout_version", "diagram_lines", "diagram_text_box", "diagram_label_positions", "preserve_aspect", "spatial_layout_version", "svg_component", "svg_target", "svg_file", "svg_focus", "svg_function_graphs")
                    if key in raw}
            item["covers"] = [value for value in raw.get("covers", [])
                              if isinstance(value, str)] if isinstance(raw.get("covers", []), list) else []
            if op == "molecule":
                resolved[name] = item
                continue
            if op == "arrow" and isinstance(raw.get("path"), str):
                source = resolved.get(raw["path"])
                if not source or len(source.get("points", [])) < 2:
                    raise ValueError("An arrow references an unavailable path.")
                fraction = raw.get("fraction", .5)
                length = raw.get("length", 30)
                if (type(fraction) not in (int, float) or not 0 <= fraction <= 1
                        or type(length) not in (int, float) or not 0 < length <= 200):
                    raise ValueError("A path arrow needs a valid fraction and length.")
                path = source["points"]
                if source["op"] == "curve":
                    segments = (len(path) - 1) // 3
                    segment = min(segments - 1, int(fraction * segments))
                    t = fraction * segments - segment
                    a, b, c, d = path[segment * 3:segment * 3 + 4]
                    origin = [(1-t)**3*a[k]+3*(1-t)**2*t*b[k]+3*(1-t)*t*t*c[k]+t**3*d[k] for k in (0,1)]
                    vector = [3*(1-t)**2*(b[k]-a[k])+6*(1-t)*t*(c[k]-b[k])+3*t*t*(d[k]-c[k]) for k in (0,1)]
                else:
                    distances = [math.dist(a,b) for a,b in zip(path,path[1:])]
                    distance = sum(distances) * fraction
                    for segment, span in enumerate(distances):
                        if distance <= span or segment == len(distances)-1:
                            break
                        distance -= span
                    a, b = path[segment:segment+2]
                    t = distance / span if span else 0
                    origin = [a[k]+t*(b[k]-a[k]) for k in (0,1)]
                    vector = [b[k]-a[k] for k in (0,1)]
                norm = math.hypot(*vector)
                if norm == 0:
                    raise ValueError("A path arrow has no tangent at its selected position.")
                direction = -1 if raw.get("reverse") is True else 1
                points = [[origin[k]+sign*direction*length*vector[k]/norm/2 for k in (0,1)] for sign in (-1,1)]
            elif op == "arrow" and "origin" in raw:
                origin = point(raw["origin"])
                direction = raw.get("direction")
                if isinstance(direction, dict):
                    perpendicular = "perpendicular_to" in direction
                    reference = direction.get("perpendicular_to" if perpendicular else "parallel_to")
                    source = resolved.get(reference) if isinstance(reference, str) else None
                    if source is None or len(source.get("points", ())) < 2:
                        raise ValueError("Arrow direction references an unavailable path.")
                    a, b = source["points"][:2]
                    vector = [b[0] - a[0], b[1] - a[1]]
                    if perpendicular:
                        vector = [-vector[1], vector[0]]
                    if direction.get("reverse") is True:
                        vector = [-n for n in vector]
                else:
                    vector = point(direction)
                norm = math.hypot(*vector)
                length = raw.get("length")
                if norm == 0 or type(length) not in (int, float) or not math.isfinite(length) or length <= 0:
                    raise ValueError("An arrow needs a nonzero direction and positive length.")
                points = [origin, [a + length * b / norm for a, b in zip(origin, vector)]]
            else:
                values = raw.get("points", raw.get("point"))
                if (isinstance(values, list) and len(values) % 2 == 0
                        and values and all(type(value) in (int, float) for value in values)):
                    values = [values[index:index + 2] for index in range(0, len(values), 2)]
                # Vision models commonly return a single label as [x,y].
                # Both spellings describe exactly the same geometric point.
                if op == "label" and (
                        isinstance(values, dict) or isinstance(values, list) and len(values) == 2
                        and all(type(value) in (int, float) for value in values)):
                    values = [values]
                if not isinstance(values, list) or not 1 <= len(values) <= 32:
                    raise ValueError("A diagram object has no usable points.")
                points = [point(value) for value in values]
            required = 1 if op == "label" else 2
            if len(points) < required or (op == "curve" and len(points) not in (4, 7, 10)):
                raise ValueError("The diagram object has an invalid number of points.")
            if any(not 0 <= x <= 1000 or not 0 <= y <= 500 for x, y in points):
                raise ValueError("The diagram object extends outside its drawing area.")
            item.update(points=points, illustration=True)
            if op == "label" and raw.get("label_target") is not None:
                item["label_target"] = point(raw["label_target"])
            resolved[name] = item
        except ValueError as error:
            issues.append(f"Diagram object {name!r}: {error}")
    return resolved, issues


def stabilize_path_arrows(objects):
    """Snap linked arrows while preserving their original location and heading."""
    result = normalize_scene_ids(objects)
    resolved, _ = resolve_scene(result)
    for item in result:
        if item.get("op") != "arrow" or not isinstance(item.get("path"), str):
            continue
        values = item.get("points")
        if (isinstance(values, list) and len(values) == 4
                and all(type(value) in (int, float) for value in values)):
            values = [values[:2], values[2:]]
        if not (isinstance(values, list) and len(values) == 2
                and all(isinstance(point, list) and len(point) == 2 for point in values)):
            continue
        a, b = values
        if not all(type(value) in (int, float) for point in values for value in point):
            continue
        center = [(a[k]+b[k])/2 for k in (0,1)]
        length = math.dist(a,b)
        bound = resolved.get(item["id"])
        if not bound or length == 0:
            continue
        tail, tip = bound["points"]
        linked_center = [(tail[k]+tip[k])/2 for k in (0,1)]
        if math.dist(center,linked_center) > length:
            source = resolved.get(item["path"], {})
            candidates = []
            if source.get("op") == "stroke" and len(source.get("points", [])) == 2:
                reference = [source["points"][1][k]-source["points"][0][k] for k in (0,1)]
                for name, candidate in resolved.items():
                    points = candidate.get("points", [])
                    if candidate.get("op") != "stroke" or len(points) != 2:
                        continue
                    p, q = points
                    vector = [q[k]-p[k] for k in (0,1)]
                    norm2 = sum(value*value for value in vector)
                    if not norm2 or abs(reference[0]*vector[1]-reference[1]*vector[0]) > .01*math.hypot(*reference)*math.sqrt(norm2):
                        continue
                    fraction = max(0,min(1,sum((center[k]-p[k])*vector[k] for k in (0,1))/norm2))
                    projected = [p[k]+fraction*vector[k] for k in (0,1)]
                    candidates.append((math.dist(center,projected),name,fraction))
            closest = min(candidates) if candidates else None
            if closest is not None and closest[0] <= length:
                item["path"],item["fraction"] = closest[1:]
            else:
                item.pop("path",None)
                continue
            refreshed, _ = resolve_scene(result)
            bound = refreshed.get(item["id"])
            if not bound:
                continue
            tail, tip = bound["points"]
        heading = [b[k]-a[k] for k in (0,1)]
        tangent = [tip[k]-tail[k] for k in (0,1)]
        dot = sum(heading[k]*tangent[k] for k in (0,1))
        if dot < -.05*length*math.hypot(*tangent):
            item["reverse"] = not (item.get("reverse") is True)
    return result
