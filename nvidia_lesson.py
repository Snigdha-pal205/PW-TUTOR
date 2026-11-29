"""Design diagram geometry, bind it to speech, and plan the NVIDIA pointer track."""

import json
import re
import time

import semantic
from notation import plain_math
import pipeline_cache
from coordinate_plot import LAYOUT_VERSION, ground_plot
from diagram_primitives import VERSION as DIAGRAM_VERSION,representation_issues

from lesson_director import compile_candidate, evidence_text, messages, review_frames
from reference_track import compile_references, plan_references
from scene_geometry import normalize_scene_ids, normalize_scene_operations, resolve_scene, stabilize_path_arrows
from spatial_geometry import VERSION as SPATIAL_VERSION
from svg_diagram import VERSION as SVG_VERSION, empty_svg
from speech_evidence import anchor_time, resolve_cue


DESIGN = """Design the FINISHED explanatory diagram from the question image and entire narration.
First establish the actual mathematical or physical relationships. Draw those
relationships as one self-contained SVG; do not select a drawing template from a
list of topics. A droplet needs a droplet contour, apparatus needs its physical
parts, and a graph needs the actual stated relationship, not a guessed polygon.
Use arbitrary SVG paths, curves, arcs, polygons and groups as appropriate. Simple
rectangles or circles are appropriate only when they represent the intended object.
Do not force a diagram onto a calculation that has no useful visual explanation.
Return compact JSON only, in this exact response structure:
{"diagram_kind":"short description or none","reason":"what the drawing teaches",
 "actions":[{"id":"diagram","op":"svg","purpose":"what this diagram teaches",
 "svg":"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1000 500'>...</svg>",
 "objects":[{"id":"visible-element-id","purpose":"specific part the laser can refer to"}]}],
 "issues":[]}
Return actions [] when no added diagram is useful or an existing printed diagram
already fully explains the relevant relationships. Otherwise use exactly one SVG
action containing the entire finished diagram and its attached labels. The op is
svg, regardless of the scientific topic. Never return legacy point-array actions.

DRAWING CONTRACT
- SVG is transparent, 1000 wide by 500 high. All visible geometry and labels must
  fit with at least 20 units of padding. Use the available area generously, with
  readable labels (font-size 28 or larger) and strokes normally 3 to 5 units.
- Use dark navy #20395a and teal #087f82 on a white teaching slide. Use light,
  restrained fills only where useful. Do not add a background, title, divider,
  legend of drawing operations or a second solution panel.
- All labels stay attached to the intended object. Place a point's name next to
  THAT point, never next to an auxiliary corner. Preserve named given points.
  Unnamed construction points do not become extra givens. Avoid duplicated labels.
- For a function graph, DO NOT estimate SVG Bezier control points. Use a named
  empty g with attributes data-function="expression", data-variable="x",
  data-domain="lower upper", data-x-label="quantity + unit", data-y-label="quantity + unit".
  The renderer computes its curve, numeric ticks, axis scales and zero markers.
  Write the actual explicit expression using numbers, the named variable, + - * /
  **, parentheses, pi, e, sin, cos, tan, exp, log, log10, sqrt, sinh, cosh, tanh, fabs.
  Derive this expression from the question/explanation (differentiate first if
  graphing velocity from displacement). Choose a useful finite domain. Do not
  include manually drawn axes, ticks, a second curve or answer text for that graph.
  List the g id in objects; additional curve and zero targets are computed.
- For coordinate geometry derive screen positions from the question coordinates
  using ONE uniform scale and consistent origin; ticks and labels must match it.
  For physical-variable graphs choose axes with the actual physical quantities;
  sample or derive the stated relation mathematically. Check endpoints, roots,
  extrema, signs and units. Do not invent numbers for qualitative relationships.
- Draw actual contours and connected parts. Check shared endpoints, arrow direction,
  mirror/ray angles, spatial projection and front/hidden edges against the science.
  Put comparisons in separated panels inside the SAME SVG. Never depict a false
  answer option as an established fact. Do not simplify away essential structure.
- Draw paths with valid SVG d commands (M L H V C S Q T A Z). There is no fixed
  number of Bezier control points for the complete drawing. Use markers or explicit
  arrowheads oriented along the actual path tangent; no detached arrowheads.
- Give each meaningful visible component a unique SVG id, normally on a g, path,
  circle, polygon or text. List 1 to 48 meaningful teaching components in objects.
  Each listed id MUST exist and have visible ink. Its purpose explains the physical
  meaning, including values when useful, so the laser can identify it in speech.
  Do not list defs, markers or invisible objects as teaching components.
- Allowed SVG elements: svg, g, defs, path, rect, circle, ellipse, line, polyline,
  polygon, text, tspan, marker, linearGradient, radialGradient, stop, clipPath,
  title, desc. Use presentation attributes and local url(#id) references only.
  No scripts, event handlers, external resources, raster images, foreignObject,
  style elements, HTML, LaTeX source, filters or embedded fonts.
- The diagram contains spatial geometry and attached labels ONLY. Formula,
  substitutions, calculation and final result belong to the existing writing
  stage. No timings, spoken cues or animation construction in this stage.
- Verify the finished drawing against the original question and full explanation.
  If information is uncertain, state the uncertainty in issues; do not invent it.
"""


PLAN = """Return a compact JSON lesson from the whole question image and narration:
{"diagram_required":true,"reading_end":0,"actions":[...],"issues":[]}.

Distinguish a false answer option from an established fact. Never illustrate a
false statement as the correct scientific model. Reading the question and its
options uses the laser; begin written solution steps after this reading.
First prepare the complete correct diagram, then anchor the written working to
the spoken words. Use the supplied background as the teaching surface.
The finished diagram is displayed in full from the first video frame. Diagram
objects need stable IDs and geometry, but NO drawing cues or speech deadlines.
Do not try to animate their construction. Return their existing IDs unchanged.
Every WRITE action needs a unique string id, op, chunk (1-based phrase), cue (a short
EXACT quote from that phrase), and end_chunk (the phrase by which its pen stroke
finishes). Python finds the word timestamps. Do not count words or invent times. reading_end is the last phrase
reading the question, or 0. Reuse exact endpoints for connected objects.

The supplied diagram and its named laser targets are already compiled. Return
existing diagram IDs only, without op, points or geometry. Do not add primitives,
labels, substitute circles/boxes, or recreate its contours in this timing stage.
The only new actions in this stage are op:write for the solution. If the supplied
diagram is empty, do not invent another one here. Set diagram_required according
to whether a compiled explanatory diagram is present.

Write every important mathematical step instead of descriptions of the picture.
Use the same letters on the diagram and in equations. Give each step its own
write action: first the applicable symbolic formula or governing rule, then the
given quantities and any necessary derived value, then substitution, calculation
and final result. Keep each equation on a separate readable row. Never compress
the entire solution into one long equality chain or omit the symbolic formula.
For proofs or conceptual questions use the relevant reasoning steps instead of
inventing a numerical calculation. Anchor each row to its supporting explanation;
give intermediate values their own cues and reveal the final result only when spoken.
Use spaces around operators and after commas, readable Unicode math and units.
Do not generate headings called Diagram or Working, or a decorative divider.
Only important principles and answers have emphasis true. Ordinary working
has emphasis false. Keep prose brief. Do not copy the narration as captions.
For a later spoken value, text holds its prefix; result_text, result_chunk,
result_cue (an exact transcript quote) reveal the value later. Use Unicode math. Return JSON only.
"""


def integer(value):
    if type(value) is int:
        return value
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        return int(value)
    return None


def compile_lesson(response, transcript, scene=None):
    raw_actions = response.get("actions", [])
    scene = response.get("_scene", scene)
    scene_issues = []
    if scene is not None:
        objects, scene_issues = resolve_scene(scene)
        raw_actions = [{**raw, **objects.get(str(raw.get("id")), {})}
                       if isinstance(raw, dict) else raw for raw in raw_actions
                       if not isinstance(raw,dict) or raw.get('op')=='write' or str(raw.get('id')) in objects]
        present = {str(raw.get("id")) for raw in raw_actions if isinstance(raw, dict)}
        raw_actions.extend(value for name, value in objects.items() if name not in present)

    prepared = []
    issues = list(scene_issues)
    for index, raw in enumerate(raw_actions, 1):
        if not isinstance(raw, dict):
            issues.append(f"Action {index} has no usable annotation data.")
            continue
        action = dict(raw)
        name = action.get("id", f"mark-{index}")
        action["id"] = str(name) if type(name) in (str, int) else f"mark-{index}"
        op = action.get("op")
        action["op"] = {"line": "stroke", "polyline": "stroke"}.get(op, op) if isinstance(op, str) else None
        for field in ("chunk", "word", "end_chunk", "result_chunk", "result_word", "until_chunk"):
            if field in action:
                action[field] = integer(action[field])
        for field in ("text", "result_text", "caption", "label"):
            if isinstance(action.get(field), str):
                action[field] = plain_math(action[field])
        if action["op"] == "label" and not action.get("text"):
            action["text"] = action.get("label", action.get("caption", ""))
        if action.get("result_text") == action.get("text") and action.get("result_chunk"):
            action["chunk"] = action["result_chunk"]
            action["cue"] = action.get("result_cue")
            action["end_chunk"] = max(action.get("end_chunk") or 0, action["chunk"])
            for field in ("result_text", "result_chunk", "result_cue", "result_word"):
                action.pop(field, None)
        if action.get('op')=='write' and isinstance(action.get('result_text'),str) and isinstance(action.get('text'),str):
            prefix,result=action['text'].rstrip(),action['result_text'].strip()
            if result and prefix.endswith(result) and len(prefix)>len(result):
                action['text']=prefix[:-len(result)].rstrip()
            elif result and re.fullmatch(r'[-+]?\d+(?:\.\d+)?',result) and (match:=re.search(r'(?<![\d.])'+re.escape(result)+r'(?![\d.])\s*[A-Za-z°]*\s*$',prefix)):
                action['text']=prefix[:match.start()].rstrip()
                action['result_text']=prefix[match.start():].strip()
            elif result and re.sub(r'\s+','',result) in re.sub(r'\s+','',prefix) and len(result)>1:
                action['chunk']=action.get('result_chunk',action.get('chunk'))
                action['cue']=action.get('result_cue',action.get('cue'))
                for field in ('result_text','result_chunk','result_cue','result_word'):action.pop(field,None)
        if action["op"] == "label" and len(str(action.get("text", ""))) > 48:
            continue
        if action.get("label") and not action.get("caption") and action["op"] != "label":
            action["caption"] = action["label"]
        prepared.append(action)
    geometry, geometry_issues = resolve_scene([a for a in prepared if a["op"] != "write"])
    issues.extend(geometry_issues)
    compiled = []
    for action in prepared:
        name = action["id"]
        static = name in geometry and action.get("presentation_zone") != "working"
        if static:
            # Geometry is prepared before playback. These placeholders only
            # retain compatibility with the common action representation.
            action = {**action,"chunk":1,"word":1,"end_chunk":1}
        chunk = action.get("chunk")
        if type(chunk) is not int or not 1 <= chunk <= len(transcript):
            issues.append(f"Annotation {name!r} has no valid spoken phrase.")
            continue
        cue = action.get("cue")
        if not static and isinstance(cue, str) and cue.strip():
            located = resolve_cue(transcript, cue, chunk, action.get("end_chunk"))
            if located is None:
                issues.append(f"Annotation {name!r} has no exact spoken cue.")
                continue
            chunk, action["word"] = located
            action["chunk"] = chunk
        result_chunk = action.get("result_chunk")
        if type(result_chunk) is int and 1 <= result_chunk <= len(transcript) and action.get("result_cue"):
            located = resolve_cue(transcript, action["result_cue"], result_chunk)
            if located is not None:
                action["result_chunk"], action["result_word"] = located
        if not static and anchor_time(transcript[chunk - 1], action.get("word")) is None:
            issues.append(f"Annotation {name!r} has no reliable spoken word.")
            continue
        end_chunk = action.get("end_chunk")
        if type(end_chunk) is not int or not chunk <= end_chunk <= len(transcript):
            action["end_chunk"] = min(chunk + 1, len(transcript))
        if action["op"] == "write":
            text = action.get("text")
            if not isinstance(text, str) or not 0 < len(text.strip()) <= 130:
                issues.append(f"Written annotation {name!r} needs a shorter usable line.")
                continue
            compiled.append({**action, "text": " ".join(text.split()),
                             "concept": action.get("emphasis") is True})
        elif name in geometry:
            item = {**action, **geometry[name], "scene_object": name}
            if item["op"] == "label":
                item["fixed_label"] = True
            if item["op"] == "molecule":
                import molecule_render
                expanded = molecule_render.expand(item)
                for number, mark in enumerate(expanded):
                    compiled.append({**mark, "id": name if number == 0 else f"{name}-{number}",
                                     "scene_object": name, "end_chunk": action.get("end_chunk", chunk)})
                if not expanded:
                    issues.append(f"Molecule {name!r} could not be drawn.")
            else:
                compiled.append(item)
    # Independent actions use global speech anchors. They do not depend on a
    # second model assigning matching beat IDs or classifying the same step again.
    plan = {
        "actions": compiled, "beats": [], "phrase_timing": True, "teaching_flow": True,
        "reading_end": integer(response.get("reading_end")), "scene_issues": issues,
        "static_diagram": True,
        "diagram_required": response.get("diagram_required") is True or any(
            action["op"] in ("stroke", "curve", "arrow", "ellipse", "rect", "molecule", "svg")
            for action in prepared),
    }
    return plan


def diagram_present(timeline):
    return any(action["op"] in ("stroke", "arrow", "rect", "ellipse", "svg")
               for _, _, action in timeline.events)


def direct_nvidia_lesson(slide, lines, transcript, board, narration, duration, work, inference,
                         *, recovery=None, numeric_verifier=None, slide_bounds=None):
    started = time.monotonic()
    evidence = evidence_text(slide, lines, transcript, word_ids=False)
    if recovery:
        evidence += "\nALTERNATE WORDING FOR CONTEXT:\n" + " ".join(
            entry["text"].strip() for entry in recovery)[:2000]
    print("  NVIDIA is designing the full diagram and concise written working", flush=True)
    scene_key = pipeline_cache.key_for("nvidia-scene-svg-v1", DESIGN, LAYOUT_VERSION, DIAGRAM_VERSION, SPATIAL_VERSION, SVG_VERSION, evidence,
                                       pipeline_cache.file_digest(slide), inference.model)
    scene = pipeline_cache.read("nvidia-scene", scene_key)
    fallback = getattr(inference, "fallback_model", "")
    if scene is None and fallback and fallback != inference.model:
        fallback_key = pipeline_cache.key_for("nvidia-scene-svg-v1", DESIGN, LAYOUT_VERSION, DIAGRAM_VERSION, SPATIAL_VERSION, SVG_VERSION, evidence,
                                              pipeline_cache.file_digest(slide), fallback)
        scene = pipeline_cache.read("nvidia-scene", fallback_key)
    if not isinstance(scene, dict) or not isinstance(scene.get("actions"), list):
        scene = inference(slide, DESIGN + evidence, work / "scene.txt",
                          allow_empty=True, retry_invalid=True, quick=False)
    question_text = " ".join(line["text"] for line in lines
                             if not re.match(r"\s*\((?:[A-Ea-e]|[1-9])\)",line["text"]))
    def prepare_scene(candidate):
        actions=normalize_scene_ids(normalize_scene_operations(candidate["actions"]))
        actions=[a for a in actions if not isinstance(a,dict) or not empty_svg(a)]
        return {**candidate,"actions":[ground_plot(a,question_text) if a.get("op")=="coordinate_plot" else a for a in actions]}
    scene = prepare_scene(scene)
    pipeline_cache.write('nvidia-scene-draft',scene_key,scene)
    if scene.get("_model") and hasattr(inference, "model"):
        inference.model = scene["_model"]
    resolved_scene, scene_issues = resolve_scene(scene["actions"])
    scene_issues += representation_issues(scene['actions'],question_text)
    if scene["actions"] and any(a.get("op") != "svg" and not a.get("svg_target") for a in scene["actions"]):
        scene_issues.append("Return one complete SVG diagram, not legacy drawing operations.")
    if scene_issues:
        scene = inference(slide, DESIGN + evidence + "\nSCENE TO REPAIR:\n"
                          + json.dumps(scene["actions"], ensure_ascii=False)
                          + "\nGEOMETRY ERRORS:\n" + json.dumps(scene_issues)
                          + "\nReplace the entire scene with one valid SVG document. Do not repeat legacy point arrays.",
                          work / "scene-repair.txt", allow_empty=True, retry_invalid=True, quick=True)
        scene = prepare_scene(scene)
        pipeline_cache.write('nvidia-scene-repair',scene_key,scene)
        resolved_scene, scene_issues = resolve_scene(scene["actions"])
        scene_issues += representation_issues(scene['actions'],question_text)
        if scene_issues:
            raise ValueError("The diagram design still has invalid geometry: " + "; ".join(scene_issues[:3]))
        pipeline_cache.write("nvidia-scene", scene_key, scene)
    # Inspect the complete diagram at native size, before shrinking it onto a slide.
    # Corrections can change the SVG, but cannot rewrite the solution or speech.
    if scene['actions'] and scene['actions'][0].get('op')=='svg' and scene['actions'][0].get('svg'):
        from svg_diagram import compile_svg
        from PIL import Image
        preview_key=pipeline_cache.key_for('svg-native-inspection-v1',DESIGN,scene,evidence)
        checked=pipeline_cache.read('svg-native-inspection',preview_key)
        try:
            if not isinstance(checked,dict):
                _,png=compile_svg(scene['actions'][0])
                with Image.open(png) as foreground:
                    preview=Image.new('RGBA',foreground.size,'white');preview.alpha_composite(foreground)
                    preview.convert('RGB').save(work/'diagram-preview.png')
                checked=inference(slide,DESIGN+evidence+'\nCURRENT SVG SCENE:\n'+json.dumps(scene,ensure_ascii=False)+
                    '\nInspect the attached complete diagram preview visually at full size. Correct any wrong contour, '+
                    'misplaced given point, arrow direction, disconnected part, duplicate axes, clipping or label overlap. '+
                    'Physical objects must look like the actual objects: draw their full natural outline, not an abstract symbol. '+
                    'Keep equation-defined charts as data-function groups, not guessed curves. Do not add answer text. '+
                    'Return the complete SVG scene, unchanged only if already clear and scientifically correct.',
                    work/'scene-review.txt',allow_empty=True,retry_invalid=True,quick=True,reference_images=(work/'diagram-preview.png',))
            candidate=prepare_scene(checked)
            candidate_geometry,candidate_issues=resolve_scene(candidate['actions'])
            if candidate_issues:raise ValueError('; '.join(candidate_issues[:2]))
            if any(a.get('svg_function_graphs') for a in resolved_scene.values()) and candidate_geometry and not any(a.get('svg_function_graphs') for a in candidate_geometry.values()):
                raise ValueError('A visual correction discarded an equation-defined graph.')
            scene,resolved_scene=candidate,candidate_geometry
            pipeline_cache.write('svg-native-inspection',preview_key,checked)
        except (RuntimeError,ValueError,OSError,KeyError,TypeError) as error:
            print(f'  Check annotation: keeping the rendered SVG; native-size diagram correction was unavailable: {error}',flush=True)
    if any(action.get("op") in ("coordinate_plot","schematic","graph","wireframe3d","svg") for action in scene["actions"]):
        scene["actions"] = list(resolved_scene.values())
    if not scene.get("_arrows_bound_v4") and any(
            action.get("op") == "arrow" and isinstance(action.get("purpose"), str)
            and action["purpose"].strip() and not action.get("independent_vector") for action in scene["actions"]):
        binding = inference(slide,
            "Associate each directional arrow with its supporting path in this scene. "
            "Return only {\"actions\":[{\"id\":\"existing-arrow-id\",\"path\":\"existing-stroke-or-curve-id\","
            "\"fraction\":0.5,\"length\":30,\"reverse\":false}],\"issues\":[]}. "
            "Return one association for EVERY arrow. Do not return point coordinates. "
            "path may be null ONLY for an independent vector with no supporting path. "
            "A needle, tangent or indicator along a line always needs a path association. "
            "For a group of parallel lines, select one representative line as its path. "
            "reverse=false follows the ordered path; reverse=true opposes it. Compare the "
            "ordered endpoints with source/destination labels and the stated purpose. Use reverse=false when following a path in its intended direction; use true only for an explicitly opposing vector.\n"
            + json.dumps([{key: value for key, value in action.items()
                           if action.get("op") != "arrow" or key in ("id", "op", "purpose")}
                          for action in scene["actions"]], ensure_ascii=False),
            work / "scene-arrows.txt", allow_empty=True, retry_invalid=True, quick=True, text_only=True)
        bindings = {str(action.get("id")): action for action in binding["actions"] if isinstance(action, dict)}
        linked = [{**action, **{key: value for key, value in bindings.get(action.get("id"), {}).items()
                                if key in ("path", "fraction", "length", "reverse")}}
                  if action.get("op") == "arrow" and isinstance(action.get("purpose"), str)
                  and action["purpose"].strip() and not action.get("independent_vector") else action for action in scene["actions"]]
        if not resolve_scene(linked)[1]:
            scene["actions"] = linked
        scene["_arrows_bound_v4"] = True
        pipeline_cache.write("nvidia-scene", scene_key, scene)
    if scene.get("_model") and hasattr(inference, "model"):
        inference.model = scene["_model"]
    scene["actions"] = stabilize_path_arrows(scene["actions"])
    pipeline_cache.write("nvidia-scene", scene_key, scene)
    evidence += "\nFINISHED DIAGRAM DESIGN:\n" + json.dumps(scene["actions"], ensure_ascii=False)
    evidence += ("\nUse this complete diagram in the lesson. Preserve object IDs, geometry and labels. Do not redesign it or return any new geometry. "
                 "For each scene object return only its id; geometry is already compiled and visible from frame zero. "
                 "Only op:write actions need chunk, exact cue and end_chunk. Do not omit any scene ID.\n")
    plan_key = pipeline_cache.key_for(
        "nvidia-lesson-v3", PLAN, pipeline_cache.file_digest(slide), evidence,
        getattr(inference, "model", "unknown"))
    response = pipeline_cache.read("nvidia-plan", plan_key)
    recovery_model = getattr(inference, "fallback_model", "")
    if response is None and recovery_model and recovery_model != getattr(inference, "model", ""):
        recovery_key = pipeline_cache.key_for(
            "nvidia-lesson-v3", PLAN, pipeline_cache.file_digest(slide), evidence, recovery_model)
        response = pipeline_cache.read("nvidia-plan", recovery_key)
    if not isinstance(response, dict) or not isinstance(response.get("actions"), list):
        response = inference(slide, PLAN + evidence, work / "lesson-plan.txt",
                             retry_invalid=True, quick=True)
    else:
        print("  Reusing the diagram and written working for these exact inputs", flush=True)
        if response.get("_model") and hasattr(inference, "model"):
            inference.model = response["_model"]
    plan = compile_lesson(response, transcript, scene["actions"])
    timeline = compile_candidate(board, lines, plan, transcript, narration, duration, numeric_verifier)
    pipeline_cache.write("nvidia-draft", plan_key, {"response": response, "issues": timeline.issues})
    needed = plan["diagram_required"]
    if timeline.issues or (needed and not diagram_present(timeline)):
        print("  Repairing rejected geometry or speech anchors in the same lesson plan", flush=True)
        prompt = (PLAN + evidence + "\nCURRENT PLAN:\n" + json.dumps(response, ensure_ascii=False)
                  + "\nCOMPILER ISSUES:\n" + json.dumps(timeline.issues, ensure_ascii=False)
                  + "\nReturn the COMPLETE corrected lesson. Preserve useful geometry and equations. "
                  "Diagram objects are static and need no speech anchors. Only writing requires valid speech cues. "
                  "An empty diagram is unacceptable when diagram_required is true.")
        repaired_response = inference(slide, prompt, work / "lesson-repair.txt",
                                      retry_invalid=True, quick=True)
        repaired_plan = compile_lesson(repaired_response, transcript, scene["actions"])
        repaired = compile_candidate(board, lines, repaired_plan, transcript, narration, duration, numeric_verifier)
        pipeline_cache.write("nvidia-draft-repair", plan_key, {
            "response": repaired_response, "issues": repaired.issues})
        old_score = (needed and not diagram_present(timeline), len(timeline.issues))
        new_score = (needed and not diagram_present(repaired), len(repaired.issues))
        if repaired.events and new_score <= old_score:
            response, plan, timeline = repaired_response, repaired_plan, repaired
    needed = needed or plan["diagram_required"]
    if needed and not diagram_present(timeline):
        raise ValueError("The required diagram was rejected after repair. Review the generation log.")
    if not timeline.events:
        raise ValueError("The generated lesson contains no drawable annotations.")
    if not timeline.issues and not messages(response.get("issues")):
        pipeline_cache.write("nvidia-plan", plan_key, response)
    print(f"  Diagram and writing planned in {time.monotonic() - started:.1f}s", flush=True)
    from lesson_presentation import organise_lesson
    print("  Organising the existing content, speech cues and question highlights",flush=True)
    plan = organise_lesson(inference,slide,lines,transcript,plan,work)
    timeline = compile_candidate(board,lines,plan,transcript,narration,duration,numeric_verifier)
    rendered = {}
    frames = review_frames(board, lines, plan, transcript, narration, duration, timeline, work,
                           slide_bounds, rendered=rendered)
    from diagram_review import improve_diagram
    print("  Checking the rendered diagram's meaning, connections and readability",flush=True)
    plan,timeline,frames,rendered,replacement = improve_diagram(
        inference,slide,lines,transcript,board,narration,duration,work,
        plan,timeline,frames,rendered,evidence,DESIGN,slide_bounds,numeric_verifier)
    if replacement is not None:
        scene={**scene,"actions":replacement}
        writing=[a for a in plan['actions'] if a.get('op')=='write' or a.get('presentation_zone')=='working']
        response={**response,'actions':[{'id':a['id']} for a in replacement]+writing,'_scene':replacement}
    needed=plan['diagram_required']
    visible = [
        {"id": action.get("id"), "op": action["op"], "text": action.get("text"),
         "result_text": action.get("result_text"), "purpose": action.get("purpose"),
         "points": action.get("points"), "start": start,
         "ready": rendered[index]["ready"],
         "clear": rendered[index]["clear"] if rendered[index]["clear"] is not None else duration}
        for start, index, action in timeline.events if index in rendered
    ]
    pointer_key = pipeline_cache.key_for("nvidia-pointers-v3", plan_key, visible, transcript)
    references = pipeline_cache.read("nvidia-pointers", pointer_key)
    if not isinstance(references, dict) or not isinstance(references.get("actions"), list):
        references = plan_references(inference, slide, evidence, visible, transcript, work,
                                     plan.get("reading_end"), reference_images=(frames,) if frames else ())
    else:
        print("  Reusing the spoken-reference track", flush=True)
    patches = references.get("corrections", [])
    if isinstance(patches, list) and patches:
        amendments = {str(patch["id"]): patch for patch in patches if isinstance(patch, dict)
                      and type(patch.get("id")) in (str, int)}
        scene_patches = dict(amendments)
        corrected_scene = []
        for original in response.get("_scene", scene["actions"]):
            patch = scene_patches.get(str(original.get("id")), {})
            geometry_patch = {key: value for key, value in patch.items()
                              if key in ("text", "points", "origin", "direction", "length", "style", "guide", "path", "fraction", "reverse")}
            if original.get("plot_component") or original.get("diagram_component"):
                geometry_patch = {}
            corrected_scene.append({**original, **geometry_patch})
        updated = []
        for original in response["actions"]:
            if not isinstance(original, dict):
                continue
            patch = amendments.pop(str(original.get("id")), {})
            allowed = {key: value for key, value in patch.items()
                       if key in ("text", "points", "origin", "direction", "length", "style", "guide")}
            updated.append({**original, **allowed})
        updated.extend(patch for patch in amendments.values() if "op" in patch and "chunk" in patch)
        candidate_response = {**response, "actions": updated, "_scene": corrected_scene}
        candidate_plan = compile_lesson(candidate_response, transcript, scene["actions"])
        if plan.get("organised_layout"):
            candidate_plan["organised_layout"] = True
            candidate_plan["question_marks"] = plan.get("question_marks",[])
            presentation = {action.get("id"):action for action in plan["actions"]}
            for action in candidate_plan["actions"]:
                previous = presentation.get(action.get("id"),{})
                for field in ("presentation_zone","presentation_alias","chunk","word","cue","end_chunk"):
                    if field in previous:
                        action[field] = previous[field]
            if plan.get("working_steps_rewritten"):
                # A diagram correction must not restore the old compressed
                # calculation in place of the organised solution rows.
                working = [action for action in plan["actions"] if action.get("presentation_zone") == "working"]
                old_working = set(plan.get("replaced_working_ids", []))
                candidate_plan["actions"] = [action for action in candidate_plan["actions"]
                                             if action.get("op") != "write" and action.get("id") not in old_working]
                # Keep the reviewed text and speech anchors; this stage corrects
                # diagram geometry, not the completeness of the written solution.
                candidate_plan["actions"].extend(dict(action) for action in working)
                candidate_plan["working_steps_rewritten"] = True
                candidate_plan["replaced_working_ids"] = list(old_working)
        candidate = compile_candidate(board, lines, candidate_plan, transcript, narration, duration, numeric_verifier)
        old_objects = {action.get("id") for _, _, action in timeline.events
                       if action["op"] != "write" and action.get("id")}
        new_objects = {action.get("id") for _, _, action in candidate.events
                       if action["op"] != "write" and action.get("id")}
        if (candidate.events and len(candidate.issues) <= len(timeline.issues)
                and old_objects <= new_objects and (not needed or diagram_present(candidate))):
            response, plan, timeline = candidate_response, candidate_plan, candidate
            rendered = {}
            review_frames(board, lines, plan, transcript, narration, duration, timeline, work,
                          slide_bounds, rendered=rendered)
            if not timeline.issues and not messages(response.get("issues")):
                pipeline_cache.write("nvidia-plan", plan_key, response)
            print("  Applied diagram and writing corrections from the reference review", flush=True)
        else:
            references.setdefault("issues", []).append("A proposed visual correction failed compilation.")
    pointer_source = type(timeline)([
        (start, index, {**action, "clear_at": rendered[index]["clear"]
                       if rendered[index]["clear"] is not None else duration,
                       "pen_time": max(0, rendered[index]["ready"] - start)})
        for start, index, action in timeline.events if index in rendered
    ], timeline.issues)
    pointers, pointer_issues = compile_references(
        references, pointer_source, transcript, duration, board, lines, semantic.locate_pointer)
    timeline.events = sorted(timeline.events + pointers)
    if pointers and not pointer_issues and not references.get("issues") and not patches:
        pipeline_cache.write("nvidia-pointers", pointer_key, references)
    plan["reference_actions"] = references["actions"]
    plan["review_issues"] = list(dict.fromkeys(
        messages(response.get("issues")) + timeline.issues + references["issues"] + pointer_issues))
    if not pointers:
        plan["review_issues"].append("The explanation pointer track could not be generated.")
    report = {
        "planner": "nvidia", "model": getattr(inference, "model", None), "planning_seconds": round(time.monotonic() - started, 2),
        "plan": plan, "issues": plan["review_issues"],
        "timeline": [{"start": at, "action": action,
                      "spoken_phrase": transcript[action["chunk"] - 1]["text"]
                      if type(action.get("chunk")) is int and 1 <= action["chunk"] <= len(transcript) else ""}
                     for at, _, action in timeline.events],
    }
    (work / "lesson-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return plan, timeline
