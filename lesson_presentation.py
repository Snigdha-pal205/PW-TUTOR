"""Arrange approved lesson content without regenerating its text or geometry."""

import copy
import json
import math
import re

import pipeline_cache
import notation
from lesson_director import evidence_text
from speech_evidence import resolve_cue, words_with_times


PROMPT = """Organise this EXISTING lesson for a student to follow.
Preserve all physical geometry, diagram labels and scientifically valid facts.
Return {"actions":[...],"working_steps":[...],"question_marks":[...],"issues":[]}.
Improve the written solution using the full question and narration. working_steps
is the COMPLETE written solution, with one short readable step per entry:
{id,text,chunk,cue,end_chunk,kind}. kind is formula, given, substitution,
calculation, reasoning or answer. Each entry has a unique id, a 1-based spoken
phrase chunk, an EXACT short spoken cue and end_chunk. Use the applicable symbolic
formula first, given/derived quantities next, then substitution, intermediate
calculation and final answer on separate rows. Include every important step, not
only a substituted equation and an answer. Do not invent unsupported facts or
calculations. Conceptual lessons use reasoning steps appropriate to the question.
Each row should fit approximately 30 characters when possible; use spaces around
operators and after commas, proper symbols and units. Avoid long equality chains.
Time each step to its explanation, never reveal the answer during question reading.
Do not include headings called Diagram or Working or decorative dividing lines.
Return working_steps [] only when the existing written steps need no improvement.
For every existing action return its exact id and zone: diagram, working, or
separator. Physical geometry and its nearby symbols/dimensions belong in diagram.
Keep short nearby labels (dimensions, current, forces, point names, directions)
attached to the physical diagram. Move the SEPARATE calculation panel into working,
not the labels attached to the physical drawing. A divider between old panels is
a separator; it is not a physical object.
Derivations, substitutions, calculation steps and explanatory sentences belong in
working. Use separator only for a purely decorative divider between old panels.
Repeated formulas may share a row using alias_of (the existing ID of the fuller
equivalent expression); preserve every distinct fact. Never alias different values.

The complete physical diagram is already visible from the first frame and stays
fixed. Never assign drawing windows or speech cues to its geometry or labels.
Review the full narration and improve when each WRITTEN item appears. Each action may
include chunk, cue (an exact short quote) and end_chunk. These are numbered speech
phrases, never seconds. Keep writing after question reading.
Write a step when explained; the laser refers to the prepared diagram.
The supplied cues can be too early. Reassign numerical substitutions to when the
teacher starts substituting the values AFTER the question reading, rather than
when a symbolic definition is introduced. Keep symbolic definitions earlier.
Do not reveal a calculated answer early. If speech is unreliable, preserve its
existing cue rather than inventing words. Do not add text or points to actions;
use working_steps for improved mathematical writing.

question_marks selects important printed question phrases: what is being asked
(kind asked) and given values with their quantities/units (kind given). Each mark
has text copied EXACTLY from QUESTION OCR, kind, chunk, cue and end_chunk. Match
its spoken reading so highlighting appears as the teacher says it. Every given
mark must contain ONE value with its unit or quantity, at most six words. Make
separate marks for separate given values. Asked marks contain only the requested
quantity (at most ten words), excluding given conditions. Never highlight a whole
sentence containing several values. Select compact
phrases, not the entire question. Include the requested quantity and each given.
Return compact JSON only.
"""


def organise_lesson(inference, slide, lines, transcript, plan, work):
    source = [{key: value for key, value in action.items()
               if key in ("id", "op", "text", "points", "purpose", "chunk", "cue", "end_chunk")}
              for action in plan["actions"]]
    evidence = evidence_text(slide, lines, transcript, word_ids=False)
    key = pipeline_cache.key_for("lesson-presentation-v1", PROMPT, source, evidence)
    response = pipeline_cache.read("lesson-presentation", key)
    if not isinstance(response, dict) or not isinstance(response.get("actions"), list):
        try:
            response = inference(slide, PROMPT + evidence + "\nAPPROVED CONTENT:\n"
                                 + json.dumps(source, ensure_ascii=False), work / "presentation.txt",
                                 retry_invalid=True, quick=True, text_only=True)
            pipeline_cache.write("lesson-presentation", key, response)
        except (RuntimeError,ValueError):
            print("  Check annotation: using the existing content with local placement rules; presentation planning was unavailable.",flush=True)
            response = {"actions":[],"question_marks":[]}
    result = copy.deepcopy(plan)
    directives = {str(action.get("id")): action for action in response["actions"]
                  if isinstance(action, dict)}
    names = {action.get("id") for action in result["actions"]}
    shape_points = [point for action in result["actions"]
                    if action.get("op") in ("ellipse","rect","arrow","curve")
                    for point in action.get("points",[])]
    for action in result["actions"]:
        directive = directives.get(action.get("id"), {})
        default = action.get("presentation_zone") or ("working" if action.get("op")=="write" else "diagram")
        if not action.get("presentation_zone") and action.get("op")=="label" and action.get("points") and shape_points:
            distance = min(math.dist(action["points"][0],point) for point in shape_points)
            if distance>120 and ("=" in action.get("text","") or len(action.get("text",""))>24):
                default = "working"
        zone = directive.get("zone",default)
        if zone in ("diagram", "working", "separator"):
            if zone != "working" or action.get("op") in ("label", "write"):
                action["presentation_zone"] = zone
        if action.get("op") == "write":
            action["presentation_zone"] = "working"
        if action.get("plot_component") or action.get("diagram_component"):
            action["presentation_zone"] = "diagram"
        if action.get("presentation_zone") == "working":
            # A fuller repeated expression may contain a distinct teaching step.
            # Keep every row until an explicit rewritten solution replaces it.
            action.pop("presentation_alias", None)
        chunk, last = directive.get("chunk"), directive.get("end_chunk")
        cue = directive.get("cue")
        if not (action.get("plot_component") or action.get("diagram_component")) and type(chunk) is int and isinstance(cue, str):
            located = resolve_cue(transcript, cue, chunk, last)
            if located is not None:
                action["chunk"], action["word"] = located
                action["cue"] = cue
                if type(last) is int and action["chunk"] <= last <= len(transcript):
                    action["end_chunk"] = last
        alias = directive.get("alias_of")
        if not (action.get("plot_component") or action.get("diagram_component")) and action.get("presentation_zone") != "working" and isinstance(alias, str) and alias in names and alias != action.get("id"):
            action["presentation_alias"] = alias
    # Identify an old panel divider by its relation to both panels, never by
    # subject-specific coordinates or a question template.
    physical = [action for action in result["actions"] if action.get("op") in
                ("ellipse", "rect", "arrow", "curve") and action.get("points")]
    for action in result["actions"]:
        points = action.get("points", [])
        if (action.get("op") != "stroke" or len(points) != 2 or action.get("purpose")
                or abs(points[0][0]-points[1][0]) > 1):
            continue
        x = points[0][0]
        left_shapes = [shape for shape in physical if max(p[0] for p in shape["points"]) < x-40]
        right_labels = [label for label in result["actions"] if label.get("op") == "label"
                        and label.get("points") and label["points"][0][0] > x+40
                        and label.get("presentation_zone") == "working"]
        if len(left_shapes) >= 3 and len(right_labels) >= 3 and len(left_shapes) == len(physical):
            action["presentation_zone"] = "separator"
            for label in result["actions"]:
                if label.get("op") == "label" and label.get("points") and label["points"][0][0] > x:
                    label["presentation_zone"] = "working"
            panel_labels = [label for label in result["actions"] if label.get("op")=="label"
                            and label.get("points") and label["points"][0][0]>x]
            title = min(panel_labels,key=lambda label:label["points"][0][1],default=None)
            if title and "=" not in title.get("text",""):
                title["presentation_zone"] = "panel_title"
    geometry = [action for action in result["actions"] if action.get("op") in
                ("ellipse", "rect", "arrow", "stroke", "curve")
                and action.get("presentation_zone") != "separator" and action.get("points")]
    for label in result["actions"]:
        if label.get("op") != "label" or label.get("presentation_zone") != "diagram" or not label.get("points"):
            continue
        anchor = label["points"][0]
        parent = min(geometry, key=lambda item: min(math.dist(anchor, p) for p in item["points"]), default=None)
        if parent and label.get("chunk", 0) < parent.get("chunk", 0):
            for field in ("chunk", "word", "cue", "end_chunk"):
                if field in parent:
                    label[field] = parent[field]
    # A repeated given is evidence that substitution has begun. Delay numeric
    # working to that spoken value when the old cue only introduced a definition.
    reading_end = plan.get("reading_end") or 0
    given = set()
    for line in lines:
        if re.match(r"\s*\((?:[A-Ea-e]|[1-9])\)", line["text"]):
            continue
        text = re.sub(r"(?<=\d)[:·-](?=\d)", ".", line["text"])
        given.update(re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])", text))
    repeated = [(chunk, word, value) for chunk, phrase in enumerate(transcript, 1)
                if chunk > reading_end for word, (value, _) in enumerate(words_with_times(phrase), 1)
                if value.strip(".,;:()") in given]
    if repeated:
        chunk, word, cue = repeated[0]
        for action in result["actions"]:
            text = action.get("text", "")
            numeric_step = (text.count("=") >= 2 and "," not in text or
                            "=" in text and "(" in text and len(re.findall(r"\d+", text)) >= 3)
            if action.get("presentation_zone") == "working" and numeric_step and action.get("chunk", 0) < chunk:
                action.update(chunk=chunk, word=word, cue=cue,
                              end_chunk=min(len(transcript), chunk+2))
    marks = []
    for mark in response.get("question_marks", []):
        if not isinstance(mark, dict) or mark.get("kind") not in ("given", "asked"):
            continue
        if not isinstance(mark.get("text"), str) or not isinstance(mark.get("cue"), str):
            continue
        located = resolve_cue(transcript, mark["cue"], mark.get("chunk"), mark.get("end_chunk"))
        if located is not None:
            marks.append({**mark, "chunk": located[0], "word": located[1]})
    result["question_marks"] = marks
    # Accept rewritten working only as a complete, speech-grounded set. Keep the
    # original rows when the response is incomplete; never invent formula templates.
    steps = response.get("working_steps", [])
    rewritten = []
    used = {action.get("id") for action in result["actions"]}
    for index, step in enumerate(steps if isinstance(steps, list) else [], 1):
        if not isinstance(step, dict) or not isinstance(step.get("text"), str):
            break
        text = step["text"].strip()
        chunk, last, cue = step.get("chunk"), step.get("end_chunk"), step.get("cue")
        if (not 0 < len(text) <= 130 or type(chunk) is not int or type(last) is not int
                or not 1 <= chunk <= last <= len(transcript) or not isinstance(cue, str)):
            break
        located = resolve_cue(transcript, cue, chunk, last)
        if located is None or located[0] <= reading_end:
            break
        name = f"solution-step-{index}"
        while name in used:
            name += "-new"
        used.add(name)
        rewritten.append({"id":name,"op":"write","text":text,
                          "chunk":located[0],"word":located[1],"cue":cue,"end_chunk":last,
                          "presentation_zone":"working","step_kind":step.get("kind"),
                          "concept":step.get("kind") in ("answer",)})
    if rewritten and len(rewritten) == len(steps):
        result["replaced_working_ids"] = [action.get("id") for action in result["actions"]
                                           if action.get("op") == "write" or action.get("presentation_zone") == "working"]
        result["actions"] = [action for action in result["actions"]
                             if action.get("op") != "write" and action.get("presentation_zone") != "working"] + rewritten
        result["working_steps_rewritten"] = True
    for action in result["actions"]:
        if action.get("op") == "label" and action.get("text", "").strip().casefold() in ("diagram", "working"):
            action["presentation_zone"] = "panel_title"
        if action.get("presentation_zone") == "working" and isinstance(action.get("text"), str):
            text = notation.display_math(action["text"])
            text = re.sub(r"\s*([=+−×÷])\s*",r" \1 ",text)
            action["text"] = re.sub(r",\s*",", ",text).strip()
    result["organised_layout"] = True
    return result
