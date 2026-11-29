"""Inventory lesson content before designing geometry and scheduling the board."""

INVENTORY = """Read the full question image and the entire transcript before
planning the lesson. Identify every detail a student needs to follow the method.
Return JSON with actions (a complete content inventory), diagram_required
(boolean), reading_end (last question-reading phrase or 0), and issues.

Each inventory item has a unique id, kind (diagram, write, say, refer),
chunk, end_chunk, and content. The phrase span must support that item.
Use diagram for a visible object, a construction, or a meaningful diagram detail.
Inventory geometry AND its identifying labels, named points, connections,
direction markers, given measurements, relevant angles, auxiliary lines,
intersections, and later states wherever supported by the material.
Separate distinct details so they can be checked for coverage.
Use write for each useful given, principle, condition, equation, substitution,
intermediate result and conclusion that should be recorded on screen.
Use say for speech that adds no useful written information.
Use refer for an explanation of something already shown.
More than one item can share a speech span when drawing and writing are both useful.
Do not reduce the inventory to a few headings or omit later parts of the solution.
Do not invent measurements or extra relationships just to make a diagram detailed.
A diagram is required when spatial relationships carry the reasoning, even if
the teacher never says the word 'draw'. Existing printed diagrams may need
annotation or additional construction instead of a duplicated diagram.
"""


SCRIPT_REVIEW = """Review the proposed teaching script against the FULL question,
transcript, content inventory and complete diagram. Find important spoken
content omitted from the script, missing writing, vague notes, equations
without intermediate working, and notes timed before their supporting words.
Check every write inventory item and every diagram detail.
Do not turn every spoken sentence into a caption.
Keep conversational explanation as listen or point. Put useful working in
short readable notes with exact phrase and word anchors.
A step can include notes even when its main mode is draw or point.
Return JSON with actions [] and status pass to keep the script.
For changes return a COMPLETE replacement actions array using the supplied
teaching-script schema, reading_end and issues. Preserve the explanation order.
"""


def missing_diagram_items(inventory, geometry):
    covered = {reference for item in geometry.values()
               for reference in item.get("covers", ()) if isinstance(reference, str)}
    return [item for item in inventory.get("actions", ())
            if isinstance(item, dict) and item.get("kind") == "diagram"
            and isinstance(item.get("id"), str) and item["id"] not in covered]


def script_coverage(inventory, beats):
    covered = set()
    for beat in beats:
        if "notes" not in beat and beat.get("text") and beat.get("mode") in ("write", "draw"):
            covered.update(beat.get("covers", ()))
        for note in beat.get("notes", ()):
            covered.update(note.get("covers", ()))
    return [item for item in inventory.get("actions", ())
            if isinstance(item, dict) and item.get("kind") == "write"
            and isinstance(item.get("id"), str) and item["id"] not in covered]


def missing_rendered_items(inventory, timeline):
    written = {item for _, _, action in timeline.events if action["op"] == "write"
               for item in action.get("covers", ()) if isinstance(item, str)}
    drawn = {item for _, _, action in timeline.events if action.get("scene_object")
             for item in action.get("covers", ()) if isinstance(item, str)}
    return [item for item in inventory.get("actions", ()) if isinstance(item, dict)
            and isinstance(item.get("id"), str)
            and ((item.get("kind") == "write" and item["id"] not in written)
                 or (item.get("kind") == "diagram" and item["id"] not in drawn))]
