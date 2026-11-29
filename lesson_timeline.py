"""Validate the shared board timeline before the renderer uses it."""

from dataclasses import dataclass


DRAW = ("stroke", "arrow", "ellipse", "rect", "label", "svg")
PEN = ("write", *DRAW)
POINT = ("laser", "highlight", "recall")


def resolve_objects(actions):
    """Resolve stable object names to internal event indices, including legacy references."""
    names = {}
    duplicates = set()
    for index, action in enumerate(actions, 1):
        if not isinstance(action, dict):
            continue
        name = action.get("id")
        if isinstance(name, str) and name.strip():
            if name in names:
                duplicates.add(name)
            names[name] = index
    result = []
    for action in actions:
        if not isinstance(action, dict):
            result.append(action)
            continue
        action = dict(action)
        for field in ("target", "replaces", "parallel_to"):
            reference = action.get(field)
            if not isinstance(reference, str):
                continue
            if field == "target" and action.get("op") in ("laser", "highlight"):
                number = reference.removeprefix("slide:")
                action[field] = int(number) if reference.startswith("slide:") and (
                    number.isascii() and number.isdecimal() and len(number) <= 5
                ) else None
            else:
                action[field] = names.get(reference) if reference not in duplicates else None
        if isinstance(action.get("id"), str) and action["id"] in duplicates:
            action = {}
        result.append(action)
    return result


@dataclass
class BoardTimeline:
    events: list
    issues: list[str]


def validate(events, duration, beats, printed_region):
    """Track which marks exist, when the pen finishes them, and where the laser can point."""
    visible = {}
    covered = {}
    accepted = []
    issues = []
    for start, index, action in events:
        op = action["op"]
        if not 0 <= start < duration:
            continue
        beat = action.get("beat")
        if action.get("transform_result") and "transform_start" not in covered.get(beat, set()):
            issues.append("A transformation result had no verified starting state.")
            continue
        if op in PEN:
            if op in ("write", "label"):
                text = action.get("text")
                if not isinstance(text, str) or not 0 < len(text.strip()) <= 130:
                    issues.append("A board note or label contained no usable text.")
                    continue
            pen_time = action.get("pen_time", .85)
            end = start + pen_time
            if action.get("value_reveals"):
                end = max(end, max(time for _, _, time in action["value_reveals"]))
            end = max(end, action.get("result_time", start))
            clears = action.get("clear_at", duration)
            instant = action.get("static_diagram") is True and op in DRAW
            if pen_time < 0 or (pen_time == 0 and not instant) or end > clears + 1e-6:
                issues.append(f"A {op} action could not finish inside its board window.")
                continue
            visible[index] = end, clears
        elif op in ("laser", "highlight"):
            region = printed_region(action)
            if region is None:
                issues.append("A pointer target could not be located on the question slide.")
                continue
            action = {**action, "verified_region": region}
        elif op == "recall":
            target = action.get("target")
            mark = visible.get(target) if type(target) is int else None
            if mark is None or not mark[0] <= start < mark[1]:
                issues.append("A pointer refers to a mark that is unavailable at its audio cue.")
                continue
        if op in POINT:
            end = min(duration, action.get("finish_at", start + .95),
                      action.get("clear_at", duration), start + 3)
            if op == "recall":
                end = min(end, mark[1])
            if end - start <= .05:
                issues.append("A pointer had no visible interval at its audio cue.")
                continue
            action = {**action, "pointer_duration": end - start}
        if type(beat) is int:
            covered.setdefault(beat, set()).add(op)
            if action.get("covers_write"):
                covered[beat].add("write")
            if action.get("transform_result"):
                covered[beat].add("transform_result")
            if action.get("transform_start"):
                covered[beat].add("transform_start")
            if action.get("sequence_node"):
                covered[beat].add("sequence_node")
        accepted.append((start, index, action))

    for index, beat in enumerate(beats, 1):
        mode = beat["mode"]
        expected = {"draw": DRAW[:-1], "point": POINT, "write": ("write",)}.get(mode)
        if expected and not covered.get(index, set()).intersection(expected):
            issues.append(f"Teaching step {index} has no verified {mode} action.")
        if mode == "transform" and not {"transform_start", "arrow", "transform_result"} <= covered.get(index, set()):
            issues.append(f"Teaching step {index} has no verified transformation.")
        if mode == "sequence" and "sequence_node" not in covered.get(index, set()):
            issues.append(f"Teaching step {index} has no verified sequence label.")
    return BoardTimeline(accepted, list(dict.fromkeys(issues)))
