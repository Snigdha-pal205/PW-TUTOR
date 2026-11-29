"""Plan the teacher's spoken references independently of writing and drawing."""

import json

from speech_evidence import anchor_time, words_with_times, locate_phrase, resolve_cue


PROMPT = """Follow what the teacher is referring to throughout the entire narration.
The question, visible drawing and equations form one teaching surface.
Plan a continuous laser-pointer track for the explanation, including spoken
references during listening and pauses between writing operations.
For each meaningful reference, identify the exact object or printed phrase.
Follow changes such as 'this force', 'along here', 'this term', and comparisons.
Keep the pointer on the same relevant object while it is being explained.
Move it when the subject changes. Use target null for greetings, unrelated speech,
or a passage that cannot be linked to a visible object.
Set offscreen true on a null target for greetings, an outro or an explicit move
away from the teaching surface. A null target without offscreen means no new
grounded reference; the cursor stays on its last visible target. It does not vanish
between spoken cues. Never invent a target to fill a gap.
Do not point to an object before its supplied ready time or after its clear time.
The separate pen introduces new marks. The laser refers to marks already visible.

Merge consecutive clauses referring to the same object into one span. Return at
most 48 reference actions and 8 corrections per request. Keep quotes short.
Return JSON with actions and issues. Each action has chunk, word, end_chunk,
end_word and target. Prefer cue and end_cue, copied EXACTLY from the respective
phrases, instead of counting word numbers. Python resolves their audio positions.
Word numbers, when supplied, are one-based within numbered speech phrases.
target is either a mark ID from VISIBLE MARKS or "slide:N" from QUESTION OCR.
For slide targets, include exact target_text to select the relevant printed words.
motion is "hold", "trace" or "circle". Default to hold for naming or explaining
an object. Use trace when the teacher follows an edge, direction or equation.
Use circle only for explicit emphasis around a compact object or text.
For paths, position selects a fraction from 0 to 1, default .5 for hold.
For equations, target_text selects the exact visible term being discussed.
For trace, range is [start_fraction,end_fraction], normally [0,1].
end_word is inclusive: the pointer stays through that word.
Keep the target active through the whole referring clause, including short pauses.
When explaining an existing diagram, pointing is useful even without 'this' or
an explicit instruction to point. Use separate actions when comparing two targets.
Cover the narration after question reading through the last explanatory phrase.
Use the transcript word IDs, never guessed timestamps or invented object IDs.
When rendered frames are attached, also inspect the actual diagram and written
working against the question and narration. Return corrections [] if correct.
If a label, connection, direction or equation is wrong, use corrections containing
the annotation's existing id and only fields that need changing (text, points,
origin, direction, length, style, guide). Keep object IDs and speech anchors.
For a missing object, supply its full annotation with id, op, chunk, word,
end_chunk and geometry. Corrections must be supported by the lesson material.
Use issues for any uncertainty you cannot resolve.
"""



def plan_references(inference, slide, evidence, visible, transcript, work, reading_end, *,
                    reference_images=()):
    actions = []
    issues = []
    corrections = []
    first = reading_end + 1 if type(reading_end) is int and 0 <= reading_end < len(transcript) else 1
    # Preserve global phrase IDs while giving each request a manageable speech span.
    for begin in range(first, len(transcript) + 1, 96):
        last = min(len(transcript), begin + 95)
        context = evidence.partition("\nSPOKEN PHRASES:\n")[0] + "\nSPOKEN PHRASES:\n"
        context += "\n".join(
            f"{index} [{transcript[index-1]['offsets']['from']/1000:.2f}–{transcript[index-1]['offsets']['to']/1000:.2f}] "
            + ("[unreliable speech]" if transcript[index-1].get("unreliable") else transcript[index-1]["text"])
            for index in range(max(1, begin-2), min(len(transcript), last+2)+1))
        prompt = (PROMPT + context + "\nVISIBLE MARKS:\n"
                  + json.dumps(visible, ensure_ascii=False)
                  + f"\nPlan only references starting in phrases {begin} through {last}. "
                  "Use global phrase IDs and short exact cue/end_cue quotes. Read neighboring phrases for context. "
                  "List a null target for a span with no screen reference.")
        try:
            response = inference(slide, prompt, work / f"references-{begin}.txt",
                                 allow_empty=True, retry_invalid=True, quick=True, reference_images=reference_images)
        except (RuntimeError, ValueError) as error:
            issues.append(f"Pointer planning failed for phrases {begin}–{last}: {error}")
            continue
        for action in response["actions"]:
            if not isinstance(action, dict):
                continue
            chunk = action.get("chunk")
            if type(chunk) is int and begin <= chunk <= last:
                actions.append(action)
        patches = response.get("corrections", [])
        if isinstance(patches, list):
            corrections.extend(value for value in patches if isinstance(value, dict))
        details = response.get("issues", [])
        if isinstance(details, list):
            issues.extend(value for value in details if isinstance(value, str))
    return {"actions": actions, "issues": issues, "corrections": corrections}

def compile_references(response, timeline, transcript, duration, board, lines, locate_pointer):
    marks = {action["id"]: (index, start, action) for start, index, action in timeline.events
             if isinstance(action.get("id"), str)}
    events = []
    issues = []
    boundaries = []
    offscreen = []
    for raw in response.get("actions", []):
        if not isinstance(raw, dict):
            continue
        if raw.get("target") is None and raw.get("offscreen") is not True:
            continue
        chunk, end_chunk = raw.get("chunk"), raw.get("end_chunk", raw.get("chunk"))
        if (type(chunk) is not int or type(end_chunk) is not int
                or not 1 <= chunk <= end_chunk <= len(transcript)):
            issues.append("A spoken pointer reference used an invalid phrase.")
            continue
        word = raw.get("word")
        if isinstance(raw.get("cue"), str):
            located = resolve_cue(transcript, raw["cue"], chunk, end_chunk)
            if located is None:
                issues.append("A pointer reference had no exact spoken cue.")
                continue
            chunk, word = located
            end_chunk = max(chunk, end_chunk)
        start = anchor_time(transcript[chunk - 1], word)
        if raw.get("target") is None:
            if start is not None and raw.get("offscreen") is True:
                boundaries.append(start)
                offscreen.append(start)
            continue
        end_word = raw.get("end_word")
        if isinstance(raw.get("end_cue"), str):
            located = resolve_cue(transcript, raw["end_cue"], end_chunk)
            if located is not None:
                end_chunk = max(chunk, located[0])
                end_word = located[1] + max(0, len(raw["end_cue"].split()) - 1)
        if type(end_word) is int:
            phrase = transcript[end_chunk - 1]
            words = words_with_times(phrase)
            last_word = end_word
            end = (words[last_word][1] / 1000 if 0 < last_word < len(words)
                   else phrase["offsets"]["to"] / 1000 if last_word == len(words) else None)
        else:
            end = transcript[end_chunk - 1]["offsets"]["to"] / 1000
        if start is None or end is None:
            issues.append("A spoken pointer reference had no reliable audio span.")
            continue
        target = raw.get("target")
        motion = raw.get("motion", "hold")
        motion = motion if motion in ("hold", "trace", "circle") else "hold"
        if motion == "hold":
            # A one-word cue selects the object; it does not end the explanation.
            # The next reference (including an explicit null) trims this hold.
            end = max(end, transcript[end_chunk - 1]["offsets"]["to"] / 1000)
        if end <= start:
            issues.append("A spoken pointer reference had no reliable audio span.")
            continue
        action = {"reference_track": True, "chunk": chunk, "word": word,
                  "reference_start": start, "pointer_motion": motion, "target_text": raw.get("target_text"),
                  "pointer_visible_until": duration}
        if isinstance(target, str) and target.startswith("slide:") and target[6:].isdecimal():
            action.update(op="laser", target=int(target[6:]), target_text=raw.get("target_text"))
            box = locate_pointer(board, lines, action)
            if box is None:
                issues.append(f"Pointer target {target!r} could not be located.")
                continue
            action["verified_region"] = box
        elif isinstance(target, str) and target in marks:
            index, created, mark = marks[target]
            ready = max(created + mark.get("pen_time", .85),
                        mark.get("result_time", created),
                        max((at for _, _, at in mark.get("value_reveals", ())), default=created))
            start = max(start, ready)
            end = min(end, mark.get("clear_at", duration))
            action["pointer_visible_until"] = mark.get("clear_at", duration)
            action.update(op="recall", target=index)
            position = raw.get("position")
            if type(position) in (int, float) and 0 <= position <= 1:
                action["path_position"] = position
        else:
            issues.append(f"Pointer target {target!r} is absent from the visible lesson.")
            continue
        end = min(end, duration)
        portion = raw.get("range")
        if (isinstance(portion, list) and len(portion) == 2
                and all(type(n) in (int, float) and 0 <= n <= 1 for n in portion)):
            action["path_range"] = portion
        action["pointer_duration"] = end - start
        boundaries.append(action["reference_start"])
        events.append((start, 10000 + len(events), action))
    events.sort()
    boundaries = sorted(set(boundaries))
    visible_events = []
    for start, index, action in events:
        following = next((at for at in boundaries if at > action["reference_start"]), duration)
        if min(following, action["pointer_visible_until"], duration) - start > .05:
            visible_events.append((start, index, action))
        else:
            issues.append("A pointer target was not visible before the next spoken reference.")
    switches = sorted(set(offscreen + [start for start, _, _ in visible_events]))
    for start, _, action in visible_events:
        following = next((at for at in switches if at > start), duration)
        # The physical cursor stays on the last grounded object until a new
        # reference, explicit offscreen cue, or removal of that object.
        action["pointer_duration"] = min(following, action.pop("pointer_visible_until"), duration) - start
    return [event for event in visible_events if event[2]["pointer_duration"] > .05], issues
