"""Build short, audio-derived references for the lesson planner."""

from bisect import bisect_right
from collections import defaultdict
from itertools import groupby
import re
import unicodedata


def lexical_words(text):
    """Keep vowel marks attached when checking multilingual speech for loops."""
    result = []
    for word in text.casefold().split():
        normalized = "".join(character for character in word
                             if character.isalnum() or unicodedata.category(character).startswith("M"))
        if normalized:
            result.append(normalized)
    return result


def mark_unreliable(entries):
    """Flag decoder loops and token noise before they can become teaching evidence."""
    noisy = set()
    windows = defaultdict(list)
    words = [lexical_words(entry["text"]) for entry in entries]
    for i, entry in enumerate(entries):
        windows[entry["offsets"]["from"] // 18000].append(i)
        tokens = words[i]
        if (re.search(r"(.)\1{7,}", entry["text"]) or
                any(len(list(run)) >= 6 for _, run in groupby(tokens)) or
                len(tokens) >= 6 and entry["offsets"]["to"] <= entry["offsets"]["from"]):
            noisy.add(i)
        if len(tokens) >= 18 and len(set(tokens)) <= len(tokens) * .18:
            noisy.add(i)
        if len(tokens) >= 22 and sum(token.isascii() and len(token) == 1 for token in tokens) >= len(tokens) * .8:
            noisy.add(i)
    for _, run in groupby(range(len(entries)), key=lambda i: tuple(words[i])):
        repeated = list(run)
        if len(repeated) >= 3 and words[repeated[0]]:
            noisy.update(repeated)
    for group in windows.values():
        combined = [token for i in group for token in words[i]]
        trigrams = list(zip(combined, combined[1:], combined[2:]))
        if len(trigrams) >= 12 and len(set(trigrams)) <= len(trigrams) * .5:
            noisy.update(group)
    return [{**entry, "unreliable": i in noisy or entry.get("unreliable", False)}
            for i, entry in enumerate(entries)]


def replace_unreliable(main, alternate):
    """Use cleaner alternate speech only inside unreliable sections of the primary transcript."""
    result = []
    for unreliable, group in groupby(main, key=lambda entry: bool(entry.get("unreliable"))):
        block = list(group)
        if not unreliable:
            result.extend(block)
            continue
        first, last = block[0]["offsets"]["from"], block[-1]["offsets"]["to"]
        candidates = [entry for entry in alternate if not entry.get("unreliable") and
                      first <= entry["offsets"]["from"] < entry["offsets"]["to"] <= last]
        if not candidates:
            result.extend(block)
            continue
        cursor = first
        for entry in candidates:
            start, end = entry["offsets"]["from"], entry["offsets"]["to"]
            if start < cursor:
                continue
            if start - cursor >= 500:
                result.append(_gap(cursor, start))
            result.append(entry)
            cursor = end
        if last - cursor >= 500:
            result.append(_gap(cursor, last))
    return result


def _gap(start, end):
    return {"text": "[unreliable speech]", "tokens": [], "unreliable": True,
            "offsets": {"from": start, "to": end}}


def phrase_transcript(transcript):
    """Split long Whisper segments without inventing or re-estimating timestamps."""
    phrases = []
    for segment in transcript:
        tokens = [token for token in segment.get("tokens", ())
                  if token.get("text") and not token["text"].startswith("[_")]
        if not tokens:
            phrases.append(segment)
            continue

        group = []
        for token in tokens:
            text = token["text"]
            boundary = bool(text[:1].isspace() or text and
                            unicodedata.category(text[0]).startswith(("P", "S")))
            if group and boundary:
                previous = group[-1]
                span = token["offsets"]["from"] - group[0]["offsets"]["from"]
                pause = token["offsets"]["from"] - previous["offsets"]["to"]
                words = len("".join(item["text"] for item in group).split())
                if (words >= 9 or span >= 3900 or pause >= 680 or
                        previous["text"].rstrip().endswith((".", "?", "!", "।"))):
                    phrases.append(_phrase(group, segment))
                    group = []
            group.append(token)
        if group:
            phrases.append(_phrase(group, segment))
    return phrases


def _phrase(tokens, source):
    start = max(source["offsets"]["from"], tokens[0]["offsets"]["from"])
    end = min(source["offsets"]["to"], max(token["offsets"]["to"] for token in tokens))
    return {"text": "".join(token["text"] for token in tokens), "unreliable": source.get("unreliable", False),
            "offsets": {"from": start, "to": max(start, end)}, "tokens": tokens}


def words_with_times(phrase):
    if phrase.get("unreliable"):
        return []
    text = ""
    boundaries = []
    offsets = []
    for token in phrase.get("tokens", ()):
        if not token["text"] or token["text"].startswith("[_"):
            continue
        boundaries.append(len(text))
        offsets.append(token["offsets"]["from"])
        text += token["text"]
    start = phrase["offsets"]["from"]
    end = phrase["offsets"]["to"]
    if not boundaries:
        return [(word, start) for word in phrase["text"].split()]
    return [(word[0], min(end, max(start, offsets[bisect_right(boundaries, word.start()) - 1])))
            for word in re.finditer(r"\S+", text)]


def anchor_time(phrase, word=None):
    if phrase.get("unreliable"):
        return None
    if word is None:
        return phrase["offsets"]["from"] / 1000
    words = words_with_times(phrase)
    if type(word) is int and 1 <= word <= len(words):
        return words[word - 1][1] / 1000
    return None


def locate_phrase(transcript, reference, first, last):
    """Resolve a number or an exact, unique quotation within the intended step."""
    if isinstance(reference, str) and reference.isascii() and reference.isdecimal() and len(reference) <= 7:
        reference = int(reference)
    if type(reference) is int:
        return (reference, None) if first <= reference <= last and not transcript[reference - 1].get("unreliable") else None
    if not isinstance(reference, str):
        return None
    wanted = re.findall(r"\w+", reference.casefold())
    if not wanted:
        return None
    evidence = []
    for chunk in range(first, last + 1):
        phrase = transcript[chunk - 1]
        if phrase.get("unreliable"):
            evidence.append((None, chunk, None))
            continue
        for word, (text, _) in enumerate(words_with_times(phrase), 1):
            evidence.extend((term, chunk, word) for term in re.findall(r"\w+", text.casefold()))
    search = [term for term, _, _ in evidence]
    positions = {evidence[i][1:] for i in range(len(search) - len(wanted) + 1)
                 if search[i:i + len(wanted)] == wanted}
    return positions.pop() if len(positions) == 1 else None


def resolve_cue(transcript, cue, chunk, last=None):
    """Resolve an exact quotation even when a speech phrase boundary splits it."""
    if type(chunk) is not int or not 1 <= chunk <= len(transcript):
        return None
    located = locate_phrase(transcript, cue, chunk, chunk)
    if located is not None:
        return located
    last = last if type(last) is int and chunk <= last <= len(transcript) else chunk
    located = locate_phrase(transcript, cue, chunk, last)
    if located is not None:
        return located
    return locate_phrase(transcript, cue, max(1, chunk - 2), min(len(transcript), max(last, chunk + 2)))
