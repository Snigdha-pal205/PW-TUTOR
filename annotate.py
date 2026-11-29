"""Generate a narrated annotation video from a question image and narration."""

import argparse
from contextlib import contextmanager, redirect_stdout
import csv
import codecs
from difflib import SequenceMatcher
import fcntl
from functools import partial
import getpass
import itertools
from io import StringIO
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import warnings

from PIL import Image, ImageDraw, ImageFont, ImageOps
from nvidia_credentials import read_key
from nvidia_planner import NvidiaPlanner
import lesson_director
from nvidia_lesson import direct_nvidia_lesson
import semantic
import pipeline_cache
from teaching_flow import reading_matches
from speech_evidence import mark_unreliable, phrase_transcript, replace_unreliable, lexical_words

ROOT = Path(__file__).resolve().parent
WIDTH, HEIGHT, FPS = 1280, 720, 30
FINAL_BOARD_HOLD = 1.2
INK = "#172e53"
TEAL = "#00675c"
PURPLE = "#65449b"
GRAY = "#54647c"
FONT = next((str(p) for p in (Path("/System/Library/Fonts/Supplemental/Chalkboard.ttc"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")) if p.is_file()), "DejaVuSans.ttf")
MATH_FONT = next((p for p in (Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")) if p.is_file()), Path(FONT))
SMALL_GLYPHS = {
    **{glyph: (str(digit), .55) for digit, glyph in enumerate("₀₁₂₃₄₅₆₇₈₉")},
    **{glyph: (str(digit), 0) for digit, glyph in enumerate("⁰¹²³⁴⁵⁶⁷⁸⁹")},
    "₊": ("+", .55), "₋": ("-", .55), "⁺": ("+", 0), "⁻": ("-", 0),
}

NUMBER = r"-?\d+(?:\.\d+)?"
PAIR = re.compile(rf"\(\s*({NUMBER})\s*,\s*({NUMBER})\s*\)")
OPTION = re.compile(rf"^\s*\(([A-D])\)\s*({NUMBER})\s*(?:units?)?\.?", re.I)
LEXICAL_WORD = re.compile(r"[^\W_]+")
READING_WORD = re.compile(r"\d+(?:\.\d+)?|[^\W\d_]+|[−+×÷=\-]")
NUMBER_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
WORD_ALIASES = {word: str(value) for value, word in enumerate(NUMBER_WORDS)}
WORD_ALIASES.update({"minus": "-", "−": "-", "plus": "+", "times": "×", "equals": "="})


def run(*command, **kwargs):
    # FFmpeg and other children must never read the credential pipe belonging
    # to this process. FFmpeg otherwise treats stdin as interactive commands.
    kwargs.setdefault("stdin", subprocess.DEVNULL)
    return subprocess.run(command, check=True, **kwargs)


def read_slide(background):
    raw = run("node", str(ROOT / "read-slide.cjs"), str(background),
              capture_output=True, text=True).stdout
    return json.loads(raw)


def get_slide(background):
    return classic_planner(read_slide(background))


def classic_planner(lines):
    for line in lines:
        points = PAIR.findall(line["text"].replace("−", "-"))
        if len(points) == 2 and "distance" in line["text"].lower():
            return lesson, [tuple(map(float, point)) for point in points], line, lines
    text = " ".join(line["text"] for line in lines).lower()
    if "displacement" in text and "velocity again" in text:
        for line in lines:
            # OCR may flatten superscripts and read an italic t as 1 or £.
            normalized = re.sub(r"-+", "-", line["text"].lower().translate(
                str.maketrans("²³−–—£", "23---t")))
            equation = re.search(r"s\s*=\s*(\d+(?:\.\d+)?)\s*[t1l]\^?2\s*-\s*"
                                 r"(\d+(?:\.\d+)?)?\s*[t1l]\^?3\b", normalized)
            if equation:
                return motion_lesson, (float(equation[1]), float(equation[2] or 1)), line, lines
    raise ValueError("Use a two-point distance slide or a return-to-rest slide with s = a·t² − b·t³.")


class Narration:
    def __init__(self, document):
        self.text = ""
        self.tokens = []
        for segment in document["transcription"]:
            if segment.get("unreliable"):
                self.text += " | "
                continue
            for token in segment["tokens"]:
                if token["text"].startswith("[_"):
                    continue
                start = len(self.text)
                self.text += token["text"].lower()
                self.tokens.append((start, len(self.text), token["offsets"]["from"] / 1000))

    def mentions(self, pattern, after=0, before=math.inf):
        for match in re.finditer(pattern, self.text):
            for start, end, timestamp in self.tokens:
                if start <= match.start() < end:
                    if after <= timestamp < before:
                        yield timestamp
                    break

    def cue(self, pattern, after=0, required=True):
        timestamp = next(self.mentions(pattern, after), None)
        if timestamp is not None:
            return timestamp
        if required:
            raise ValueError(f"Narration does not contain the expected lesson cue: {pattern}")
        return None

    def reading_words(self, start, finish):
        token_index = 0
        for word in READING_WORD.finditer(self.text):
            while self.tokens[token_index][1] <= word.start():
                token_index += 1
            time = self.tokens[token_index][2]
            if start <= time < finish:
                yield WORD_ALIASES.get(word[0], word[0]), time


def load_whisper_document(path):
    """Whisper may split a UTF-8 character across JSON token strings."""
    document = json.loads(Path(path).read_bytes().decode("utf-8", errors="surrogateescape"))
    for entry in document.get("transcription", []):
        tokens = entry.get("tokens", [])
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        for index, token in enumerate(tokens):
            token["text"] = decoder.decode(token.get("text", "").encode("utf-8", "surrogateescape"),
                                           final=index == len(tokens) - 1)
        entry["text"] = entry.get("text", "").encode("utf-8", "surrogateescape").decode("utf-8", "replace")
    return document


def run_whisper(*options):
    # Diagnostic output can contain incomplete UTF-8 token fragments. The
    # timestamped JSON is read separately by load_whisper_document.
    return run("whisper-cli", *options, capture_output=True,
               encoding="utf-8", errors="replace")


def transcribe(audio, model, destination, threads, *, retry=True, language=None):
    options = [] if retry else ["-nf"]
    language = language or ("en" if ".en" in model.name else "auto")
    command = ["whisper-cli", "-t", str(threads), "-m", str(model), "-f", str(audio),
               "-l", language, "-ojf", "-of", str(destination), "-ml", "65", "-sow", *options]
    try:
        run_whisper(*command[1:])
    except subprocess.CalledProcessError as error:
        if re.search(r"metal|gpu|backend|device", error.stderr or "", re.I):
            print("  Speech acceleration unavailable; using CPU decoding", flush=True)
            try:
                run_whisper(*command[1:], "-ng")
            except subprocess.CalledProcessError as cpu_error:
                details = (cpu_error.stderr or "").strip().splitlines()
                raise RuntimeError(details[-1] if details else "Whisper could not transcribe the audio.") from None
        else:
            details = (error.stderr or "").strip().splitlines()
            raise RuntimeError(details[-1] if details else "Whisper could not transcribe the audio.") from None
    return load_whisper_document(destination.with_suffix(".json"))


def shift_transcript(entries, begin, end):
    for item in entries:
        for span in [item, *item["tokens"]]:
            for field in ("from", "to"):
                span["offsets"][field] = min(end, begin + span["offsets"][field])


def transcribe_windows(audio, model, work, threads, *, seconds=18, recovery_ranges=None, language=None,
                       translate=False):
    """Decode independent windows and restore timestamps to the original recording."""
    directory = work / ("translated-windows" if translate else
                        "alternate-windows" if recovery_ranges is not None else "speech-windows")
    directory.mkdir()
    listing = directory / "clips.csv"
    run("ffmpeg", "-v", "error", "-i", str(audio), "-f", "segment", "-segment_time", str(seconds),
        "-segment_list", str(listing), "-reset_timestamps", "1", str(directory / "clip-%03d.wav"))
    with listing.open(newline="") as handle:
        clips = [(directory / name, round(float(start) * 1000), round(float(end) * 1000))
                 for name, start, end in csv.reader(handle)]
    if recovery_ranges is not None:
        clips = [clip for clip in clips if any(clip[1] < last and first < clip[2]
                                               for first, last in recovery_ranges)]
    if not clips:
        raise ValueError("No audio windows could be prepared.")
    language = language or ("en" if ".en" in model.name else "auto")
    run_whisper("-t", str(threads), "-l", language, "-m", str(model),
        "-f", *(str(path) for path, _, _ in clips), "-ojf", "-ml", "65", "-sow",
        "-nf", "-mc", "0", "-bs", "1", "-bo", "1", "-sns", *(["-tr"] if translate else []))
    return load_window_transcript(clips)


def speech_damage(entries):
    flagged = [entry for entry in mark_unreliable(entries) if entry.get("unreliable")]
    return (sum(max(0, entry["offsets"]["to"]-entry["offsets"]["from"]) for entry in flagged),
            len(flagged))


def load_window_transcript(clips):
    entries = []
    for path, start, end in clips:
        window = load_whisper_document(path.with_suffix(".wav.json"))["transcription"]
        shift_transcript(window, start, end)
        entries.extend(entry for entry in window if entry["offsets"]["to"] > entry["offsets"]["from"]
                       and LEXICAL_WORD.search(re.sub(r"\[[^\]]*\]", "", entry["text"])))
    return {"transcription": entries}


def repeated_language(entries):
    words = [word for entry in entries for word in lexical_words(entry["text"])
             if any(character.isalpha() for character in word)]
    phrases = list(zip(words, words[1:], words[2:]))
    return len(set(phrases)), len(phrases)


def recover_unclear_speech(document, audio, model, work, threads, *, language=None):
    """Retry a repeated or unusually sparse passage with independent short clips."""
    entries = document["transcription"]
    suspect = []
    for index, entry in enumerate(entries):
        unique, count = repeated_language([entry])
        adjacent_unique, adjacent_count = repeated_language(entries[index:index + 2])
        duration = (entry["offsets"]["to"] - entry["offsets"]["from"]) / 1000
        repeated = (count >= 6 and unique <= count * .7 or
                    adjacent_count >= 12 and adjacent_unique <= adjacent_count * .7)
        sparse = count >= 6 and duration >= 14 and count + 2 < duration * .8
        if repeated or sparse:
            suspect.append(index)
    if not suspect:
        return None
    first, last = suspect[0], suspect[0] + 1
    while last < len(entries) and last <= first + 7:
        if last in suspect or last + 1 in suspect:
            last += 1
        else:
            break
    begin, end = entries[first]["offsets"]["from"], entries[last - 1]["offsets"]["to"]
    if not 0 < end - begin <= 60000:
        return None
    # Anchor windows to the original audio grid, with context before the first
    # suspect sentence so the decoder does not begin on an isolated fragment.
    window_size = 18000
    context_begin = (begin // window_size) * window_size
    originals = entries[first:last]
    print("  Rechecking an unclear passage in shorter audio windows", flush=True)
    cuts = work / "speech-cuts.csv"
    try:
        run("ffmpeg", "-v", "error", "-ss", str(context_begin / 1000), "-i", str(audio),
            "-t", str((end - context_begin) / 1000), "-f", "segment", "-segment_time", str(window_size / 1000),
            "-segment_list", str(cuts), "-reset_timestamps", "1", str(work / "speech-%02d.wav"))
        with cuts.open(newline="") as listing:
            clips = [(work / name, round(float(left) * 1000), round(float(right) * 1000))
                     for name, left, right in csv.reader(listing)]
        if not clips:
            return None
        language = language or ("en" if ".en" in model.name else "auto")
        run_whisper("-t", str(threads), "-l", language, "-m", str(model),
            "-f", *(str(path) for path, _, _ in clips),
            "-ojf", "-ml", "65", "-sow", "-nf", "-mc", "0", "-bs", "1", "-bo", "1")
        repaired = []
        for path, left, right in clips:
            section = load_whisper_document(path.with_suffix(".wav.json"))["transcription"]
            shift_transcript(section, context_begin + left, min(end, context_begin + right))
            for entry in section:
                if entry["offsets"]["to"] <= begin or entry["offsets"]["to"] <= entry["offsets"]["from"]:
                    continue
                if entry["offsets"]["from"] < begin:
                    entry["tokens"] = [token for token in entry["tokens"] if token["offsets"]["from"] >= begin]
                    entry["text"] = "".join(token["text"] for token in entry["tokens"]
                                            if not token["text"].startswith("[_"))
                    entry["offsets"]["from"] = begin
                if entry["text"].strip():
                    repaired.append(entry)
        tail_start = max(begin, end - 13500)
        tail = [entry for entry in repaired if entry["offsets"]["to"] > tail_start]
        _, tail_words = repeated_language(tail)
        if end - tail_start >= 10000 and tail_words < 7:
            tail_audio = work / "speech-tail.wav"
            run("ffmpeg", "-v", "error", "-ss", str(tail_start / 1000), "-i", str(audio),
                "-t", str((end - tail_start) / 1000), str(tail_audio))
            closing = transcribe(tail_audio, model, work / "speech-tail", threads,
                                 retry=False, language=language)["transcription"]
            distinct, count = repeated_language(closing)
            if distinct >= max(8, tail_words * 2) and distinct >= count * .75:
                shift_transcript(closing, tail_start, end)
                repaired = [entry for entry in repaired if entry["offsets"]["to"] <= tail_start] + closing
    except (OSError, ValueError, subprocess.CalledProcessError):
        print("  Check narration: the unclear passage could not be recovered.", flush=True)
        return None
    unique, count = repeated_language(repaired)
    previous_unique, _ = repeated_language(originals)
    if unique <= previous_unique or not count or unique / count < .75:
        return None
    entries[first:last] = repaired
    return originals


def repair_word_timing(document, audio, model, work, threads, *, language=None):
    """Re-decode a short section when Whisper collapses many words onto one timestamp."""
    entries = document["transcription"]
    for first, entry in enumerate(entries):
        times = [token["offsets"]["from"] for token in entry["tokens"]
                 if LEXICAL_WORD.search(token["text"]) and not token["text"].startswith("[_")]
        if len(times) < 7 or not any(b - a >= 4000 for a, b in itertools.pairwise(times)):
            continue
        if times[-1] - times[-7] > 700:
            continue
        begin = entry["offsets"]["from"]
        end = entry["offsets"]["to"]
        last = first + 1
        while last < len(entries):
            offsets = entries[last]["offsets"]
            if offsets["to"] - offsets["from"] >= 1000 or offsets["to"] - begin > 26000:
                break
            end = offsets["to"]
            last += 1
        if not 0 < end - begin <= 26000:
            continue
        print("  Recovering word timing in a short section of the narration", flush=True)
        clip = work / "timing.wav"
        verifier = ROOT / ".models" / (
            "ggml-small.en.bin" if ".en" in model.name else "ggml-small.bin")
        try:
            run("ffmpeg", "-v", "error", "-ss", str(begin / 1000), "-i", str(audio),
                "-t", str((end - begin) / 1000), str(clip))
            repair_model = verifier if ".en" in model.name and verifier.is_file() else model
            repaired = transcribe(clip, repair_model,
                                  work / "timing-words", threads, retry=False, language=language)["transcription"]
        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError):
            print("  Check narration: the word timing recovery could not run.", flush=True)
            return
        words = [token for item in repaired for token in item["tokens"]
                 if LEXICAL_WORD.search(token["text"]) and not token["text"].startswith("[_")]
        buckets = {token["offsets"]["from"] // 250 for token in words}
        diversity = len({token["text"].strip().casefold() for token in words})
        if (diversity < 5 or len(buckets) < len(times) // 2 or
                (max(buckets) - min(buckets)) * 250 < (end - begin) / 2):
            print("  Check narration: some speech timings could not be recovered.", flush=True)
            return
        shift_transcript(repaired, begin, end)
        original = entries[first:last]
        entries[first:last] = repaired
        return original


def number(value):
    return f"{value:.8g}".replace("-", "−")


def term(a, b):
    return f"({number(b)} − {number(a)})²"


def monomial(coefficient, variable):
    return variable if coefficient == 1 else f"{number(coefficient)}{variable}"


def spoken_number(value):
    if int(value) == value and 0 <= value <= 10:
        return rf"(?:{int(value)}|{NUMBER_WORDS[int(value)]})"
    return re.escape(f"{value:.8g}")


def coordinate_phrase(point):
    x, y = map(spoken_number, point)
    return rf"(?<![\w.]){x}(?:\s*,\s*(?:comma\s+)?|\s+comma\s+){y}\b"


class Board:
    def __init__(self, background, font, *, pen=False):
        self.background = background.convert("RGB")
        self.font = font
        self.marks = []
        self.lasers = []
        self.reading_lasers = []
        self.reference_pointers = []
        self.written_regions = {}
        self.current_mark = None
        self.stroke_styles = {}
        self.motion = None
        self.pen = pen
        self.instant = False
        self.letter_positions = {}

    def add(self, image, position, start, duration, until=None):
        self.marks.append((image, tuple(map(round, position)), start, 0 if self.instant else duration, until))

    def write(self, text, x, y, start, size=49, color=INK, duration=None, until=None):
        text = semantic.notation.display_math(text)
        font = ImageFont.truetype(self.font, size)
        small = ImageFont.truetype(self.font, round(size * 0.61))
        fallback = ImageFont.truetype(str(MATH_FONT), size) if MATH_FONT.is_file() else font
        missing = bytes(font.getmask("\uffff"))
        glyphs = []
        cursor = 3
        for character in text:
            glyph, shift = SMALL_GLYPHS.get(character, (character, 0.12))
            face = small if character in SMALL_GLYPHS else font
            if character == "−":
                glyph = "-"
            if face is font and not glyph.isascii() and bytes(font.getmask(glyph)) == missing:
                face = fallback
            glyphs.append((cursor, size * shift, glyph, face))
            cursor += face.getlength(glyph)
        width = math.ceil(cursor) + 5
        if self.current_mark is not None:
            self.written_regions.setdefault(self.current_mark, []).append({
                "text": text, "x": x, "y": y, "size": size,
                "positions": [left for left, _, _, _ in glyphs] + [cursor],
                "start": start, "ready": start + (0 if self.instant else duration or max(.35, len(text) * .065)),
                "until": until,
            })
        sprite = Image.new("RGBA", (width, size + 14))
        draw = ImageDraw.Draw(sprite)
        baseline = size * 0.85
        for left, shift, glyph, face in glyphs:
            if face is small:
                draw.text((left, shift + size * 0.06), glyph, font=face, fill=color, anchor="lt")
            else:
                draw.text((left, baseline), glyph, font=face, fill=color, anchor="ls")
        positions = [left for left, _, _, _ in glyphs] + [cursor]
        for root, begin, end in semantic.notation.radical_spans(text):
            top = max(2, round(size * .12))
            draw.line([(positions[root] + (positions[root+1]-positions[root])*.7, top),
                       (positions[end], top)],fill=color,width=max(1,round(size/16)))
        self.add(sprite, (x, y), start, duration or max(0.35, len(text) * 0.065), until)
        if self.pen and glyphs:
            self.letter_positions[id(sprite)] = [round(left) for left, _, _, _ in glyphs] + [width]
        return width - 8

    def highlight(self, box, start, color, until=None):
        left, top, right, bottom = box
        width, height = round(right - left), round(bottom - top)
        sprite = Image.new("RGBA", (width, height))
        ImageDraw.Draw(sprite).rounded_rectangle((0, 0, width - 1, height - 1), 8, fill=color)
        self.add(sprite, (left, top), start, 0.55, until)

    def note_box(self, box, start, until):
        left, top, right, bottom = box
        width, height = round(right - left), round(bottom - top)
        sprite = Image.new("RGBA", (width, height))
        draw = ImageDraw.Draw(sprite)
        draw.rounded_rectangle((0, 0, width - 1, height - 1), radius=8,
                               fill="#f0faf8", outline="#8bbeb5", width=1)
        draw.rounded_rectangle((1, 6, 4, height - 7), radius=2, fill="#158675")
        self.add(sprite, (left, top), start, .16, until)

    def stroke(self, points, start, duration=0.55, color=INK, width=4, *, until=None, style="solid"):
        self.marks.append((points, (color, width), start, 0 if self.instant else duration, until))
        self.stroke_styles[id(points)] = style

    def recall(self, narration, pattern, x, y, width, after, before=math.inf):
        previous = -math.inf
        for time in narration.mentions(pattern, after, before):
            if time - previous >= 0.85:
                self.lasers.append((x, y, width, time, 0.95))
                previous = time

    def reading_laser(self, narration, lines, start, finish, formula=None):
        printed = []
        formula_time = None
        for line in lines:
            words = line["words"]
            for index, word in enumerate(words):
                if formula and line is formula[0] and re.match(r"s(?:=|$)", word["text"], re.I):
                    box = word["box"]
                    width = words[-1]["box"]["x1"] - box["x0"]
                    formula_time = formula[1]
                    self.lasers.append((box["x0"], line["box"]["y1"] + 4, width, formula_time,
                                        max(0.5, min(3.2, formula[2] - formula_time))))
                    break
                for text in READING_WORD.findall(word["text"].lower()):
                    printed.append((WORD_ALIASES.get(text, text), word["box"], line["box"]["y1"]))

        spoken = list(narration.reading_words(start, finish))
        alignment = SequenceMatcher(None, [word[0] for word in printed],
                                    [word[0] for word in spoken], autojunk=False)
        targets = []
        for block in alignment.get_matching_blocks():
            for offset in range(block.size):
                index = block.b + offset
                _, box, baseline = printed[block.a + offset]
                time = spoken[index][1]
                # Two normalized tokens can share the same printed word.
                if targets and (targets[-1][1] == box or targets[-1][0] == time):
                    continue
                targets.append((time, box, baseline))
        self.add_reading_targets(targets, finish, formula_time)

    def read_question(self, lines, transcript, finish, reading_end=None):
        hold_until = finish
        if type(reading_end) is int and 1 <= reading_end <= len(transcript):
            finish = min(finish, transcript[reading_end - 1]["offsets"]["to"] / 1000)
        else:
            finish = min(finish, 36)
        self.add_reading_targets(reading_matches(lines, transcript, finish), finish)
        if self.reading_lasers and hold_until > finish:
            x, y, width, *_ = self.reading_lasers[-1]
            self.point_at([(x + width, y), (x + width, y)], finish, hold_until)

    def add_reading_targets(self, targets, finish, formula_time=None):
        for index, (time, box, baseline) in enumerate(targets):
            following = targets[index + 1] if index + 1 < len(targets) else None
            next_time = following[0] if following else finish
            if formula_time is not None and time < formula_time < next_time:
                next_time = formula_time
            join = (following is not None and next_time == following[0] and
                    following[2] == baseline and next_time - time <= 0.65 and
                    0 <= following[1]["x0"] - box["x1"] <= 36)
            tip_x = following[1]["x0"] if join else box["x1"]
            previous = targets[index - 1] if index else None
            joined_from_previous = (previous is not None and previous[2] == baseline and
                                    time - previous[0] <= 0.65 and
                                    0 <= box["x0"] - previous[1]["x1"] <= 36)
            duration = max(0, next_time - time)
            if duration >= 0.05:
                self.reading_lasers.append((box["x0"], baseline + 4, tip_x - box["x0"], time,
                                            duration, join, joined_from_previous))

    def focus_text(self, mark, phrase, at, *, motion="hold"):
        for region in self.written_regions.get(mark, ()):
            until = region["until"]
            if until is not None and at >= until:
                continue
            match = re.search(re.escape(phrase.strip()), region["text"], re.I)
            if match is None:
                continue
            first, last = match.span()
            positions = region["positions"]
            x, y = region["x"], region["y"] + region["size"] + 3
            route = [(x + positions[first], y), (x + positions[last], y)]
            if motion == "circle":
                route = [(x + positions[first], region["y"]),
                         (x + positions[last], region["y"] + region["size"])]
            return route, region["ready"], until
        return None

    def point_at(self, route, start, end, position=None, *, motion="hold", portion=(0, 1), movement_duration=None):
        self.reference_pointers.append({
            "route": route, "start": start, "end": end, "position": position,
            "motion": motion, "portion": portion,
            "movement_duration": movement_duration,
        })

    def underline_regions(self, regions, start, end):
        widths = [max(1,right-left) for left,top,right,bottom in regions]
        sweep = min(2.0,max(.2,end-start))
        at = start
        for index,((left,top,right,bottom),width) in enumerate(zip(regions,widths)):
            span = sweep*width/sum(widths)
            stop = end if index==len(regions)-1 else at+span
            self.point_at([(left,bottom+3),(right,bottom+3)],at,stop,
                          motion="underline",movement_duration=span)
            at += span

    def reference_tip(self, cue, time):
        route = cue["route"]
        elapsed = max(0, time - cue["start"])
        fraction = cue["position"] if cue["position"] is not None else .5
        if cue["motion"] != "hold":
            span = cue.get("movement_duration") or min(2.4, max(.3, cue["end"] - cue["start"]))
            progress = min(1, elapsed / span)
            progress = progress * progress * (3 - 2 * progress)
            first, last = cue["portion"]
            fraction = first + (last - first) * progress
        lengths = [math.dist(a, b) for a, b in itertools.pairwise(route)]
        remaining = sum(lengths) * fraction
        for (a, b), length in zip(itertools.pairwise(route), lengths):
            if remaining <= length:
                blend = remaining / length if length else 0
                return tuple(p + (q - p) * blend for p, q in zip(a, b))
            remaining -= length
        return route[-1]

    def draw_lasers(self, frame, time, pen_tip=None):
        def draw_pointer(tip, y, trail, opacity):
            if opacity <= 0:
                return
            length = max(0, round(trail))
            sprite = Image.new("RGBA", (length + 25, 25))
            draw = ImageDraw.Draw(sprite)
            end = length + 12
            red = (225, 36, 58)
            for thickness, alpha in [(8, 30), (4, 82), (2, 220)]:
                draw.line([(12, 12), (end, 12)], fill=(*red, round(alpha * opacity)), width=thickness)
            for radius, color, alpha in [(9, red, 55), (4, red, 255), (1, (255, 241, 224), 255)]:
                draw.ellipse((end - radius, 12 - radius, end + radius, 12 + radius),
                             fill=(*color, round(alpha * opacity)))
            frame.paste(sprite, (round(tip) - end, round(y) - 12), sprite)

        if pen_tip is not None:
            draw_pointer(pen_tip[0], pen_tip[1], 0, 1)
            return

        active = [cue for cue in self.reference_pointers if cue["start"] <= time < cue["end"]]
        for x, y, width, start, duration, joined_to_next, joined_from_previous in (
                [] if active else self.reading_lasers):
            elapsed = time - start
            if 0 <= elapsed < duration:
                fraction = min(1, elapsed / min(.65, duration))
                opacity = 1 if joined_to_next else min(1, (duration - elapsed) / 0.1)
                trail = 48 if joined_from_previous else min(48, width * fraction)
                draw_pointer(x + width * fraction, y, trail, opacity)

        if active:
            cue = max(active, key=lambda item: item["start"])
            tip = self.reference_tip(cue, time)
            previous = [item for item in self.reference_pointers
                        if item["start"] < cue["start"] and 0 <= cue["start"] - item["end"] <= .35]
            old = max(previous,key=lambda item:item["start"]) if previous else None
            def position(at):
                point = self.reference_tip(cue,at)
                if old and at-cue["start"] < .24:
                    old_tip = self.reference_tip(old,old["end"])
                    blend = max(0,(at-cue["start"])/.24)
                    blend = blend*blend*(3-2*blend)
                    point = tuple(a+(b-a)*blend for a,b in zip(old_tip,point))
                return point
            trail = ImageDraw.Draw(frame,"RGBA")
            since = max(cue["start"],time-.7)
            for index in range(1,15):
                a = position(since+(time-since)*(index-1)/14)
                b = position(since+(time-since)*index/14)
                if .3 < math.dist(a,b) < 65:
                    trail.line([a,b],fill=(225,36,58,round(190*(index/14)**2)),width=3)
            tip = position(time)
            draw_pointer(tip[0], tip[1], 0, 1)
            return

        for x, y, width, start, duration in self.lasers:
            elapsed = time - start
            if not 0 <= elapsed < duration:
                continue
            p = min(1, elapsed / (duration * 0.55))
            progress = p * p * (3 - 2 * p)
            fade = min(1, (duration - elapsed) / min(0.22, duration * 0.24))
            draw_pointer(x + width * progress, y, min(36, width * progress), fade)

    def frame(self, time):
        frame = self.background.copy()
        pen_tip = None
        for mark, position, start, duration, until in self.marks:
            if time < start or (until is not None and time >= until):
                continue
            progress = 1 if duration <= 0 else min(1, (time - start) / duration)
            if isinstance(mark, Image.Image):
                letters = self.letter_positions.get(id(mark))
                if letters and progress < 1:
                    step = progress * (len(letters) - 1)
                    index = int(step)
                    partial = step - index
                    left, right = letters[index:index + 2]
                    if left:
                        completed = mark.crop((0, 0, left, mark.height))
                        frame.paste(completed, position, completed)
                    glyph = mark.crop((left, 0, right, mark.height))
                    bounds = glyph.getbbox()
                    if bounds:
                        bottom = round(bounds[1] + (bounds[3] - bounds[1]) * partial)
                        if bottom:
                            ink = glyph.crop((0, 0, right-left, bottom))
                            frame.paste(ink, (position[0]+left, position[1]), ink)
                        pen_tip = (position[0]+left+bounds[0]+(bounds[2]-bounds[0])*partial,
                                   position[1]+bottom)
                    continue
                visible = round(mark.width * progress)
                if visible:
                    sprite = mark if progress == 1 else mark.crop((0, 0, visible, mark.height))
                    frame.paste(sprite, position, sprite)
            else:
                color, width = position
                lengths = [math.dist(a, b) for a, b in itertools.pairwise(mark)]
                remaining = sum(lengths) * progress
                draw = ImageDraw.Draw(frame)
                for (a, b), length in zip(itertools.pairwise(mark), lengths):
                    if remaining <= 0:
                        break
                    fraction = min(1, remaining / length) if length else 1
                    tip = tuple(p + (q - p) * fraction for p, q in zip(a, b))
                    if self.pen and progress < 1:
                        pen_tip = tip
                    if self.stroke_styles.get(id(mark)) == "dashed":
                        visible_length = math.dist(a, tip)
                        distance = 0
                        while distance < visible_length:
                            last = min(distance + 7, visible_length)
                            first_point = tuple(p + (q - p) * distance / length for p, q in zip(a, b))
                            last_point = tuple(p + (q - p) * last / length for p, q in zip(a, b))
                            draw.line([first_point, last_point], fill=color, width=width)
                            distance += 12
                    else:
                        draw.line([a, tip], fill=color, width=width)
                        for x, y in (a, tip):
                            r = width / 2
                            draw.ellipse((x - r, y - r, x + r, y + r), fill=color)
                    remaining -= length
        if self.motion and time >= self.motion.visible_at:
            self.motion.draw(frame, time)
        if pen_tip:
            x, y = pen_tip
            pen = ImageDraw.Draw(frame)
            pen.line([(x, y), (x + 11, y - 16)], fill="#31435c", width=3)
            pen.ellipse((x - 1, y - 1, x + 1, y + 1), fill="#173255")
        self.draw_lasers(frame, time, pen_tip=pen_tip)
        return frame


class ParticleMotion:
    """One-dimensional position schematic for s = at² − bt³."""

    start_x, end_x, axis_y = 800, 1160, 436

    def __init__(self, visible_at, replay_at, a, b):
        self.visible_at = visible_at
        self.replay_at = replay_at
        self.replay_duration = 1.7
        self.a = a
        self.b = b
        self.rest_time = 2 * a / (3 * b)
        self.travel = self.displacement(self.rest_time)

    def displacement(self, time):
        return time ** 2 * (self.a - self.b * time)

    def draw(self, frame, time):
        fraction = min(1, max(0, (time - self.replay_at) / self.replay_duration))
        position_ratio = self.displacement(self.rest_time * fraction) / self.travel
        x = round(self.start_x + (self.end_x - self.start_x) * position_ratio)
        y = self.axis_y
        draw = ImageDraw.Draw(frame)
        if fraction > 0:
            draw.line([(self.start_x, y), (x, y)], fill="#56a998", width=4)
        # For this polynomial the normalized velocity is 4f(1 − f).
        arrow = round(65 * 4 * fraction * (1 - fraction))
        if arrow >= 8:
            tip, height = x + arrow, y - 18
            draw.line([(x, height), (tip, height)], fill=TEAL, width=3)
            draw.polygon([(tip, height), (tip - 7, height - 5), (tip - 7, height + 5)],
                         fill=TEAL)
        draw.ellipse((x - 11, y - 11, x + 11, y + 11), fill="#f7fbff")
        draw.ellipse((x - 8, y - 8, x + 8, y + 8), fill=TEAL)


def particle_scene(board, a, b, narration, intro, rest, equation, question, answer):
    scene = ParticleMotion(intro + 0.8, answer, a, b)
    board.motion = scene
    panel = Image.new("RGBA", (503, 319))
    ImageDraw.Draw(panel).rounded_rectangle((0, 0, 502, 318), radius=21,
                                          fill=(246, 250, 254, 241), outline="#cfdded", width=2)
    board.add(panel, (740, 263), intro, 0.55)
    board.write("One-dimensional motion", 767, 282, intro + 0.24, 27, INK)
    equation_text = f"s = {monomial(a, 't²')} − {monomial(b, 't³')}"
    equation_width = board.write(equation_text, 768, 325, equation, 35, INK, 1.2)
    formula = (r"\b(?:derivative of (?:the )?displacement(?: function)?|"
               r"derivative of this function|displacement is given by)\b")
    cubic = r"\b(?:minus t cub(?:e|ed)|minus t\s*\^\s*3)\b" if b == 1 else None
    board.recall(narration, f"(?:{formula}|{cubic})" if cubic else formula,
                 770, 369, equation_width, max(equation + 1.2, question))
    if a != 1:
        equation_font = ImageFont.truetype(board.font, 35)
        coeff_x = 771 + sum(equation_font.getlength(char) for char in "s = ")
        coeff_width = sum(equation_font.getlength(char) for char in number(a).replace("−", "-"))
        board.recall(narration, rf"\b{spoken_number(a)}\s+(?:multiplied by|times)\b",
                     coeff_x, 369, coeff_width, max(equation + 1.2, question))
    board.stroke([(777, 436), (1206, 436), (1195, 429), (1206, 436), (1195, 443)],
                 intro + 0.48, 0.8, GRAY, 2)
    board.write("position s", 1090, 395, intro + 0.95, 22, GRAY)
    for x, cue in [(scene.start_x, intro + 0.78), (scene.end_x, question)]:
        board.stroke([(x, 424), (x, 451)], cue, 0.22, GRAY, 2)
    board.write("s = 0", 778, 460, intro + 0.94, 23)
    initial_width = board.write("t = 0, v = 0", 778, 491, rest, 23, INK, 0.7)
    board.recall(narration, r"\b(?:initial (?:rest|condition)|starting from (?:the )?rest|"
                 r"t\s*(?:=\s*|equals?\s+|equal to\s+)(?:zero|0))\b",
                 780, 518, initial_width, max(rest + 0.7, question))

    target_width = board.write("Find t when v = 0 again", 958, 471, question, 23, PURPLE,
                               1.05, until=answer)
    board.recall(narration, r"\b(?:(?:0|zero) velocity|velocity (?:is |equal to )?(?:0|zero)|"
                 r"put it equal to (?:0|zero)|set the velocity equal to (?:0|zero))\b",
                 960, 501, target_width, question + 1.05, answer - 0.95)

    finish = answer + scene.replay_duration
    result_width = board.write(f"t = {number(scene.rest_time)} s", 1065, 460, finish, 25, TEAL)
    result_number = spoken_number(scene.rest_time)
    board.recall(narration, rf"\b(?:{result_number}\s+seconds?|"
                 rf"t\s*(?:=\s*|equals?\s+|equal to\s+){result_number})\b",
                 1067, 490, result_width, finish + 0.7)
    board.write("v = 0 again", 1065, 493, finish + 0.28, 23, TEAL)
    board.write("Schematic replay · Arrow shows velocity", 770, 537, answer, 20, GRAY)


def diagram(board, a, b, narration, start, formula, finish):
    ab = (*a, *b)
    xs, ys = (0, ab[0], ab[2]), (0, ab[1], ab[3])
    scale = min(58, 265 / max(1, max(xs) - min(xs)), 258 / max(1, max(ys) - min(ys)))

    def position(point):
        return (866 + (point[0] - min(xs)) * scale, 575 - (point[1] - min(ys)) * scale)

    ax, ay = position(a)
    bx, by = position(b)
    ox, oy = position((0, 0))
    board.stroke([(842, oy), (1187, oy), (1179, oy - 5), (1187, oy), (1179, oy + 5)],
                 start, 0.65, GRAY, 2)
    board.stroke([(ox, 594), (ox, 279), (ox - 5, 287), (ox, 279), (ox + 5, 287)],
                 start + 0.58, 0.65, GRAY, 2)
    board.write("x", 1191, oy - 13, start + 0.63, 25, GRAY)
    board.write("y", ox - 20, 254, start + 1.16, 25, GRAY)
    first_point = next(narration.mentions(coordinate_phrase(a), start, formula), start + 1.3)
    second_point = next(narration.mentions(coordinate_phrase(b), first_point + 0.45, formula),
                        first_point + 1.25)
    board.stroke([(ax, ay), (bx, by)], second_point + 0.85, 0.65, INK, 4)
    for index, ((x, y), point, label, cue) in enumerate([
        ((ax, ay), a, "A", first_point), ((bx, by), b, "B", second_point)
    ], start=1):
        board.stroke([(x - 1, y), (x + 1, y)], cue, 0.18, INK, 8)
        label_x = x - 14 if label == "A" and abs(x - ox) >= 18 else x + 9
        label_y = y + 34 if label == "A" else y - 39
        label_x = min(label_x, 1153)
        x_text, y_text = map(number, point)
        width = board.write(f"{label}({x_text}, {y_text})",
                            label_x, label_y, cue + 0.12, 24, INK, 0.72)
        pattern = rf"\bpoint\s+{label.lower()}\b|{coordinate_phrase(point)}"
        board.recall(narration, pattern, label_x + 2, label_y + 26, width,
                     max(formula, cue + 0.85))
        font = ImageFont.truetype(board.font, 24)
        for axis, prefix, value_text in [
            ("x", f"{label}(", x_text), ("y", f"{label}({x_text}, ", y_text),
        ]:
            offset = sum(font.getlength(char) for char in prefix.replace("−", "-"))
            span = sum(font.getlength(char) for char in value_text.replace("−", "-"))
            board.recall(narration, rf"\b{axis}\s*{spoken_number(index)}\b",
                         label_x + 3 + offset, label_y + 26, span, max(formula, cue + 0.85))
    if ax != bx and ay != by:
        sx = 1 if bx > ax else -1
        sy = 1 if by > ay else -1
        corner = min(12, abs(bx - ax) / 4, abs(by - ay) / 4)
        board.stroke([(ax, ay), (bx, ay), (bx, by)], finish, 1.15, TEAL, 3)
        board.stroke([(bx - sx * corner, ay), (bx - sx * corner, ay + sy * corner),
                      (bx, ay + sy * corner)], finish + 1.15, 0.28, TEAL, 2)
        for value, name, x, y, cue in [
            (abs(b[0] - a[0]), "horizontal", (ax + bx) / 2 - 6, ay + 9, finish + 0.35),
            (abs(b[1] - a[1]), "vertical", bx + 11, (ay + by) / 2 - 7, finish + 0.8),
        ]:
            width = board.write(number(value), x, y, cue, 26, TEAL)
            board.recall(narration, rf"\b{name} (?:change|difference|leg)\b",
                         x + 2, y + 27, width, cue + 0.35)


def mark_answer(board, lines, answer, time):
    if time is None:
        return
    for line in lines:
        match = OPTION.match(line["text"])
        if match and math.isclose(float(match[2]), answer, abs_tol=1e-8):
            box = line["box"]
            board.highlight((box["x0"] - 9, box["y0"] - 6, box["x1"] + 9, box["y1"] + 6),
                            time, (84, 199, 147, 95))
            x, y = box["x1"] + 13, (box["y0"] + box["y1"]) / 2
            board.stroke([(x, y), (x + 8, y + 8), (x + 25, y - 11)],
                         time + 0.35, 0.45, TEAL, 4)
            return


def motion_lesson(board, coefficients, question, lines, narration):
    a, b = coefficients
    if a <= 0 or b <= 0:
        raise ValueError("The return-to-rest planner needs positive coefficients a and b.")
    start = narration.cue(r"\b(?:is given by|displacement)\b")
    scene_intro = narration.cue(r"\b(?:particle|starting from rest)\b", start, required=False)
    scene_rest = narration.cue(r"\b(?:starting from (?:the )?rest|at t equal to (?:0|zero))\b",
                               start, required=False)
    scene_equation = narration.cue(r"\bs\s*(?:is equal to\b|=)", start,
                                   required=False)
    if scene_equation is None:
        scene_equation = narration.cue(r"\bis given by\b", start, required=False)
    scene_question = narration.cue(r"\b(?:the next time|the time in which|velocity again|zero velocity)\b",
                                   start, required=False)
    derivative = narration.cue(r"\b(?:velocity is given by derivative|derivative of (?:the )?displacement)\b")
    expansion = narration.cue(r"\b(?:velocity function that is|this is our velocity function)\b", derivative)
    zero = narration.cue(r"\b(?:put it equal to|set (?:it|the velocity) (?:equal to|to))\b", expansion)
    factor = narration.cue(r"\b(?:common we get|factori[sz]\w*|after taking)\b", zero)
    initial = narration.cue(r"\b(?:value of time|initial condition|t equal to 0)\b", factor)
    answer = narration.cue(r"\b(?:we can say t equal to|the particle again come to rest|second root)\b",
                           initial)
    option = narration.cue(r"\boption (?:number )?[abcd]\b", answer, required=False)

    box = question["box"]
    reading_start = narration.cue(r"\bthe displacement\b", required=False)
    reading_end = narration.cue(r"\b(?:so we have to find|so first)\b", start, required=False)
    first_line = next((index for index, line in enumerate(lines)
                       if "displacement" in line["text"].lower()), 0)
    last_line = next((index for index, line in enumerate(lines[first_line:], first_line)
                      if "velocity again" in line["text"].lower()), len(lines) - 1)
    intro = scene_intro if scene_intro is not None else start
    equation_time = scene_equation if scene_equation is not None else intro + 1.6
    question_time = scene_question if scene_question is not None else derivative
    board.reading_laser(narration, lines[first_line:last_line + 1],
                        reading_start if reading_start is not None else start,
                        min(reading_end, derivative) if reading_end is not None else derivative,
                        (question, equation_time, question_time))
    board.highlight((box["x0"] - 7, box["y0"] - 3, box["x1"] + 9, box["y1"] + 4),
                    start, (255, 207, 83, 73))
    board.write("v = ds / dt", 220, 268, derivative)
    linear, quadratic = 2 * a, 3 * b
    velocity = f"{monomial(linear, 't')} − {monomial(quadratic, 't²')}"
    width = board.write(f"v = {velocity}", 220, 342, expansion, duration=2)
    board.write("= 0", 240 + width, 342, zero)
    common = math.gcd(int(linear), int(quadratic)) if linear.is_integer() and quadratic.is_integer() else 1
    prefix = f"{common}t" if common > 1 else "t"
    remainder = f"{number(linear / common)} − {monomial(quadratic / common, 't')}"
    board.write(f"{prefix}({remainder}) = 0", 220, 415, factor, duration=1.75)
    board.stroke([(328, 470), (284, 511), (297, 508), (284, 511), (288, 498)], initial)
    board.write("t = 0  (initial rest)", 220, 521, initial + 0.45, 31, GRAY)
    board.stroke([(437, 470), (535, 511), (525, 499), (535, 511), (520, 513)], answer, color=TEAL)
    result = linear / quadratic
    width = board.write(f"t = {number(result)} s", 518, 527, answer + 0.45, 49, TEAL)
    board.stroke([(520, 585), (518 + width / 2, 581), (518 + width, 583)], answer + 1.2,
                 color=TEAL)
    mark_answer(board, lines, result, option or answer)
    particle_scene(board, a, b, narration, intro,
                   scene_rest if scene_rest is not None else intro + 1.0,
                   equation_time, question_time, answer)
    print(f"  {derivative:05.1f}s  Differentiate\n  {factor:05.1f}s  Factor"
          f"\n  {answer:05.1f}s  Answer", flush=True)


def lesson(board, points, question, lines, narration):
    a, b = points
    first = narration.cue(r"\bfind the distance\b")
    formula = narration.cue(r"\bdistance between (?:2|two) points is given\b")
    root = narration.cue(r"\bunder root\b", formula)
    y_term = narration.cue(r"\bplus y(?=\s|\d)", root)
    substitute = narration.cue(r"\b(?:doing this calculation|substitut\w*|plug\w* in)\b", y_term)
    numeric_x = narration.cue(r"\b(?:will write as|substitut\w*)\b", substitute)
    numeric_y = narration.cue(r"\b(?:plus y|and y)(?=\s|\d)", numeric_x)
    simplified = narration.cue(r"\b(?:d comes out|distance becomes|simplif\w*)\b", numeric_y)
    squared = narration.cue(r"\b(?:which will be equal|sum of (?:the )?squares)\b", simplified)
    combined = narration.cue(r"\b(?:which comes out|which gives)\b", squared)
    answer = narration.cue(r"\b(?:d is equal to|the distance is)\b", combined)
    option = narration.cue(r"\boption (?:number )?[abcd]\b", answer, required=False)
    z_cue = narration.cue(r"\bz coordinate\b", y_term, required=False)

    box = question["box"]
    board.reading_laser(narration, [question], first, formula)
    yellow = (255, 207, 83, 73)
    board.highlight((box["x0"] - 8, box["y0"] - 4, box["x1"] + 8, box["y1"] + 4),
                    first, yellow)

    x = 254
    board.write("d =", x, 210, formula)
    offset = board.write("√[(x₂ − x₁)²", x + 97, 210, root, 43, duration=2.8)
    board.write(" + (y₂ − y₁)²]", x + 97 + offset, 210, y_term, 43, duration=2.7)
    if z_cue is not None:
        board.write("In 3D, add (z₂ − z₁)² inside the root.", x, 284, z_cue,
                    29, PURPLE, 2.7, until=substitute)

    board.write("=", x + 26, 292, substitute)
    offset = board.write(f"√[{term(a[0], b[0])}", x + 97, 292, numeric_x,
                         duration=min(2.5, numeric_y - numeric_x))
    board.write(f" + {term(a[1], b[1])}]", x + 97 + offset, 292, numeric_y, duration=2.7)

    dx, dy = abs(b[0] - a[0]), abs(b[1] - a[1])
    total = dx ** 2 + dy ** 2
    distance = math.sqrt(total)
    board.write(f"=   √({number(dx)}² + {number(dy)}²)", x + 26, 374, simplified, duration=2)
    board.write(f"=   √({number(dx**2)} + {number(dy**2)})", x + 26, 456, squared, duration=1.8)
    board.write(f"= √{number(total)}", x + 377, 456, combined, duration=1.25)
    width = board.write(f"d = {number(distance)} units", x, 563, answer, 56, TEAL, 1.15)
    board.stroke([(x + 5, 626), (x + width / 2, 622), (x + width, 624)], answer + 1.1,
                 0.55, TEAL, 4)

    mark_answer(board, lines, distance, option or answer)

    diagram(board, a, b, narration, first, formula, simplified + 1.9)
    for label, time in [("Formula", formula), ("Substitution", substitute),
                        ("Simplification", simplified), ("Answer", answer)]:
        print(f"  {time:05.1f}s  {label}", flush=True)


def render(board, audio, output, duration, stage, *, threads=2, hold=0):
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS),
               "-i", "-", "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0",
               "-c:v", "libx264", "-threads", str(threads), "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "160k"]
    if hold:
        command.extend(("-af", f"apad=pad_dur={hold}"))
    command.extend(("-movflags", "+faststart", "-shortest", str(stage)))
    total = duration + hold
    frames = math.ceil(total * FPS)
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for index in range(frames):
            encoder.stdin.write(board.frame(index / FPS).tobytes())
            if index % (FPS * 10) == 0:
                print(f"  Rendered {index / FPS:>2.0f} / {total:.0f}s", flush=True)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("FFmpeg failed to encode the video.")
    os.replace(stage, output)


@contextmanager
def generation_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("AI Tutor is already generating a video. Let that job finish before starting another.") from error
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("background", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, required=True, help="Path to a whisper.cpp model")
    parser.add_argument("--font", default=FONT, help="Handwritten TTF or TTC font")
    parser.add_argument("--planner", choices=("semantic", "nvidia", "classic"), default="semantic",
                        help="Local vision model, hosted NVIDIA vision API, or original planner")
    parser.add_argument("--nvidia-key-stdin", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--full-review", action="store_true",
                        help="Run additional transcription and model review passes")
    args = parser.parse_args()
    multilingual = ROOT / ".models" / "ggml-small.bin"
    if not multilingual.is_file():
        multilingual = ROOT / ".models" / "ggml-base.bin"
    if (args.planner == "nvidia" and multilingual.is_file()
            and args.model.resolve() in {(ROOT / ".models" / name).resolve()
                                          for name in ("ggml-base.en.bin", "ggml-base.bin")}):
        args.model = multilingual
    if args.output.suffix.lower() != ".mp4" or args.output.resolve() in {
        args.background.resolve(), args.audio.resolve(), args.model.resolve()
    }:
        parser.error("Choose an .mp4 output path separate from the input files.")

    def nvidia_key():
        key = os.environ.pop("NVIDIA_API_KEY", "")
        if args.nvidia_key_stdin and not sys.stdin.isatty():
            key = sys.stdin.readline()
        elif not key:
            key = read_key()
        if not key and sys.stdin.isatty() and sys.stderr.isatty():
            with warnings.catch_warnings():
                warnings.simplefilter("error", getpass.GetPassWarning)
                try:
                    key = getpass.getpass("NVIDIA API key: ")
                except getpass.GetPassWarning:
                    parser.error("A hidden terminal prompt is unavailable. Set NVIDIA_API_KEY.")
        if not key.strip():
            parser.error("Set NVIDIA_API_KEY or enter your NVIDIA key at the terminal prompt.")
        return key

    # Consume the private pipe before OCR/FFmpeg/Whisper launch any children.
    planner_key = nvidia_key() if args.planner == "nvidia" else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (generation_lock(ROOT / ".models" / "generation.lock"),
          tempfile.TemporaryDirectory(prefix=".annotation-", dir=args.output.parent) as scratch):
        work = Path(scratch)
        print("[1/4] Reading the question image with OCR", flush=True)
        normalized = work / "slide.png"
        with Image.open(args.background) as source:
            rgb = source.convert("RGB")
            slide_bounds = (0, 0, WIDTH, HEIGHT)
            if math.isclose(rgb.width / rgb.height, WIDTH / HEIGHT, rel_tol=0.01):
                background = rgb.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
            else:
                fitted = ImageOps.contain(rgb, (WIDTH, HEIGHT), Image.Resampling.LANCZOS)
                left, top = (WIDTH - fitted.width) // 2, (HEIGHT - fitted.height) // 2
                slide_bounds = (left, top, left + fitted.width, top + fitted.height)
                background = Image.new("RGB", (WIDTH, HEIGHT), "white")
                background.paste(fitted, (left, top))
        background.save(normalized)
        ocr_key = pipeline_cache.key_for("ocr-v2", pipeline_cache.file_digest(normalized))
        lines = pipeline_cache.read("ocr", ocr_key)
        if not isinstance(lines, list):
            lines = read_slide(normalized)
            pipeline_cache.write("ocr", ocr_key, lines)
        else:
            print("  Reusing the image text positions", flush=True)
        if args.planner == "classic":
            planner, values, question, lines = classic_planner(lines)

        print("[2/4] Transcribing narration locally with Whisper", flush=True)
        mono = work / "audio.wav"
        run("ffmpeg", "-v", "error", "-i", str(args.audio), "-ac", "1", "-ar", "16000", str(mono))
        threads = 4 if args.full_review else 2
        duration = float(run("ffprobe", "-v", "error", "-show_entries", "format=duration",
                             "-of", "csv=p=0", str(mono), capture_output=True, text=True).stdout)
        model_info = args.model.stat()
        speech_engine = os.environ.get("PW_SPEECH_ENGINE", "whisper.cpp")
        speech_key = pipeline_cache.key_for(
            "speech-cpu-small-v1" if speech_engine == "faster-whisper" else "speech-v7",
            pipeline_cache.file_digest(args.audio), str(args.model.resolve()),
            model_info.st_size, model_info.st_mtime_ns, args.planner == "classic", args.full_review)
        cached_speech = pipeline_cache.read("speech", speech_key)
        transcript_document = cached_speech.get("document") if isinstance(cached_speech, dict) else None
        if not isinstance(transcript_document, dict) or not isinstance(transcript_document.get("transcription"), list):
            transcript_document = None
        timing_reference = cached_speech.get("timing_reference") if isinstance(cached_speech, dict) else None
        if transcript_document is None:
            language = "en" if ".en" in args.model.name else "auto"
            print(f"  Using {args.model.name}; automatic language detection", flush=True)
            if speech_engine == "faster-whisper" and args.planner != "classic":
                from cloud_speech import transcribe as transcribe_cpu
                print("  Using multilingual small with CPU int8 inference and word timestamps", flush=True)
                transcript_document = transcribe_cpu(mono, threads)
            elif args.planner != "classic" and duration > 45:
                try:
                    transcript_document = transcribe_windows(mono, args.model, work, threads, language=language)
                except (OSError, ValueError, subprocess.CalledProcessError):
                    print("  Check narration: independent speech windows failed. Using a continuous transcript.",
                          flush=True)
                    transcript_document = transcribe(mono, args.model, work / "words", threads, language=language)
            else:
                transcript_document = transcribe(mono, args.model, work / "words", threads, language=language)
            timing_reference = None
            if (args.planner != "classic" and ".en" not in args.model.name
                    and speech_damage(transcript_document["transcription"])[0] >= 4000):
                print("  Recovering repeated multilingual speech in independent translated windows", flush=True)
                try:
                    recovered = transcribe_windows(mono, args.model, work, threads,
                                                   language="auto", translate=True)
                    if speech_damage(recovered["transcription"]) < speech_damage(transcript_document["transcription"]):
                        transcript_document = recovered
                        transcript_document["translation_recovery"] = True
                        print("  Using the clearer recovered narration for teaching cues", flush=True)
                except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError):
                    print("  Check narration: multilingual speech recovery could not complete.", flush=True)
            if args.planner != "classic":
                timing_reference = recover_unclear_speech(transcript_document, mono, args.model, work, threads, language=language)
                if timing_reference is None:
                    timing_reference = repair_word_timing(transcript_document, mono, args.model, work, threads, language=language)
            if args.planner != "classic":
                grounded = mark_unreliable(transcript_document["transcription"])
                recovery_ranges = [(entry["offsets"]["from"], entry["offsets"]["to"])
                                   for entry in grounded if entry.get("unreliable")]
                lost = sum(last - first for first, last in recovery_ranges)
                recovery_model = ROOT / ".models" / (
                    "ggml-small.en.bin" if ".en" in args.model.name else "ggml-small.bin")
                if lost >= 12000 and recovery_model.is_file() and recovery_model.resolve() != args.model.resolve():
                    print("  Cross-checking repeated speech with a second local model", flush=True)
                    try:
                        recovered = transcribe_windows(mono, recovery_model, work, threads,
                                                       seconds=12, recovery_ranges=recovery_ranges, language=language)["transcription"]
                        grounded = replace_unreliable(grounded, mark_unreliable(recovered))
                    except (OSError, ValueError, subprocess.CalledProcessError):
                        print("  Check narration: the additional speech decode stopped.", flush=True)
                if any(entry.get("unreliable") for entry in grounded):
                    print("  Check narration: unintelligible portions cannot anchor board actions.", flush=True)
                transcript_document["transcription"] = phrase_transcript(grounded)
            pipeline_cache.write("speech", speech_key, {
                "document": transcript_document, "timing_reference": timing_reference})
        else:
            print("  Reusing the timestamped narration", flush=True)
        transcript = transcript_document["transcription"]
        if not any(LEXICAL_WORD.search(re.sub(r"\[[^\]]*\]", "", entry["text"])) for entry in transcript):
            raise ValueError("No speech could be transcribed from the narration.")
        narration = Narration(transcript_document)
        second_narration = None
        alternate_transcript = None
        verifier = ROOT / ".models" / (
            "ggml-small.en.bin" if ".en" in args.model.name else "ggml-small.bin")
        if (args.full_review and args.planner != "classic" and verifier.is_file() and
                verifier.resolve() != args.model.resolve() and semantic.SPOKEN_NUMBER.search(narration.text)):
            print("  Cross-checking spoken numbers with a second local transcript", flush=True)
            try:
                alternate_document = transcribe(mono, verifier, work / "cross-check", threads)
                second_narration = Narration(alternate_document)
                alternate_transcript = alternate_document["transcription"]
            except (OSError, ValueError, RuntimeError):
                print("  Check narration: the second transcription could not run.", flush=True)
        if args.planner != "classic":
            print("[3/4] Planning annotations from the timed lesson", flush=True)
            board = Board(background, args.font, pen=True)
            if args.planner == "nvidia":
                planner = NvidiaPlanner(planner_key)
            else:
                if not semantic.MODEL.is_file() or not semantic.VISION.is_file():
                    raise RuntimeError("Install the local vision models listed in README.md.")
                planner = partial(semantic.run_planner, low_load=not args.full_review)
            director = direct_nvidia_lesson if args.planner == "nvidia" else lesson_director.direct_lesson
            plan, timeline = director(
                normalized, lines, transcript, board, narration, duration, work, planner,
                recovery=timing_reference or alternate_transcript, numeric_verifier=second_narration,
                slide_bounds=slide_bounds)
            for review_issue in plan["review_issues"]:
                print(f"  Check annotation: {review_issue}", flush=True)
            diagnostics = StringIO()
            render_failure = None
            with redirect_stdout(diagnostics):
                try:
                    semantic.render_plan(board, lines, plan, transcript, narration, duration, slide_bounds,
                                         numeric_verifier=second_narration, timeline=timeline)
                except ValueError as error:
                    render_failure=str(error)
            print(diagnostics.getvalue(),end="",flush=True)
        else:
            print("[3/4] Planning equations, diagram and highlights", flush=True)
            board = Board(background, args.font)
            planner(board, values, question, lines, narration)
            from lesson_timeline import BoardTimeline
            plan={"actions":[],"review_issues":[],"diagram_required":False}
            timeline=BoardTimeline([],[])
            diagnostics=StringIO()
            render_failure=None
        if render_failure:
            print(f"  Check annotation: {render_failure}. Exporting the available rendered content.",flush=True)
        print("[4/4] Rendering and muxing the original narration", flush=True)
        render(board, args.audio, args.output, duration, work / "video.mp4",
               threads=threads, hold=FINAL_BOARD_HOLD if args.planner != "classic" else 0)
        report = work / "lesson-report.json"
        if report.is_file():
            report_output = args.output.with_name(args.output.stem + "-lesson.json")
            os.replace(report, report_output)
            print(f"Lesson timing and review report: {report_output}", flush=True)
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Annotation failed: {error}") from error
