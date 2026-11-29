"""Acceptance checks for the speech-to-board pipeline."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest

from PIL import Image, ImageDraw

import annotate
import lesson_director
import molecule_render
import semantic
from teaching_flow import reading_matches
from speech_evidence import anchor_time, locate_phrase, mark_unreliable, phrase_transcript, replace_unreliable


def speech(texts):
    result = []
    for index, text in enumerate(texts):
        start = 1000 + index * 3000
        tokens = [{"text": " " + word, "offsets": {"from": start + i * 250, "to": start + i * 250 + 200}}
                  for i, word in enumerate(text.split())]
        result.append({"text": text, "offsets": {"from": start, "to": start + 2600}, "tokens": tokens})
    return result


class DirectorTests(unittest.TestCase):
    def test_phrase_references_use_actual_word_timestamps(self):
        raw = speech(["One two three four five six seven eight nine ten eleven twelve"])
        first, second = phrase_transcript(raw)
        self.assertEqual(anchor_time(first, 3), 1.5)
        self.assertEqual(anchor_time(second), 3.25)
        self.assertIsNone(anchor_time(second, 5))
        self.assertEqual(first["tokens"] + second["tokens"], raw[0]["tokens"])

    def test_exact_quote_resolves_only_in_the_selected_step(self):
        transcript = speech(["mark the figure", "mark the figure again", "then change direction"])
        self.assertIsNone(locate_phrase(transcript, "mark the figure", 1, 3))
        self.assertEqual(locate_phrase(transcript, "mark the figure", 2, 2), (2, 1))
        self.assertEqual(locate_phrase(transcript, "figure again then change", 2, 3), (2, 3))
        self.assertIsNone(locate_phrase(transcript, "missing word", 1, 3))

    def test_opening_laser_uses_printed_word_boxes_and_stops_before_the_solution(self):
        tokens = ["A", "4", "kg", "block", "rests", "here"]
        boxes = [{"x0": 20 + i * 50, "y0": 20, "x1": 54 + i * 50, "y1": 40}
                 for i in range(len(tokens))]
        line = {"text": " ".join(tokens), "box": {"x0": 20, "y0": 20, "x1": 305, "y1": 40},
                "words": [{"text": value, "box": box} for value, box in zip(tokens, boxes)]}
        transcript = speech(["A four kilogram block rests here", "A different block rests here"])
        matches = reading_matches([line], transcript, 3.5)
        self.assertEqual([time for time, _, _ in matches], [1, 1.25, 1.5, 1.75, 2, 2.25])
        self.assertEqual([box for _, box, _ in matches], boxes)

    def test_storyboard_rejects_invalid_beat_and_geometry_during_a_note(self):
        transcript = speech(["The answer is ten"])
        beats = semantic.lesson_beats({"actions": [{"chunk": 1, "word": 4, "mode": "write",
                                                   "text": "Answer: 10"}]}, transcript)
        plan = lesson_director.compile_plan({"actions": [
            {"op": "stroke", "chunk": 1, "beat": [], "points": [[10, 20], [30, 40]]},
            {"op": "stroke", "chunk": 1, "beat": 1, "points": [[10, 20], [30, 40]]},
        ]}, beats, transcript, 0)
        self.assertEqual([mark["op"] for mark in plan["actions"] if mark], ["write"])
        self.assertEqual(plan["actions"][-1]["word"], 4)

    def test_bare_board_action_array_is_accepted_by_visual_pass(self):
        raw = '[{"op":"stroke","chunk":2,"points":[[10,20],[30,40]]}]'
        self.assertIsNone(semantic.extract_plan(raw))
        self.assertEqual(semantic.extract_plan(raw, allow_array=True)["actions"][0]["op"], "stroke")

    def test_decoder_loop_cannot_anchor_actions(self):
        transcript = mark_unreliable(speech([
            "Read the question", "the same wrong phrase", "the same wrong phrase",
            "the same wrong phrase", "the result is forty",
        ]))
        self.assertIsNone(anchor_time(transcript[2], 1))
        self.assertIsNone(locate_phrase(transcript, 3, 1, 5))
        self.assertIsNone(locate_phrase(transcript, "question the result", 1, 5))
        self.assertEqual(locate_phrase(transcript, "the result is forty", 1, 5), (5, 1))

    def test_alternate_decode_does_not_hide_the_remaining_gap(self):
        first = {"text": "[unreliable]", "offsets": {"from": 1000, "to": 9000}, "unreliable": True}
        replacement = {"text": "The real words", "offsets": {"from": 4000, "to": 6000}}
        merged = replace_unreliable([first], [replacement])
        self.assertEqual([entry["offsets"]["from"] for entry in merged], [1000, 4000, 6000])
        self.assertIsNone(anchor_time(merged[-1]))
        self.assertEqual(anchor_time(merged[1]), 4)

    def test_molecular_renderer_draws_parallel_bonds_with_fixed_atom_labels(self):
        marks = molecule_render.expand({
            "op": "molecule", "chunk": 7, "beat": 2,
            "atoms": [{"id": "a", "label": "C", "point": [100, 120]},
                      {"id": "b", "label": "O", "point": [340, 120]}],
            "bonds": [["a", "b", 2]],
        })
        self.assertEqual([mark["op"] for mark in marks], ["stroke", "stroke", "label", "label"])
        self.assertNotEqual(marks[0]["points"][0][1], marks[1]["points"][0][1])
        self.assertTrue(all(mark["chunk"] == 7 for mark in marks))

    def test_molecular_storyboard_keeps_all_strokes_past_the_raw_action_limit(self):
        transcript = speech([f"The structure at step {n}" for n in range(11)])
        beats = semantic.lesson_beats({"actions": [{"chunk": n, "mode": "draw"}
                                                   for n in range(1, 12)]}, transcript)
        actions = [{"op": "molecule", "id": f"state-{n}", "chunk": n, "beat": n,
                    "atoms": [{"id": "a", "label": "C", "point": [100, 120]},
                              {"id": "b", "label": "O", "point": [340, 120]}],
                    "bonds": [["a", "b", 2]]} for n in range(1, 12)]
        plan = lesson_director.compile_plan({"actions": actions}, beats, transcript, 0)
        self.assertEqual(len(plan["actions"]), 44)
        self.assertEqual(sum(mark.get("atom_label", False) for mark in plan["actions"]), 22)

    def test_molecular_renderer_rejects_excess_bonds_on_condensed_group(self):
        action = {"atoms": [{"id": "a", "label": "CH₂", "point": [100, 120]},
                            {"id": "b", "label": "O", "point": [340, 120]},
                            {"id": "c", "label": "C", "point": [100, 360]}],
                  "bonds": [["a", "b", 2], ["a", "c", 1]]}
        self.assertEqual(molecule_render.expand(action), [])

    def test_review_adds_missing_drawing_and_renderer_uses_reviewed_timeline(self):
        doc = {"transcription": speech(["This is the path", "Follow the marked path"])}
        transcript = doc["transcription"]
        img = Image.new("RGB", (1280, 720), "white")
        board = annotate.Board(img, annotate.FONT, pen=True)
        narration = annotate.Narration(doc)
        replies = iter([
            {"actions": []},  # Content inventory.
            {"actions": []},  # Complete scene; this test repairs missing board geometry.
            {"actions": [
                {"chunk": 1, "mode": "draw", "text": "", "visual": "Show the path"},
                {"chunk": 2, "mode": "point", "text": "", "visual": "Trace the path"},
            ]},
            {"actions": []},
            {"actions": [{"op": "recall", "target": "path", "chunk": 2, "beat": 2}]},
            {"status": "pass", "issues": [], "actions": [
                {"id": "path", "op": "stroke", "points": [[50, 50], [600, 70]], "chunk": 1, "word": 2, "beat": 1},
                {"op": "recall", "target": "path", "chunk": 2, "word": 3, "beat": 2},
            ]},
            {"actions": [], "issues": []},
            {"actions": [{"target": "path", "chunk": 2, "word": 3}]},
        ])
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            work = Path(tmp)
            slide = work / "slide.png"
            img.save(slide)
            plan, timeline = lesson_director.direct_lesson(
                slide, [], transcript, board, narration, 7, work,
                lambda *args, **kwargs: next(replies))
            semantic.render_plan(board, [], plan, transcript, narration, 7, timeline=timeline)
        self.assertEqual(plan["review_issues"], [])
        self.assertEqual([start for start, _, _ in timeline.events], [1.25, 4.5])
        self.assertEqual(board.reference_pointers[0]["start"], 4.5)

    def test_focused_diagram_repair_uses_the_existing_speech_anchor(self):
        doc = {"transcription": speech(["Show the upper path", "Now look at the lower path"])}
        transcript = doc["transcription"]
        image = Image.new("RGB", (1280, 720), "white")
        board = annotate.Board(image, annotate.FONT, pen=True)
        replies = iter([
            {"actions": []},  # Content inventory.
            {"actions": []},  # Complete scene.
            {"actions": [{"chunk": 2, "word": 2, "mode": "draw", "visual": "The lower path"}]},
            {"actions": []},
            {"actions": []},
            {"status": "pass", "issues": [], "actions": []},
            {"actions": [{"id": "repair-1", "op": "stroke", "beat": 1, "chunk": 1,
                          "points": [[50, 120], [600, 150]]}]},
            {"actions": [], "issues": []},
            {"actions": [{"target": "repair-1", "chunk": 2, "word": 3}]},
        ])
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            work = Path(tmp)
            slide = work / "slide.png"
            image.save(slide)
            plan, timeline = lesson_director.direct_lesson(
                slide, [], transcript, board, annotate.Narration(doc), 7, work,
                lambda *args, **kwargs: next(replies))
        self.assertEqual(plan["review_issues"], [])
        self.assertEqual([(start, action["op"]) for start, _, action in timeline.events
                          if action["op"] == "stroke"], [(4.25, "stroke")])
        self.assertTrue(any(action.get("reference_track") for _, _, action in timeline.events))

    def test_visual_pointer_coordinates_require_visible_ink(self):
        img = Image.new("RGB", (1280, 720), "white")
        ImageDraw.Draw(img).line((130, 80, 280, 100), fill="black", width=4)
        board = annotate.Board(img, annotate.FONT)
        self.assertIsNotNone(semantic.locate_pointer(board, [], {"region": [95, 100, 225, 155]}))
        self.assertIsNone(semantic.locate_pointer(board, [], {"region": [500, 500, 600, 600]}))
        self.assertIsNone(semantic.locate_pointer(board, [], {"region": [0, 0, 1000, 1000]}))

    def test_sequence_adds_each_relationship_at_its_own_spoken_time(self):
        transcript = speech(["surface area increases", "resistance increases", "it falls slower"])
        beats = semantic.lesson_beats({"actions": [
            {"chunk": index, "mode": "write", "text": phrase["text"]}
            for index, phrase in enumerate(transcript, 1)
        ]}, transcript)
        sequence = [{"beat": index, "chunk": index, "word": 2, "text": phrase["text"], "link_from": index - 1}
                    for index, phrase in enumerate(transcript, 1)]
        plan = lesson_director.compile_plan({"actions": []}, beats, transcript, 0, sequence)
        board = annotate.Board(Image.new("RGB", (1280, 720), "white"), annotate.FONT, pen=True)
        narration = annotate.Narration({"transcription": transcript})
        timeline = semantic.compile_board_timeline(board, [], plan, transcript, narration, 10)
        self.assertEqual(timeline.issues, [])
        self.assertEqual([action["op"] for _, _, action in timeline.events],
                         ["label", "arrow", "label", "arrow", "label"])
        self.assertEqual([start for start, _, action in timeline.events if action["op"] == "arrow"],
                         [4.25, 7.25])
