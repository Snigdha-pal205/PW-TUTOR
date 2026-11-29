"""Regression checks for grounded visual actions and stable board objects."""

from contextlib import redirect_stdout
from io import StringIO
import unittest
from PIL import Image

from annotate import Board, FONT
import lesson_timeline
import semantic


class TimelineTests(unittest.TestCase):
    def test_laser_only_points_to_existing_visible_marks(self):
        plan = lesson_timeline.resolve_objects([
            {"op": "recall", "target": "path"},
            {"op": "stroke", "id": "path", "pen_time": .4, "clear_at": 4.5},
            {"op": "recall", "target": "path", "beat": 1},
            {"op": "recall", "target": "path"},
            {"op": "laser", "target": "slide:2", "target_text": "weight"},
        ])
        times = [1, 2, 3, 5, 6]
        region = {"x0": 10, "y0": 10, "x1": 80, "y1": 30}
        timeline = lesson_timeline.validate(
            [(time, i, action) for i, (time, action) in enumerate(zip(times, plan), 1)],
            10, [{"mode": "point"}],
            lambda action: region if (action["target"], action.get("target_text")) == (2, "weight") else None,
        )
        self.assertEqual([index for _, index, _ in timeline.events], [2, 3, 5])
        self.assertEqual(timeline.events[-1][2]["verified_region"], region)
        self.assertEqual(len(timeline.issues), 1)

    def test_missing_diagram_is_flagged_even_with_a_written_note(self):
        timeline = lesson_timeline.validate(
            [(2, 1, {"op": "write", "text": "Explanation", "beat": 1, "pen_time": .5})],
            4, [{"mode": "draw"}, {"mode": "listen"}], lambda *_: None,
        )
        self.assertEqual(len(timeline.events), 1)
        self.assertEqual(timeline.issues, ["Teaching step 1 has no verified draw action."])

    def test_approximate_cue_and_unverified_answer_are_withheld(self):
        class Speech:
            text = "start the example reveal the answer"
            tokens = [(0, 5, 1), (6, 9, 1.2), (10, 17, 1.4),
                      (18, 24, 5), (25, 28, 5.2), (29, 35, 5.4)]

        transcript = [
            {"offsets": {"from": 1000, "to": 3000}, "text": "start the example"},
            {"offsets": {"from": 5000, "to": 7000}, "text": "reveal the answer"},
        ]
        actions = [
            {"op": "arrow", "points": [[0, 0], [10, 10]], "chunk": 1,
             "cue": "start the example incorrectly"},
            {"op": "write", "chunk": 1, "cue": "start the example", "text": "x = 7",
             "result_text": "= 7", "result_cue": "unknown result", "result_chunk": 2},
            {"op": "write", "chunk": 1, "cue": "start the example", "text": "y",
             "result_text": "= 4", "result_cue": "reveal the answer", "result_chunk": 2},
        ]
        with redirect_stdout(StringIO()):
            result = semantic.normalize_actions({"beats": [], "actions": actions}, transcript, Speech(), 8)
        self.assertEqual([index for _, index, _ in result], [2, 3])
        self.assertEqual(result[0][2]["text"], "x")
        self.assertEqual(result[0][2]["result_text"], "")
        self.assertEqual(result[1][2]["result_time"], 5.4)

    def test_transform_reveals_only_at_the_second_cue(self):
        class Speech:
            text = "initial state now changes"
            tokens = [(0, 7, 1), (8, 13, 1.3), (14, 17, 5), (18, 25, 5.2)]

        transcript = [
            {"text": "initial state", "offsets": {"from": 1000, "to": 3000}},
            {"text": "now changes", "offsets": {"from": 5000, "to": 7000}},
        ]
        beats = semantic.lesson_beats({"actions": [
            {"mode": "transform", "chunk": 1, "end_chunk": 2, "cue": "initial state",
             "change": {"before": "A", "after": "B", "after_chunk": 2, "after_cue": "now changes"}},
        ]}, transcript)
        plan = semantic.apply_lesson_beats({"actions": []}, beats, len(transcript), 0)
        events = semantic.normalize_actions(plan, transcript, Speech(), 8)
        timeline = lesson_timeline.validate(semantic.pace_pen(events, 8), 8, beats, lambda *_: None)
        self.assertEqual(timeline.issues, [])
        self.assertEqual(timeline.events[0][0], 1)
        self.assertGreaterEqual(timeline.events[-1][0], 5)
        self.assertEqual(timeline.events[-1][2]["text"], "B")

    def test_renderer_resolves_the_same_mark_for_drawing_and_laser(self):
        class Speech:
            text = "draw the line follow the line"
            tokens = [(0, 4, 1), (5, 8, 1.2), (9, 13, 1.4),
                      (14, 20, 5), (21, 24, 5.2), (25, 29, 5.4)]

        transcript = [
            {"text": "draw the line", "offsets": {"from": 1000, "to": 3000}},
            {"text": "follow the line", "offsets": {"from": 5000, "to": 7000}},
        ]
        plan = {"beats": [], "actions": [
            {"op": "stroke", "id": "route", "points": [[100, 130], [650, 130]],
             "chunk": 1, "cue": "draw the line"},
            {"op": "recall", "target": "route", "chunk": 2, "cue": "follow the line"},
        ]}
        board = Board(Image.new("RGB", (1280, 720), "white"), FONT, pen=True)
        with redirect_stdout(StringIO()):
            semantic.render_plan(board, [], plan, transcript, Speech(), 8)
        points = board.marks[0][0]
        self.assertEqual(len(board.lasers), 1)
        beam_x, _, width, start, hold = board.lasers[0]
        self.assertEqual((beam_x, width), (points[0][0], points[-1][0] - points[0][0]))
        self.assertEqual(start, 5)
        self.assertGreater(hold, 1)
