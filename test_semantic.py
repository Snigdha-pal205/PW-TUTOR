"""Regression checks for diagram legibility and timing."""

import unittest
from pathlib import Path

from semantic import (apply_lesson_beats, curve_points, label_position, lesson_beats,
                      normalize_actions, pace_pen, request_plan, separate_arrow)


class DiagramTests(unittest.TestCase):
    def test_curve_keeps_its_endpoints_and_bends_between_them(self):
        points = curve_points([[10, 90], [10, 5], [170, 5], [170, 90]])
        self.assertEqual((points[0], points[-1]), ((10, 90), (170, 90)))
        self.assertLess(points[len(points) // 2][1], 50)
        self.assertEqual(curve_points([[1, 1], [8, 8]]), [])

    def test_outline_keeps_written_steps_and_anchors_late_drawing(self):
        transcript = [{"text": "First relationship"}, {"text": "Then the result"}]
        beats = lesson_beats({"actions": [
            {"chunk": 1, "end_chunk": 1, "cue": "First relationship", "text": "Two parts carry the load."},
            {"chunk": 2, "cue": "the result", "text": "Both are needed."},
        ]}, transcript)
        plan = apply_lesson_beats({"actions": [
            {"op": "curve", "beat": 1, "chunk": 2, "cue": "the result"},
            {"op": "write", "text": "Both are needed."},
        ]}, beats, len(transcript), 0)
        self.assertEqual(plan["actions"][0]["chunk"], 1)
        self.assertEqual(plan["actions"][0]["cue"], "First relationship")
        self.assertEqual(plan["actions"][1], {})
        self.assertEqual([action["text"] for action in plan["actions"] if action.get("outline_note")],
                         ["Two parts carry the load.", "Both are needed."])

    def test_missing_drawing_retries_without_dropping_explanation(self):
        replies = iter([
            {"actions": [{"chunk": 1, "cue": "the path", "text": "The route bends.",
                          "visual": "Show the route."}]},
            {"actions": [{"op": "label", "chunk": 1, "cue": "the path", "text": "Route"}]},
            {"actions": [{"op": "curve", "beat": 1, "points": [[0, 0], [5, 0], [7, 1], [7, 8]]}]},
        ])
        transcript = [{"text": "the path", "offsets": {"from": 0, "to": 1200}}]
        plan = request_plan(None, [], transcript, Path("."), understand_first=True,
                            inference=lambda *args, **kwargs: next(replies))
        self.assertEqual([action["op"] for action in plan["actions"]], ["curve", "write"])
        self.assertEqual(plan["actions"][1]["text"], "The route bends.")

    def test_labels_avoid_existing_labels_and_lines(self):
        region = (0, 0, 320, 200)
        line = [(x, 95) for x in range(10, 310, 3)]
        anchors = [(135, 90)] * 5
        boxes = []
        for anchor in anchors:
            placement = label_position(anchor, 84, 24, region, boxes, line)
            self.assertIsNotNone(placement)
            _, _, box = placement
            self.assertFalse(box[1] < 95 < box[3])
            for previous in boxes:
                self.assertTrue(box[2] <= previous[0] or previous[2] <= box[0] or
                                box[3] <= previous[1] or previous[3] <= box[1])
            boxes.append(box)

    def test_crowded_layout_never_overprints_a_label(self):
        self.assertIsNone(label_position((20, 20), 30, 20, (0, 0, 80, 80),
                                         [(0, 0, 80, 80)], []))

    def test_overlapping_return_arrow_gets_its_own_lane(self):
        down = ((50, 15), (50, 100))
        self.assertNotEqual(separate_arrow(down[1], down[0], [down]), down[::-1])
        outward = ((50, 15), (50, 0))
        self.assertEqual(separate_arrow(*outward, [down]), outward)

    def test_replacing_a_label_preserves_the_rest_of_the_diagram(self):
        class Speech:
            text = "before after"
            tokens = [(0, 6, 1.0), (7, 12, 3.0)]

        transcript = [
            {"text": "before", "offsets": {"from": 1000, "to": 3000}},
            {"text": "after", "offsets": {"from": 3000, "to": 5000}},
        ]
        result = normalize_actions({"actions": [
            {"op": "rect", "chunk": 1, "cue": "before", "points": [[0, 0], [120, 70]]},
            {"op": "label", "chunk": 1, "cue": "before", "points": [[140, 60]], "text": "Before"},
            {"op": "label", "chunk": 2, "cue": "after", "replaces": 2, "text": "After"},
        ]}, transcript, Speech(), 5)
        baseline, first, changed = result
        self.assertNotIn("clear_at", baseline[2])
        self.assertEqual(first[2]["clear_at"], changed[0])
        self.assertEqual(first[2]["points"], changed[2]["points"])
        paced = pace_pen(result, 5)
        self.assertLessEqual(paced[0][0] + paced[0][2]["pen_time"], paced[1][0])


if __name__ == "__main__":
    unittest.main()
