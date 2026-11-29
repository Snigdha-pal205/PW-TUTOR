"""Regression tests for cut-off NVIDIA responses."""

from contextlib import redirect_stdout
from io import BytesIO, StringIO
import json
import unittest
from unittest.mock import patch

from nvidia_planner import DEFAULT_MODEL, NEMOTRON_VL, NvidiaPlanner, TransientPlannerError


def completion(reason, content):
    return BytesIO(json.dumps({
        "choices": [{"finish_reason": reason, "message": {"content": content}}],
    }).encode())


class NvidiaPlannerTests(unittest.TestCase):
    def setUp(self):
        with (patch.dict("os.environ", {"NVIDIA_MODEL": DEFAULT_MODEL}),
              patch("nvidia_planner.tls_context"), patch("nvidia_planner.build_opener")):
            self.planner = NvidiaPlanner("dummy-key")

    def test_retries_cutoff_reusing_input(self):
        self.planner._client.open.side_effect = [
            completion("length", None),
            completion("stop", '{"actions": [{"op": "write", "chunk": 1}]}'),
        ]
        image = {"type": "image_url", "image_url": {"url": "fixture"}}
        with patch("nvidia_planner.slide_content", return_value=[image]), redirect_stdout(StringIO()):
            plan = self.planner(None, "Original lesson", None)
        self.assertEqual(plan["actions"][0]["chunk"], 1)
        first, second = [json.loads(call.args[0].data)
                         for call in self.planner._client.open.call_args_list]
        self.assertEqual(first["messages"][0]["content"][1:], second["messages"][0]["content"][1:])
        self.assertTrue(second["messages"][0]["content"][0]["text"].startswith("Original lesson"))
        for request in (first,second):
            self.assertEqual(request["model"],NEMOTRON_VL)
            self.assertFalse(request["chat_template_kwargs"]["enable_thinking"])
            self.assertEqual(request["max_tokens"],16384)
            self.assertEqual(request["seed"],42)

    def test_diagram_request_disables_thinking_even_when_not_quick(self):
        self.planner._client.open.return_value=completion("stop",'{"actions": [{"op": "stroke"}]}')
        with patch("nvidia_planner.slide_content",return_value=[]),redirect_stdout(StringIO()):
            self.planner(None,"Design the diagram",None,quick=False)
        payload=json.loads(self.planner._client.open.call_args.args[0].data)
        self.assertFalse(payload["chat_template_kwargs"]["enable_thinking"])

    def test_svg_scene_requests_use_a_bounded_json_schema(self):
        from pathlib import Path
        self.planner._client.open.return_value=completion('stop','{"actions": []}')
        with patch('nvidia_planner.slide_content',return_value=[]),redirect_stdout(StringIO()):
            self.planner(None,'Design the diagram',Path('/tmp/scene.txt'),allow_empty=True)
        payload=json.loads(self.planner._client.open.call_args.args[0].data)
        schema=payload['response_format']['json_schema']
        self.assertTrue(schema['strict'])
        actions=schema['schema']['properties']['actions']
        self.assertEqual(actions['maxItems'],1)
        self.assertEqual(actions['items']['properties']['op']['enum'],['svg'])

    def test_stall_retries_same_model_without_enabling_thinking(self):
        with patch.object(self.planner,"_complete",side_effect=[TransientPlannerError("No answer"),'{"actions": [{"op": "write"}]}']) as complete,\
             patch("nvidia_planner.slide_content",return_value=[]),redirect_stdout(StringIO()):
            self.planner(None,"Design the diagram",None,quick=False)
        for call in complete.call_args_list:
            payload=json.loads(call.args[0].data)
            self.assertEqual(payload['model'],NEMOTRON_VL)
            self.assertFalse(payload['chat_template_kwargs']['enable_thinking'])

    def test_excess_reasoning_is_interrupted_before_full_token_budget(self):
        response=BytesIO(('data: '+json.dumps({'choices':[{'delta':{'reasoning_content':'x'*9000}}]})+'\n\n').encode())
        import time
        now=time.monotonic()
        activity={'started':now,'answer':0,'reasoning':0,'last_progress':now,'last_answer':now}
        with self.assertRaisesRegex(TransientPlannerError,'reasoning instead'):
            self.planner._stream_response(response,now+120,activity)

    def test_fails_cleanly_after_second_cutoff(self):
        self.planner._client.open.side_effect = [
            completion("length", None),
            completion("length", '{"actions": [{"op": "write"}]}'),
        ]
        with patch("nvidia_planner.slide_content", return_value=[]), redirect_stdout(StringIO()):
            with self.assertRaisesRegex(RuntimeError, "both attempts"):
                self.planner(None, "Original lesson", None)
        self.assertEqual(self.planner._client.open.call_count, 2)

    def test_successful_plan_takes_one_request(self):
        self.planner._client.open.return_value = completion("stop", '{"actions": [{"op": "write"}]}')
        with patch("nvidia_planner.slide_content", return_value=[]):
            self.planner(None, "Original lesson", None)
        self.planner._client.open.assert_called_once()
