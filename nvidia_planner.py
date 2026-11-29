"""Use NVIDIA's hosted vision API for the annotation plan."""

import base64
from http.client import HTTPException
from io import BytesIO
import json
import os
import socket
import ssl
import subprocess
import sys
import time
from threading import Event, Thread
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener

from PIL import Image, ImageChops

from semantic import extract_plan

ENDPOINT = "https://integrate.api.nvidia.com/v1/chat/completions"
MISTRAL_LARGE = "mistralai/mistral-large-4-1t-a52b"
NEMOTRON_VL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
DEFAULT_MODEL = NEMOTRON_VL
NANO_OMNI = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
COMPACT_PLAN = (
    "\n\nReturn only a compact JSON object with the requested fields. "
    "Use no markdown, commentary, or repeated actions. Preserve the main explanation, "
    "the conclusion, all content-inventory coverage IDs, selected notes, and necessary diagram details. "
    "Keep labels and quotes short, and use only the points needed for each stroke."
)


SVG_SCENE_SCHEMA = {
    'type':'object','additionalProperties':False,
    'required':['diagram_kind','reason','actions','issues'],
    'properties':{
        'diagram_kind':{'type':'string'},'reason':{'type':'string'},
        'issues':{'type':'array','items':{'type':'string'}},
        'actions':{'type':'array','maxItems':1,'items':{
            'type':'object','additionalProperties':False,
            'required':['id','op','purpose','svg','objects'],
            'properties':{
                'id':{'type':'string'},'op':{'type':'string','enum':['svg']},
                'purpose':{'type':'string'},'svg':{'type':'string'},
                'objects':{'type':'array','minItems':1,'maxItems':48,'items':{
                    'type':'object','additionalProperties':False,'required':['id','purpose'],
                    'properties':{'id':{'type':'string'},'purpose':{'type':'string'}}}}
            }
        }}
    }
}


class TransientPlannerError(RuntimeError):
    """A stalled or interrupted request that can be retried once."""


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def tls_context():
    context = ssl.create_default_context()
    if sys.platform == "darwin":
        try:
            roots = subprocess.check_output([
                "/usr/bin/security", "find-certificate", "-a", "-p",
                "/System/Library/Keychains/SystemRootCertificates.keychain",
            ], text=True, stderr=subprocess.DEVNULL)
            if roots.strip():
                context.load_verify_locations(cadata=roots)
        except (OSError, subprocess.CalledProcessError):
            raise RuntimeError("Could not load the macOS certificates for NVIDIA.") from None
    return context


def slide_content(slide, *, close_up=True):
    data = base64.b64encode(slide.read_bytes()).decode("ascii")
    yield {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}
    if not close_up:
        return
    with Image.open(slide) as source:
        gray = source.convert("L")
        ink = ImageChops.invert(gray).point(lambda level: 255 if level > 85 else 0)
        box = ink.getbbox()
        if box is None or box[3] - box[1] > gray.height * 0.55:
            return
        left, top, right, bottom = box
        crop = source.crop((max(0, left - 12), max(0, top - 12),
                            min(source.width, right + 12), min(source.height, bottom + 12)))
        crop.thumbnail((1600, 720))
        buffer = BytesIO()
        crop.save(buffer, format="PNG")
        yield {"type": "text", "text": "A close-up of the same slide for reading the printed question."}
        data = base64.b64encode(buffer.getvalue()).decode("ascii")
        yield {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}


class NvidiaPlanner:
    def __init__(self, key):
        from nvidia_auth import normalize_key
        self._key = normalize_key(key)
        if not self._key or any(not ("!" <= c <= "~") for c in self._key):
            raise ValueError("Enter a valid NVIDIA API key.")
        self.model = os.environ.get("NVIDIA_MODEL", "").strip() or DEFAULT_MODEL
        self.fallback_model = os.environ.get("NVIDIA_FALLBACK_MODEL", "").strip()
        self._client = build_opener(NoRedirect(), HTTPSHandler(context=tls_context()))

    def __call__(self, slide, prompt, prompt_path, *, allow_empty=False,
                 retry_invalid=False, low_load=False, quick=False, reference_images=(), allow_array=False, text_only=False):
        stage_key = getattr(prompt_path, "stem", "")
        stage = {
            "lesson-plan": "complete diagram and written working",
            "lesson-repair": "geometry and timing repair",
            "inventory": "full transcript content inventory",
            "reasoning": "writing and explanation script",
            "script-review": "writing coverage review",
            "scene-completion": "diagram detail completion",
            "reveal-completion": "missing diagram reveal completion",
            "scene": "diagram design",
            "scene-repair": "diagram operation and geometry repair",
            "scene-arrows": "diagram direction and alignment",
            "presentation": "slide placement and question highlights",
            "scientific-audit": "independent scientific review",
            "diagram-clarity": "diagram meaning and readability",
            "scene-review": "diagram review",
            "board": "speech timing",
            "review": "lesson review",
            "diagram-repair": "diagram repair",
            "final-review": "final visual review",
            "references": "continuous laser references",
        }.get(stage_key, "continuous laser references" if stage_key.startswith("references-")
              else "annotation planning")
        print(f"  NVIDIA · {self.model} · {stage}", flush=True)
        references = []
        for path in reference_images:
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            description = ("Complete generated diagram for review."
                           if path.name == "diagram-preview.png"
                           else "Draft video frames for review, with elapsed seconds above each frame.")
            references.append({"type": "text", "text": description})
            references.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}})
        payload = {
            "model": self.model,
            "stream": True,
            "max_tokens": 8192,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                *([] if text_only else slide_content(slide, close_up=not references)),
                *references,
            ]}],
        }
        if self.model == MISTRAL_LARGE:
            payload["reasoning_effort"] = "low"
            payload["response_format"] = {"type": "json_object"}
            payload["temperature"] = .5
            payload["top_p"] = 1
            payload["frequency_penalty"] = 0
            payload["presence_penalty"] = 0
        elif self.model == NANO_OMNI:
            payload["reasoning_budget"] = 1024 if quick else 6144
            payload["temperature"] = 0.2
        elif self.model == NEMOTRON_VL:
            payload["max_tokens"] = 16384
            payload["chat_template_kwargs"] = {"enable_thinking": False}
            payload["temperature"] = 0.2
            payload["top_p"] = 0.95
            payload["seed"] = 42
        if self.model == NEMOTRON_VL and stage_key in ('scene','scene-repair','scene-review'):
            payload['response_format']={'type':'json_schema','json_schema':{
                'name':'svg_diagram_scene','strict':True,'schema':SVG_SCENE_SCHEMA}}
        if self.model == NEMOTRON_VL and stage_key=='diagram-clarity':
            schema={'type':'object','additionalProperties':False,'required':['verdict','actions','issues'],
                    'properties':{'verdict':{'type':'string','enum':['pass','replace','remove']},
                                  'actions':SVG_SCENE_SCHEMA['properties']['actions'],
                                  'issues':SVG_SCENE_SCHEMA['properties']['issues']}}
            payload['response_format']={'type':'json_schema','json_schema':{'name':'svg_diagram_inspection','strict':True,'schema':schema}}
        headers = {
            "Authorization": f"Bearer {self._key}",
            "Accept": "text/event-stream",
            "Content-Type": "application/json",
        }
        compact = False
        deadline = time.monotonic() + 360
        while True:
            request = Request(ENDPOINT, data=json.dumps(payload).encode("utf-8"), headers=headers)
            stopped = Event()
            began = time.monotonic()
            activity = {"started": began, "answer": 0, "reasoning": 0, "last_answer": began, "last_progress": began,
                        "answer_limit": 60,"reasoning_limit":8192}

            def show_progress():
                while not stopped.wait(12):
                    elapsed = round(time.monotonic() - began)
                    if activity["answer"]:
                        detail = f"answer received {activity['answer']} characters"
                    elif activity["reasoning"]:
                        detail = f"reasoning received {activity['reasoning']} characters; waiting for answer"
                    else:
                        detail = "waiting for first model output"
                    print(f"  NVIDIA progress · {stage} · {detail} · {elapsed}s", flush=True)

            progress = Thread(target=show_progress, daemon=True)
            progress.start()
            try:
                content = self._complete(request, deadline=deadline, activity=activity)
            except TransientPlannerError as error:
                if compact or deadline - time.monotonic() < 30:
                    raise RuntimeError(f"NVIDIA {stage} could not complete: {error}") from None
                if self.model == MISTRAL_LARGE and self.fallback_model and self.fallback_model != self.model:
                    self.model = self.fallback_model
                    payload["model"] = self.model
                    for field in ("reasoning_effort", "response_format", "reasoning_budget", "chat_template_kwargs"):
                        payload.pop(field, None)
                    if self.model == NEMOTRON_VL:
                        payload["chat_template_kwargs"] = {"enable_thinking": False}
                    elif self.model == NANO_OMNI:
                        payload["reasoning_budget"] = 1024
                    print(f"  NVIDIA Mistral could not produce the plan promptly. Switching to {self.model}.",
                          flush=True)
                else:
                    print("  NVIDIA did not finish its answer. Retrying once with a compact JSON request.", flush=True)
                content = None
            except RuntimeError as error:
                raise RuntimeError(f"NVIDIA {stage} failed: {error}") from None
            finally:
                stopped.set()
                progress.join(timeout=.1)
            if content is None:
                if compact:
                    raise RuntimeError(f"NVIDIA {stage} returned an incomplete answer on both attempts. No complete JSON plan was received.")
                print("  Requesting a compact complete response.", flush=True)
            else:
                plan = extract_plan(content, allow_empty=allow_empty, allow_array=allow_array)
                if plan is not None:
                    print(f"  NVIDIA · {stage} completed in {time.monotonic() - began:.1f}s", flush=True)
                    plan["_model"] = self.model
                    return plan
                import pipeline_cache
                pipeline_cache.write('nvidia-invalid',pipeline_cache.key_for(stage,content),{'stage':stage,'content':content})
                if compact or not retry_invalid:
                    raise RuntimeError("NVIDIA returned no valid annotation plan.")
                print("  Retrying an incomplete JSON plan with a compact response.", flush=True)
            if deadline - time.monotonic() < 30:
                raise RuntimeError(f"NVIDIA {stage} exceeded its planning time.")
            compact = True
            payload["messages"][0]["content"][0]["text"] = prompt + COMPACT_PLAN
            if self.model == MISTRAL_LARGE:
                payload["max_tokens"] = 8192
                payload["reasoning_effort"] = "low"
            elif self.model == NEMOTRON_VL:
                payload["max_tokens"] = 16384
                payload["chat_template_kwargs"] = {"enable_thinking": False}
            elif self.model == NANO_OMNI:
                payload["reasoning_budget"] = 1024

    def _stream_response(self, response, deadline, activity):
        fragments = []
        finish = None
        data_lines = []

        def consume(data):
            nonlocal finish
            if data == "[DONE]":
                return True
            event = json.loads(data)
            if "error" in event:
                raise TransientPlannerError("NVIDIA interrupted its streaming response.")
            for choice in event.get("choices", []):
                delta = choice.get("delta") or {}
                reasoning = delta.get("reasoning_content")
                if isinstance(reasoning, str):
                    activity["reasoning"] += len(reasoning)
                    if reasoning:
                        activity["last_progress"] = time.monotonic()
                content = delta.get("content")
                if isinstance(content, str) and content:
                    fragments.append(content)
                    activity["answer"] += len(content)
                    activity["last_answer"] = time.monotonic()
                    activity["last_progress"] = activity["last_answer"]
                if choice.get("finish_reason") is not None:
                    finish = choice["finish_reason"]
            return False

        while True:
            now = time.monotonic()
            if now >= deadline:
                raise TransientPlannerError("The NVIDIA response exceeded the stage time limit.")
            if not activity["answer"] and now - activity["started"] >= activity.get("answer_limit", 240):
                raise TransientPlannerError("The selected model did not start a lesson answer promptly.")
            if not activity["answer"] and activity["reasoning"]>activity.get("reasoning_limit",8192):
                raise TransientPlannerError("The model produced reasoning instead of the requested JSON answer despite disabled thinking.")
            if now - activity["last_progress"] >= 45:
                raise TransientPlannerError("NVIDIA sent no model output for 45 seconds.")
            line = response.readline()
            if not line:
                if data_lines:
                    consume("\n".join(data_lines))
                break
            line = line.decode("utf-8").rstrip("\r\n")
            if not line:
                if data_lines:
                    done = consume("\n".join(data_lines))
                    data_lines = []
                    if done:
                        break
                if finish is not None:
                    break
            elif line.startswith("data:"):
                data_lines.append(line[5:].lstrip())
            # SSE comments and event IDs are heartbeats, not response content.
        if finish == "length":
            return None
        content = "".join(fragments)
        if finish != "stop":
            try:
                complete = json.loads(content)
            except ValueError:
                raise TransientPlannerError("NVIDIA closed the stream before completing the plan.") from None
            if not isinstance(complete, dict) or not isinstance(complete.get("actions"), list):
                raise TransientPlannerError("NVIDIA closed the stream before completing the plan.")
        return content

    def _complete(self, request, *, deadline=None, activity=None):
        deadline = deadline if deadline is not None else time.monotonic() + 360
        activity = activity if activity is not None else {
            "started": time.monotonic(), "answer": 0, "reasoning": 0, "last_answer": time.monotonic(), "last_progress": time.monotonic()}
        timeout = min(35, max(1, deadline - time.monotonic()))
        try:
            with self._client.open(request, timeout=timeout) as response:
                headers = getattr(response, "headers", None)
                content_type = headers.get("Content-Type", "") if headers is not None else ""
                if "text/event-stream" in content_type.lower():
                    content = self._stream_response(response, deadline, activity)
                    if content is None:
                        return None
                else:
                    choice = json.load(response)["choices"][0]
                    if choice.get("finish_reason") == "length":
                        return None
                    content = choice["message"]["content"]
        except HTTPError as error:
            status = error.code
            error.close()
            if status in (408, 500, 502, 503, 504):
                raise TransientPlannerError(f"NVIDIA temporarily failed with HTTP {status}.") from None
            advice = {
                401: "Check your NVIDIA API key.",
                403: "Check your NVIDIA account's access to the selected model.",
                404: "Check that the selected NVIDIA model is available through the API.",
                429: "The account reached a request limit. Try again later.",
            }
            raise RuntimeError(
                f"NVIDIA planner request failed (HTTP {status}). "
                + advice.get(status, "Try again or check the model configuration.")
            ) from None
        except (URLError, OSError, HTTPException) as error:
            reason = error.reason if isinstance(error, URLError) else error
            if isinstance(reason, ssl.SSLCertVerificationError):
                message = "Could not verify NVIDIA's HTTPS certificate."
            elif isinstance(reason, socket.gaierror):
                message = "Could not resolve the NVIDIA API address. Check your network connection."
            elif isinstance(reason, TimeoutError):
                message = "The NVIDIA planning request timed out."
            else:
                message = "The connection to the NVIDIA planner was interrupted."
            if not isinstance(reason, (ssl.SSLCertVerificationError, socket.gaierror)):
                raise TransientPlannerError(message) from None
            raise RuntimeError(message) from None
        except (ValueError, KeyError, IndexError, TypeError):
            raise TransientPlannerError("NVIDIA returned an incomplete or unexpected response.") from None
        if not isinstance(content, str):
            raise RuntimeError("NVIDIA returned an empty planning response.")
        if self._key in content:
            raise RuntimeError("NVIDIA returned a planning response containing a credential.")
        return content
