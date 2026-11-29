"""GPU inference and resumable exports for the interactive Colab notebook."""

from dataclasses import dataclass
import gc
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time

from PIL import Image, ImageOps

import annotate
import lesson_director
import semantic
from speech_evidence import mark_unreliable, phrase_transcript

SPEECH_MODEL = "openai/whisper-large-v3-turbo"
COLAB_FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
FONT = str(COLAB_FONT) if COLAB_FONT.is_file() else annotate.FONT
CACHE_VERSION = 5


@dataclass(frozen=True)
class Job:
    folder: Path
    slide: Path
    audio: Path
    bounds: tuple
    duration: float
    signature: str
    planner_model: str
    full_review: bool
    transcript_path: Path


def input_signature(slide, audio, planner_model, full_review):
    digest = hashlib.sha256()
    for file in (slide, audio):
        with file.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    digest.update(json.dumps([CACHE_VERSION, SPEECH_MODEL, planner_model, full_review]).encode())
    return digest.hexdigest()


def save_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    pending.replace(path)


def prepare(slide, audio, root, planner_model, full_review):
    signature = input_signature(slide, audio, planner_model, full_review)
    folder = root / signature[:20]
    folder.mkdir(parents=True, exist_ok=True)
    with Image.open(slide) as image:
        fitted = ImageOps.contain(ImageOps.exif_transpose(image).convert("RGB"),
                                  (annotate.WIDTH, annotate.HEIGHT), Image.Resampling.LANCZOS)
    left, top = (annotate.WIDTH - fitted.width) // 2, (annotate.HEIGHT - fitted.height) // 2
    canvas = Image.new("RGB", (annotate.WIDTH, annotate.HEIGHT), "white")
    canvas.paste(fitted, (left, top))
    normalized = folder / "slide.png"
    canvas.save(normalized)
    duration = float(annotate.run(
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "csv=p=0", str(audio), capture_output=True, text=True).stdout.strip())
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Choose a narration file with a valid audio duration.")
    with audio.open("rb") as stream:
        audio_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    transcript_root = root / "transcripts"
    transcript_root.mkdir(exist_ok=True)
    transcript_path = transcript_root / f"{CACHE_VERSION}-{audio_hash}.json"
    return Job(folder, normalized, audio, (left, top, left + fitted.width, top + fitted.height),
               duration, signature, planner_model, full_review, transcript_path)


def word_chunks(words, duration):
    """Adapt the timestamped ASR output to the renderer's existing transcript format."""
    transcript, group = [], []
    for item in words:
        text = item["text"].strip()
        start, end = item["timestamp"]
        if not text or start is None or not math.isfinite(start) or not 0 <= start < duration:
            continue
        if end is None or not math.isfinite(end):
            end = start + 0.28
        start_ms = round(start * 1000)
        end_ms = round(max(start, min(duration, end)) * 1000)
        if group and (start_ms - group[0]["offsets"]["from"] >= 5200 or
                      start_ms - group[-1]["offsets"]["to"] >= 800):
            append_chunk(transcript, group)
            group = []
        group.append({"text": " " + text, "offsets": {"from": start_ms, "to": end_ms}})
        if text.endswith((".", "?", "!", "।")) and len(group) >= 3:
            append_chunk(transcript, group)
            group = []
    if group:
        append_chunk(transcript, group)
    if not transcript:
        raise ValueError("No usable speech timestamps were found in the narration.")
    return {"transcription": phrase_transcript(mark_unreliable(transcript))}


def append_chunk(transcript, tokens):
    transcript.append({
        "text": "".join(token["text"] for token in tokens),
        "offsets": {"from": tokens[0]["offsets"]["from"], "to": tokens[-1]["offsets"]["to"]},
        "tokens": tokens,
    })


def require_gpu():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU in Colab under Runtime → Change runtime type, then restart from Setup.")
    return torch


def transcribe(job):
    path = job.transcript_path
    if path.exists():
        print("Reusing the saved transcript.")
        return json.loads(path.read_text())
    torch = require_gpu()
    from transformers import pipeline
    from transformers.utils import logging
    logging.set_verbosity_error()
    started = time.monotonic()
    print("Loading Whisper. The first run downloads the speech model.", flush=True)
    recognizer = pipeline("automatic-speech-recognition", model=SPEECH_MODEL,
                          device=0, torch_dtype=torch.float16, chunk_length_s=30, batch_size=1)
    loaded = time.monotonic()
    print(f"Whisper ready · {loaded - started:.1f}s load time", flush=True)
    try:
        result = recognizer(str(job.audio), return_timestamps="word")
        document = word_chunks(result.get("chunks", []), job.duration)
        save_json(path, document)
        print(f"Saved transcript · {time.monotonic() - loaded:.1f}s transcription")
        return document
    finally:
        del recognizer
        gc.collect()
        torch.cuda.empty_cache()


def read_question(job):
    path = job.folder / "ocr.json"
    if not path.exists():
        save_json(path, annotate.read_slide(job.slide))
    return json.loads(path.read_text())


def create_plan(job, transcript, lines):
    path = job.folder / "plan.json"
    if path.exists():
        print("Reusing the saved annotation plan.")
        return json.loads(path.read_text())
    with Image.open(job.slide) as source:
        board = annotate.Board(source, FONT, pen=True)
    phrases = transcript["transcription"]
    narration = annotate.Narration(transcript)
    torch = require_gpu()
    from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration
    started = time.monotonic()
    print("Loading the pre-quantized vision model. The first download may take several minutes.",
          flush=True)
    try:
        config = AutoConfig.from_pretrained(job.planner_model)
        config.quantization_config["bnb_4bit_compute_dtype"] = "float16"
        processor = AutoProcessor.from_pretrained(job.planner_model)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            job.planner_model, config=config,
            device_map={"": 0}, torch_dtype=torch.float16)
    except torch.cuda.OutOfMemoryError as error:
        raise RuntimeError("The selected planner ran out of GPU memory. Choose the 4B planner in Setup.") from error
    loaded = time.monotonic()
    print(f"Planner ready · {loaded - started:.1f}s load time", flush=True)

    def inference(slide, prompt, prompt_path, *, allow_empty=False, retry_invalid=False, quick=False,
                  reference_images=(), allow_array=False):
        pictures = []
        for file in (slide, *reference_images):
            with Image.open(file) as source:
                image = source.convert("RGB")
            image.thumbnail((960, 600))
            pictures.append({"type": "image", "image": image})
        for attempt in range(2 if retry_invalid else 1):
            instruction = prompt
            if attempt:
                instruction += "\nReturn only one complete JSON object. Keep the action list concise."
                print("Retrying an unreadable model response.")
            messages = [{"role": "user", "content": [
                *pictures, {"type": "text", "text": instruction},
            ]}]
            inputs = processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors="pt").to("cuda:0")
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=2600 if job.full_review or not quick else 1800,
                                           do_sample=False)
            answer = processor.batch_decode(generated[:, inputs.input_ids.shape[-1]:],
                                            skip_special_tokens=True)[0]
            plan = semantic.extract_plan(answer, allow_empty=allow_empty, allow_array=allow_array)
            if plan is not None:
                return plan
        raise ValueError("The model did not return a complete annotation plan.")

    try:
        plan, _ = lesson_director.direct_lesson(
            job.slide, lines, phrases, board, narration, job.duration, job.folder, inference,
            slide_bounds=job.bounds, final_visual_review=job.full_review)
        for issue in plan["review_issues"]:
            print(f"Check annotation: {issue}", flush=True)
        save_json(path, plan)
        print(f"Saved annotation plan · {time.monotonic() - loaded:.1f}s planning")
        return plan
    except torch.cuda.OutOfMemoryError as error:
        raise RuntimeError("Planning ran out of GPU memory. Choose the 4B planner or use a shorter clip.") from error
    finally:
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()


def annotation_board(job, transcript, plan, lines):
    with Image.open(job.slide) as source:
        board = annotate.Board(source, FONT, pen=True)
    semantic.render_plan(board, lines, plan, transcript["transcription"],
                         annotate.Narration(transcript), job.duration, job.bounds)
    return board


def preview_frames(job, transcript, plan, lines):
    board = annotation_board(job, transcript, plan, lines)
    times = [job.duration * fraction for fraction in (0.22, 0.48, 0.73)]
    times.append(job.duration + .1)
    return [(time, board.frame(time)) for time in times]


def export_video(job, transcript, plan, lines):
    started = time.monotonic()
    board = annotation_board(job, transcript, plan, lines)
    output = job.folder / "annotated-lesson.mp4"
    with tempfile.TemporaryDirectory(dir=job.folder) as folder:
        annotate.render(board, job.audio, output, job.duration, Path(folder) / "stage.mp4",
                        threads=2, hold=annotate.FINAL_BOARD_HOLD if plan.get("teaching_flow") else 0)
    print(f"Saved {output.name} · render time {time.monotonic() - started:.1f}s")
    return output


def save_checkpoint(job):
    path = job.folder / "annotation-checkpoint.json"
    stages = {}
    for name, data in (("transcript", job.transcript_path), ("plan", job.folder / "plan.json")):
        if data.exists():
            stages[name] = json.loads(data.read_text())
    save_json(path, {"signature": job.signature, **stages})
    return path


def restore_checkpoint(job, value):
    if not isinstance(value, dict) or value.get("signature") != job.signature:
        raise ValueError("This checkpoint belongs to different inputs or settings.")
    transcript, plan = value.get("transcript"), value.get("plan")
    if transcript is not None and not (isinstance(transcript, dict) and transcript.get("transcription")):
        raise ValueError("The checkpoint transcript is invalid.")
    if plan is not None and not (isinstance(plan, dict) and
                                 isinstance(plan.get("actions"), list) and plan["actions"]):
        raise ValueError("The checkpoint has no annotation actions.")
    if transcript is not None:
        save_json(job.transcript_path, transcript)
    if transcript is not None and plan is not None:
        save_json(job.folder / "plan.json", plan)
