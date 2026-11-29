# AI Tutor · Automated Annotation System

AI Tutor takes a question image and teacher narration and generates a 720p MP4 with timed writing, diagrams, laser highlights and the original audio.

## Open the tool

On this Mac, open [Launch AI Tutor.command](Launch%20AI%20Tutor.command), or run `python3 app.py`. PW Tutor opens a local browser studio with compact input panels and a larger output preview: **Audio**, **Slide**, and **Result**. Upload or drop your files into their panels and preview them in place. **Load coordinate example** supplies the single bundled UI example. Click **Generate lesson**; brief progress appears in Result, followed by an inline video player and download link. New MP4s are saved in `output/`. The preview panels show actual file sizes, audio/video duration and image/video dimensions. **Clear lesson** resets the inputs, progress and preview for the next question; it keeps saved videos and is disabled during generation.

NVIDIA planning is enabled by default. The studio reuses the configured credential from the environment, local `.env`, or macOS Keychain. There is no API key entry in the interface; the configured default credential is used automatically. The question image, OCR text and timestamped transcript go to NVIDIA; Whisper and video rendering run locally. The studio listens only on `127.0.0.1`. Keep its launcher running while using the browser. Local-only planning remains available through the command line.

NVIDIA mode defaults directly to [Nemotron 3.5 Super VL](https://build.nvidia.com/nvidia/nemotron-3.5-super-vl-120b-a12b), using the NVIDIA chat-completions endpoint. All Nemotron planning requests and retries explicitly disable thinking, stream the response, use a 16,384-token output budget, temperature 0.2, top-p 0.95 and seed 42. A request that produces no answer for 60 seconds, or exceeds 8,192 reasoning characters without an answer despite disabled thinking, is interrupted and retried once with a compact JSON request. Interrupted streams and temporary service errors also receive one retry. Persistent API or account errors can still prevent generation; the tool reports the failure rather than claiming success. There is no automatic model switch by default. Set `NVIDIA_MODEL` to explicitly select a different vision-capable model; the legacy Mistral path accepts `NVIDIA_FALLBACK_MODEL` as an optional recovery model. A local `.env` file can supply `NVIDIA_API_KEY`; the app also supports the process environment, macOS Keychain, and the configured default credential.

If NVIDIA cuts off its annotation plan, the app retries once with a compact request using the existing slide and transcript.

The local studio runs generation in a background worker. Video encoding uses two local threads. Whisper uses its available acceleration backend and falls back to CPU decoding if acceleration fails. A short passage can be transcribed again if Whisper repeats phrases, loses speech, or compresses word timings. The local vision option uses two CPU threads. One generation can run at a time per project. Use `--full-review` on the command line to review the written steps and teaching concepts and, when the second Whisper model is installed, cross-check the transcription.

Existing MP4 files in `output` were produced by earlier versions. Generate a new video to use the current planner.

## How it works

1. Tesseract locates printed words. Multilingual Whisper supplies the timestamped narration. The image text and processed speech are cached for identical inputs.
2. The NVIDIA diagram planner supplies a complete SVG document, with arbitrary paths, curves, arcs and named teaching objects. It does not need a question-specific shape template. The diagram-stage API response is constrained to the SVG scene JSON schema. Explicit function graphs use a bounded mathematical expression and domain: Python computes their curve, ticks, scales and zero markers instead of asking the model to guess Bezier controls. Duplicate hand-positioned chart decorations are discarded for a computed chart. A separate pass chooses concise written working.
3. The NVIDIA compiler prepares the full diagram independently of narration timing. All diagram geometry and attached labels are visible from the first frame and do not consume writing time. Written steps still use exact spoken cues and share the available pen time.
4. A presentation pass places the diagram and working in separate clear areas. It anchors written steps to the narration, waits for repeated given values before numerical substitution, and highlights the asked quantity and numeric givens during question reading.
5. A bounded automatic diagram inspection checks the actual rendered lesson and can replace inappropriate geometry while retaining written actions. It runs before laser planning, and does not introduce a review button or block export on an uncertain inspection. The laser stage receives the resulting visible object IDs, labels, meanings and ready times. The cursor holds its last visible target between references, underlines text with a fading trail, and stops for explicit offscreen cues or removal of its target. A red tip remains visible while writing.
6. A larger diagram and the written solution occupy separate clear areas on the original background, without headings or a divider. Diagram labels stay readable instead of shrinking with the geometry. The planner writes the governing formula, given values, substitution and necessary intermediate calculations as separate speech-timed rows. Important principles and answers receive boxes.
7. FFmpeg combines the rendered frames with the original audio. Annotation issues are logged and do not block video export. Completed generations save a lesson report. Clean diagram plans, presentation metadata and reference tracks are cached for identical inputs.

There is no Review checks button or pre-export scientific review gate. Generation exports the available rendered content even when layout, notation or timing issues are reported. Processing failures such as unreadable inputs, failed planning requests or encoder errors can still prevent a video from being created.

The design uses short speech anchors and progressively revealed visuals, informed by research on [speech alignment](https://www.isca-archive.org/interspeech_2023/bain23_interspeech.pdf) and [instructional video design](https://www.sciencedirect.com/science/article/pii/S2211368121000231). Word timing uses the installed Whisper decoder. Long narrations use independent speech windows with automatic language detection. Repeated or corrupted multilingual speech can be recovered through English translation in short windows; translated word timing is approximate. A second transcription pass uses a matching-language model when installed.

The default diagram renderer supports complete SVG contours, curves, arcs, groups, arrows and attached labels through resvg. It measures named laser targets from their rendered ink and fits oversized geometry and labels together without changing their proportions. A raster-aware label pass moves text boxes away from actual strokes, points and other labels, including transformed SVG groups; it recomputes laser targets after placement and preserves the physical geometry. External SVG resources and executable content are rejected. Model planning can miss spoken details or misinterpret a diagram. A visual check is especially useful for dense slides, advanced notation and noisy recordings. The original coordinate-distance and return-to-rest renderers remain selectable through `--planner classic` for comparison.

Spatial structures can use `wireframe3d`: explicit named 3D vertices, edges and optional markers are projected into a 2D view with stable laser IDs. The renderer does not interpret an opaque scientific type name as geometry. It accepts equivalent primitive spellings and simple groups, and reports the actual unsupported operation plus valid alternatives when repair is needed. Initial and repaired scene responses are retained under `.models/cache/nvidia-scene-draft` and `nvidia-scene-repair` for diagnosis.

For Cartesian geometry, the NVIDIA diagram planner can provide mathematical vertices and edges through `coordinate_plot`. The renderer computes a common scale, numbered axes, point positions, projections and attached labels from those data. It does not guess each screen coordinate independently. Equations normalize ASCII `sqrt` and LaTeX roots to mathematical radicals with overbars; display-equivalent duplicate rows share one visible row.

Coordinate-plot label layout v3 pins every axis number to its own tick and places point names near their actual points. Coordinates appear once even when the model includes them in a point name. Given points are grounded in the question's printed coordinates; extra construction corners stay unnamed unless referenced in the question. Duplicate AI-generated axis endpoints are removed. Horizontal and vertical labelled edges use computed Δx and Δy. Later presentation and pointer passes cannot overwrite computed plot geometry or label text. Updating the plot layout version invalidates older diagram caches.

## Set up on another Mac

Use Python 3.10 or newer, Node.js, FFmpeg and whisper.cpp. Install llama.cpp and the vision weights if you plan to use the local vision option. The macOS installer from python.org includes Tkinter. The default handwriting font is macOS Chalkboard. On another platform pass `--font /path/to/font.ttf` to the CLI.

```sh
brew install ffmpeg whisper-cpp
npm ci
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt

mkdir -p .models
curl -fL https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin \
  -o .models/ggml-small.bin

# Optional setup for the second transcription and local vision planner.
curl -fL https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.en.bin \
  -o .models/ggml-small.en.bin

brew install llama.cpp
curl -fL https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/main/Qwen3VL-4B-Instruct-Q4_K_M.gguf \
  -o .models/planner.gguf
curl -fL https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/main/mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf \
  -o .models/planner-vision.gguf

python3 app.py
```

Run the inclined-plane example locally with the command below. Pass `--planner nvidia` to use the hosted planner and enter the key at the hidden prompt. Local planning is available through `--planner semantic`. It uses about 3 GB of vision model weights for model-based planning.

```sh
python3 annotate.py inputs/general/inclined-plane.png inputs/general/inclined-plane.mp3 \
  output/inclined-plane-synced.mp4 --model .models/ggml-base.en.bin --planner semantic
```

A completed CLI generation saves a `-lesson.json` report beside the MP4, including the generated scene, spoken cues, timeline and review issues. Speech timing currently uses Whisper timestamps. A separate forced aligner has not been integrated.

## Run in Colab

Download [AI-Tutor-Colab.ipynb](output/AI-Tutor-Colab.ipynb) and upload it in Colab. Select a GPU runtime and run the cells in order. The notebook includes examples and the renderer. It also accepts a question image and narration file of your own. You can download a checkpoint after transcription or planning, then restore it with the same inputs and settings if the session ends.

The notebook downloads public Whisper weights into the Colab runtime. It loads a public Qwen planner to understand each question and narration. It uses no paid inference API. Select the 4B planner if the 8B planner exceeds the assigned GPU memory.
