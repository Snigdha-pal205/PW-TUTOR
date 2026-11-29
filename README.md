<div align="center">
  <img src="ui/assets/pw-tutor-logo.png" alt="PW TUTOR" width="300" />
  <h1>Turn a question and a voice into a lesson.</h1>
  <p>Speech-synchronized writing, readable diagrams and a laser pointer on the original slide.</p>
  <p><a href="#try-the-example">Example video</a> · <a href="docs/METHODOLOGY.md">Methodology</a> · <a href="docs/DEPLOYMENT.md">Deploy</a> · <a href="docs/API.md">API</a></p>
</div>

![PW Tutor studio — narration and slide inputs, with a larger lesson result panel](docs/assets/studio-empty.png)

## What this project does

PW Tutor accepts a question slide and a teacher's narration. It creates a **1280 × 720, 30 fps MP4** with progressive mathematical working, reading highlights, a prepared diagram and narration-driven laser references. The original background and audio are retained.

The studio has three panels: **Narration**, **Question slide** and **Lesson**. Drop files or choose them, preview the inputs, generate, watch progress, then play or download the output in place. Actual file sizes, durations and dimensions appear beside the media. **Clear lesson** prepares the workspace for the next question and keeps saved MP4s. NVIDIA is the default planner; there is no API-key entry or review-check gate in the interface.

## Assignment deliverables

Built for the PW Internship 2026–27 **Automated Annotation System** screening task: static image + teacher audio → naturally synchronized annotations. The assignment requests an output video and access to the tool/process.

| Requested deliverable | Included here |
| --- | --- |
| Annotated output video with original narration | [Coordinate lesson MP4](docs/assets/coordinate-lesson.mp4) |
| Working tool / process | Browser studio, CLI, Vercel web build and persistent rendering worker |
| Reproducible inputs | [Question slide](inputs/question.png) and [teacher narration](inputs/narration.mp3) |
| Approach and interview notes | [Methodology and tradeoffs](docs/METHODOLOGY.md) |
| Tool pictures | Actual studio screenshots below and in [docs/assets](docs/assets) |
| Setup and deployment | Local steps below; [Vercel + worker guide](docs/DEPLOYMENT.md) |

The repository is the source deliverable. A public tool URL is available after you deploy your Vercel frontend **and** rendering worker; this README does not claim an undeployed live service.

## Try the example

[**Watch / download the generated coordinate lesson**](docs/assets/coordinate-lesson.mp4) — approximately 72 seconds, H.264 video and the original narration. GitHub may show a download link instead of an embedded player.

![Final coordinate lesson frame with clear labels and mathematical working](docs/assets/coordinate-result.png)

The example finds the distance between `(1, 2)` and `(4, 6)`. The solution shows the formula, given values, substitution, simplification and **5 units**. This sample demonstrates the pipeline; it is not a guarantee of correctness for every generated diagram.

## Methodology

![PW Tutor methodology: input, OCR/transcription, diagram design, lesson preparation, synchronization and rendering](docs/assets/methodology.svg)

```mermaid
flowchart LR
    I[Question image] --> O[OCR positions]
    A[Teacher audio] --> W[Whisper timestamps]
    O --> N[NVIDIA lesson planner]
    W --> N
    N --> D[Complete SVG diagram]
    D --> L[Geometry and label layout]
    L --> T[Speech-aligned written steps and laser]
    T --> F[FFmpeg video export]
    A --> F
    F --> P[Play and download]
```

The diagram is prepared before the explanation begins. Stable object IDs let the laser refer to visible parts of the drawing while the solution appears in speech order. Free-form SVG paths handle curves and contours; explicit function expressions are computed rather than drawn from guessed control points. Raster measurements move labels away from lines and other labels. The writer renders roots as mathematical radicals with overbars.

The black-polygon issue came from open SVG grid paths inheriting the default black fill. Open stroked paths now receive `fill="none"` when no fill is specified or inherited. Intentional filled shapes retain their paint. Renderer-version changes invalidate affected scene caches.

Read the [complete methodology](docs/METHODOLOGY.md) for timing, diagram choices, caching, repair, limitations and engineering tradeoffs.

## Run locally

Requires **Python 3.10+**, **Node 22+**, **FFmpeg/ffprobe**, **whisper.cpp**, and a valid NVIDIA inference key. Linux needs DejaVu fonts; macOS can use its built-in Chalkboard and Arial Unicode fonts.

```sh
git clone https://github.com/Snigdha-pal205/PW-TUTOR.git
cd PW-TUTOR
npm ci
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt

# macOS runtime tools; on Linux use the Docker worker or install equivalents.
brew install ffmpeg whisper-cpp

mkdir -p .models
curl -fL https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin \
  -o .models/ggml-small.bin

cp .env.example .env
# Edit NVIDIA_API_KEY in .env. Never commit your real credential.
python3 scripts/doctor.py
python3 app.py
```

The local studio opens in your browser and listens only on `127.0.0.1`. Select **Try example** to load the coordinate inputs. Press **Generate lesson**. Keep the launcher running while the video is generated. On macOS, `Launch AI Tutor.command` also opens the tool from this folder.

Local generation reads NVIDIA credentials from the environment, ignored `.env`, or the existing macOS Keychain entry. Hosted generation reads the worker environment. The image, recognized text and timestamped transcript are sent to NVIDIA; transcription and rendering run on the local machine or your worker.

### Command line

```sh
python3 annotate.py inputs/question.png inputs/narration.mp3 output/coordinate.mp4 \
  --model .models/ggml-small.bin --planner nvidia
```

The key is read from `NVIDIA_API_KEY` or a hidden CLI prompt; export it for standalone CLI use. `python3 annotate.py --help` lists additional options. Completed jobs save a lesson JSON report beside the MP4. OCR, transcription and plans are cached under `.models/cache/`.

To rebuild a previously saved SVG lesson with the current rendering fixes while retaining its writing/timing:

```sh
python3 scripts/rebuild-cached-lesson.py output/coordinate-lesson.json \
  inputs/question.png inputs/narration.mp3 output/coordinate-rebuilt.mp4
```

Use the actual saved report filename. Matching original media, Whisper model and OCR/speech caches are required. The command makes no NVIDIA request and writes a new MP4 plus preview/report.

## Deploy everything on Google Cloud

For one public URL hosting both the interface and video renderer, use the [Google Cloud Run guide](docs/GOOGLE-CLOUD.md). It includes a Cloud Shell deployment script with Secret Manager credentials, dedicated service accounts and a model-baked image. Active billing/trial credit is required; a pending Google prepayment notice must be resolved first.

## Deploy the web build to Vercel

The interface builds with `npm run build` into `dist/`. `vercel.json` configures the output and session API. **Video generation also requires the supplied persistent Docker worker.** Vercel's function duration, body-size and bundle limits make it unsuitable for treating this local FFmpeg/Whisper process as an ordinary upload function. Uploads instead go directly to the worker. See [Vercel's limits](https://vercel.com/docs/functions/limitations).

1. Deploy the worker with `Dockerfile` / `compose.yaml`, your NVIDIA key, a random `PW_WORKER_SECRET`, and the exact allowed Vercel origin.
2. Import this GitHub repository into Vercel, using the root directory, framework **Other**, Node 22, build `npm run build` and output `dist`.
3. Add `PW_WORKER_URL`, matching `PW_WORKER_SECRET` and `PW_ACCESS_PASSWORD` to Vercel's environment variables.
4. Deploy. Open the studio with your workspace password and generate the example.

[Vercel + worker deployment guide](docs/DEPLOYMENT.md) includes environment tables, local web rehearsal, volume persistence, session lifetime, HTTPS/CORS setup and troubleshooting. The workspace password protects use of the owner's configured API; visitors are not asked for personal API keys.

## Project structure

| Location | Responsibility |
| --- | --- |
| `ui/` | Shared three-panel UI, bundled font and PNG logo |
| `web/connection.js`, `api/session.js` | Hosted session connection and private Vercel broker |
| `web_worker.py`, `app.py` | Isolated hosted sessions and original local studio API |
| `annotate.py`, `semantic.py` | Transcription, timeline compilation, board rendering and export |
| `nvidia_lesson.py`, `nvidia_planner.py` | Diagram/writing plans, bounded retries and semantic references |
| `svg_diagram.py`, `svg_label_layout.py`, `svg_render.cjs` | SVG sanitation, collision-aware labels and rendered laser targets |
| `function_graph.py`, `coordinate_plot.py` | Computed graph and coordinate geometry support |
| `notation.py`, `teaching_flow.py`, `reference_track.py` | Mathematical writing, teaching order and pointer timing |
| `scripts/`, `docs/`, `test_*` | Build, runtime checks, deployment documentation and regression coverage |

## Verification

```sh
npm ci
python3 -m pip install -r requirements.txt
npm run check
```

The check command runs Python regressions, UI reset/metadata behavior, Vercel session tests, the production web build and JavaScript syntax checks. GitHub Actions runs the same checks on Linux with FFmpeg and fonts installed. Tests use mocked inference responses, not a live NVIDIA key. The example video is a real rendered artifact; it is not created by the mock tests.

## Practical limits

- AI planning can still misread a question or produce scientifically wrong geometry. SVG validity and automatic inspection do not prove correctness. Review educational output before using it with students.
- Whisper timing is timestamp-driven; noisy or multilingual recovery can be approximate. A separate forced aligner is not integrated.
- One hosted render runs at a time. Up to 20 isolated sessions live for 24 hours. Current job/session state is in memory; a worker restart loses the browser association, while mounted MP4s remain on disk.
- Each upload is limited to 300 MiB. Media URLs are random bearer links that expire with the session. Disk retention is the operator's responsibility.
- Supported inputs are PNG/JPG/WebP and common audio formats; PPTX/PDF slide conversion is outside the current UI.
- The Vercel frontend and Docker worker are deployment artifacts. Actual cloud deployment and cloud performance verification require your worker host and Vercel project configuration.

## Tools and credits

Python, Pillow, Node.js, Tesseract.js, whisper.cpp, NVIDIA Nemotron, SVG/resvg and FFmpeg form the pipeline. The frontend uses plain HTML/CSS/JavaScript with self-hosted Inter ([font license](ui/assets/Inter-LICENSE.txt)). See the [methodology tools table](docs/METHODOLOGY.md#tools). Sample slides retain their original PW branding; this is an internship submission prototype, not an official PW product release.
