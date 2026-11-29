# Methodology and engineering decisions

## Problem and assumptions

The assignment supplies a static question slide and a teacher's narration. The output should preserve that background and voice while making annotations appear in teaching order. Student readability and timing matter more than the number of animated effects. The narration is treated as the intended explanation; this tool is not an independently verified mathematical oracle.

Inputs are one raster slide and one audio file. No speech synthesis, invented teacher voice or slide deck conversion is required. The UI offers one coordinate-distance example. Other included inputs are development fixtures, not question-specific renderer branches.

## Pipeline

```mermaid
flowchart TD
    S[Question slide] --> O[Tesseract OCR: words and bounding boxes]
    A[Teacher audio] --> W[Whisper: timestamped transcription]
    O --> P[NVIDIA: complete SVG and named teaching targets]
    W --> P
    P --> G[Sanitize SVG and compute explicit function graphs]
    G --> L[Fit drawing and move labels away from strokes]
    L --> V[Bounded visual inspection and repair]
    W --> T[Plan stepwise written solution against speech cues]
    V --> T
    T --> R[Resolve laser references to visible object IDs]
    R --> B[Compile board timeline and draw progressive writing]
    B --> F[FFmpeg: 720p H.264 MP4]
    A --> F
    F --> U[Inline player, download and clear workspace]
```

## Why the diagram is prepared first

Simultaneously guessing a shape, placing its labels and assigning stroke timestamps made the drawing fragile. This implementation prepares a complete diagram before the explanation starts. Its objects have stable IDs, and the laser refers to their measured visible positions. Writing and highlights remain synchronized to the teacher. It removes unnecessary drawing choreography from the hardest part of the system.

SVG paths express curved contours and arbitrary schematics without a fixed catalogue of circles and rectangles. A function graph can instead provide a bounded expression/domain; the renderer samples the actual equation, derives axes and roots, and avoids guessed control points. This is general computation, not a hardcoded answer for a particular coordinate pair.

## Geometry and rendering

- SVG is parsed with a restricted element set. External resources, executable attributes and document declarations are rejected.
- **Open stroked paths without specified or inherited fill receive `fill="none"`.** SVG's normal default black fill would otherwise close their contour, producing the reported black polygon. Explicit filled shapes remain filled.
- Rendered ink determines target bounding boxes and laser focus. A common transform fits the diagram while retaining its internal proportions.
- A raster occupancy pass searches nearby positions for labels, penalizing text/text and text/stroke collisions. It supports transformed groups and recomputes pointer targets after movement. Crowded layouts can still need better source geometry; the pass logs unresolved crowding.
- Written expressions normalize ASCII roots to mathematical radicals, including overbars. Formula, given values, substitution, simplification and final result occupy separate rows. Original slide content is retained.

## Timing

Whisper supplies word/segment timestamps. Exact spoken cues anchor written actions; reading highlights use OCR positions; pointer targets use semantic object IDs and ready times. The pointer holds a visible target between references. The board renders at 30 fps and FFmpeg muxes the original narration. A short final hold gives students time to read the answer.

This is timestamp-driven alignment, not a separate forced-alignment model. Translation/recovery windows and noisy audio can produce approximate timings. A correct-looking SVG can still contain a model reasoning mistake; syntactic validation cannot prove scientific correctness.

## Reliability and recovery

Content-addressed caches reuse OCR, transcription, planning and SVG results. Model requests are bounded and allow one compact retry. Renderer-version changes invalidate dependent scene caches. Failed network/encoder operations are reported honestly. There is no user-facing Review checks feature or scientific approval gate; warnings do not block a successful video export.

`scripts/rebuild-cached-lesson.py` can regenerate an existing saved SVG lesson using the current renderer and the same writing/timing, without another inference request. It requires the matching local OCR/speech cache and original media.

## Tradeoffs and next work

The current worker runs one expensive render globally, with bounded session capacity and file sizes. Session state is process-local and outputs are on disk. A larger service needs a durable queue, object storage, persisted job state, stronger user identity and per-user quotas. For pedagogical quality, a useful next step is equation-grounded constraints for more scientific diagram families, rather than asking a vision model to judge its own drawing alone.

## Tools

| Tool | Role |
| --- | --- |
| Python + Pillow | Pipeline orchestration, board drawing, typography, compositing |
| NVIDIA Nemotron 3.5 Super VL | Diagram design, written-step planning and semantic references |
| whisper.cpp | Local timestamped speech transcription |
| Tesseract.js | Word recognition and positions on the original slide |
| SVG + resvg | Free-form vector geometry, deterministic raster output and target measurements |
| FFmpeg / ffprobe | Original-audio muxing, H.264 export and actual media metadata |
| HTML / CSS / JavaScript | Three-panel studio, upload previews, progress, inline playback |
| Vercel + persistent Docker worker | Static web/session hosting and long-running rendering |
| Python unittest + Node test runner | Geometry, timing, media, reset, authentication and isolation regressions |

The UI uses a bundled [Inter](https://github.com/rsms/inter) variable font with its SIL Open Font License in `ui/assets/Inter-LICENSE.txt`.
