# Worker API

The Vercel endpoint `POST /api/session` accepts JSON `{ "password": "..." }`. It verifies `PW_ACCESS_PASSWORD` server-side, then requests a worker session using `PW_WORKER_SECRET`. Its response contains only the short-lived session token, expiry and worker origin.

The following paths are on the **worker origin**. Browser requests use `Authorization: Bearer SESSION_TOKEN`, `Origin: EXACT_ALLOWED_ORIGIN` and `X-PW-Studio: 1`. Worker secret authentication is used only by the server-to-server session creation route.

| Method | Path | Result |
| --- | --- | --- |
| GET | `/health` | Public liveness response |
| POST | `/api/sessions` | Shared-secret authentication; create isolated session |
| POST | `/api/upload?kind=slide&name=question.png` | Raw file body, PNG/JPG/WebP; returns media descriptor |
| POST | `/api/upload?kind=audio&name=voice.mp3` | Raw audio body; MP3/WAV/M4A/AAC/OGG/FLAC/MPEG |
| POST | `/api/sample` | The bundled coordinate slide and narration |
| POST | `/api/generate` | JSON `{ "slide": "FILE_TOKEN", "audio": "FILE_TOKEN" }`; starts background job |
| GET | `/api/state` | Running status, progress, stage, detail, output, inputs and recent logs |
| POST | `/api/reset` | Clear current workspace; reject if generation is running |
| GET | `/media/FILE_TOKEN` | Random capability URL; binary response with byte-range support |

File descriptors include `token`, `name`, relative `url`, `size_bytes`, `format`, plus dimensions/duration when available. The web connection layer resolves media URLs against the worker origin. File contents go directly to the worker and never through Vercel's session function.

Maximum individual upload: **300 MiB** (the interface labels it 300 MB). One render can run globally; other attempts are rejected instead of starting competing processes. A session cannot generate from another session's file tokens. Media capability links can be shared with anyone who has that link until expiry.

Errors are JSON with an `error` string. Invalid media/requests return 400; invalid session 401; blocked origin 403; unknown route/file 404; upload size 413; session capacity 429. The current generate endpoint returns 400 for busy-worker rejection. Do not retry generation automatically: show its message and let the user retry after the other render completes.
