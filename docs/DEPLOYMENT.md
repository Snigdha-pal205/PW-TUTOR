# Deploy PW Tutor

## Deployment model

Deploy the interface and `/api/session` to **Vercel**. Deploy `web_worker.py` on a persistent Linux machine/container with FFmpeg, Node, Python and whisper.cpp. The container runs the actual pipeline; Vercel is the secure session broker and static host.

Vercel alone is not the full renderer. Long CPU jobs, a local model and large uploads make a persistent worker the practical choice. Uploads go directly from browser to worker, avoiding the Vercel function body limit. See [Vercel function limits](https://vercel.com/docs/functions/limitations).

## 1. Start the worker

Use a Docker-capable host with at least 4 GB RAM, 2 CPU cores and several GB of disk. CPU rendering can be slower than the narration. Provision more resources for longer lessons.

```sh
cp .env.example .env
# Edit .env with your NVIDIA key, a random worker secret and exact web origin.
docker compose up --build -d
```

The first boot downloads Whisper small; it can take several minutes. Named volumes retain model/cache data and MP4 outputs. `docker compose logs -f worker` shows progress. This first version permits **one render across all sessions** and rejects additional render attempts with a useful message; it does not pretend to queue them.

For hosted deployments expose port `8000` behind an HTTPS reverse proxy or a Docker web-service host. Set:

| Worker variable | Meaning |
| --- | --- |
| `NVIDIA_API_KEY` | Valid NVIDIA inference credential; worker only |
| `PW_WORKER_SECRET` | Random shared secret, at least 32 characters |
| `PW_ALLOWED_ORIGINS` | Exact Vercel origin, comma-separated if necessary; no wildcard |
| `PORT` | Listening port, default `8000` |

Generate a secret using `python3 -c "import secrets; print(secrets.token_hex(32))"`. Copy it privately to both services. Never commit actual `.env` files. Verify `https://YOUR-WORKER/health` returns `{"ok":true,"service":"pw-tutor-worker"}` after model setup. Health is a liveness check; `python3 scripts/doctor.py` inside the container checks prerequisites.

## 2. Import the repository in Vercel

1. Import `Snigdha-pal205/PW-TUTOR` and select the repository root.
2. Framework: **Other**. Build: `npm run build`. Output: `dist`. `vercel.json` already declares these settings. Use Node 22.
3. Set the following Vercel environment variables before deploying.

| Vercel variable | Value |
| --- | --- |
| `PW_WORKER_URL` | Public HTTPS worker origin, e.g. `https://worker.example.com` |
| `PW_WORKER_SECRET` | The same private worker secret |
| `PW_ACCESS_PASSWORD` | A strong workspace password for the tool's visitors |

The NVIDIA key stays on the worker. Do not prefix any secret with `NEXT_PUBLIC_` or put it in `ui/`, `web/` or `dist/`.

4. Deploy, then put the exact production URL in the worker's `PW_ALLOWED_ORIGINS` and restart the worker. A Vercel preview URL must be explicitly added if you want that preview to generate videos.
5. Open the Vercel URL, enter the workspace password, choose **Try example**, then **Generate lesson**. The password is access to your studio, not a personal API-key setting. The interface always uses the owner's configured NVIDIA key.
6. Confirm all four stages advance, the MP4 plays/seeks in the result panel, Download works, and Clear lesson lets you start again.

## Local web deployment rehearsal

This exercises the same connection and API code as the hosted build, without Docker:

```sh
# Terminal 1: prerequisites must already be installed; NVIDIA_API_KEY configured.
export PW_WORKER_SECRET=local-development-secret-with-at-least-32-characters
export PW_ALLOWED_ORIGINS=http://127.0.0.1:3000
python3 web_worker.py

# Terminal 2:
export PW_WORKER_SECRET=local-development-secret-with-at-least-32-characters
export PW_WORKER_URL=http://127.0.0.1:8000
export PW_ACCESS_PASSWORD=local-demo-password
npm run build
npm run dev:web
```

Open `http://127.0.0.1:3000`. Normal local use can still run `python3 app.py` without a workspace password or web-worker configuration.

## Lifetime and scaling

Sessions expire after 24 hours and use independent file registries/state. The worker holds up to 20 sessions. Session metadata is in memory: a restart loses the browser-to-job association. Saved MP4s on the output volume remain, but their old browser links expire. Download important results before a restart. Media links are random bearer capabilities; anyone given a link can use it until its session expires. Clear lesson removes the current workspace state and keeps saved output files.

Run **one worker process / one replica** for this implementation. Multiple replicas need an external job queue, shared session database and object storage; those are not implemented. A mounted disk is finite, so archive or remove old outputs/cache uploads according to your retention needs. This is a password-protected single-team prototype rather than a multi-tenant SaaS.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Worker unavailable | HTTPS URL, `/health`, container logs and shared secret |
| CORS failure | Exact web origin in `PW_ALLOWED_ORIGINS`; redeploy previews have different origins |
| Missing API key/model | Worker environment and `scripts/doctor.py`; wait for first model download |
| NVIDIA rejected/expired key | Key validity, account quota and inference access; never paste keys into logs |
| Worker busy | Wait for the current render, then generate again |
| Session expired | Refresh, re-enter password and upload inputs again |
| Video will not play | Check byte-range support in the reverse proxy and allow MP4 content type |
| Linux symbols missing | Install DejaVu fonts; the Docker image includes them |

The Dockerfile is supplied for deployment; it must be built on your Docker host. Local checks do not substitute for a production smoke test against your actual Vercel and worker URLs.
