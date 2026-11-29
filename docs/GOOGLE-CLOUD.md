# One-URL deployment on Google Cloud Run

This mode hosts the studio, session broker and Python video renderer in **one Cloud Run service**. No Vercel project, separate worker hostname or laptop is needed. It uses the existing renderer, not an in-browser replacement.

## Prerequisite: active billing/trial

Google Cloud Shell being available does not mean billing is active. If the console says **“Your free trial requires a prepayment”**, resolve that with Google before deploying. The script does not bypass account verification/prepayment. Trial eligibility and credits depend on your account.

In Cloud Shell, select your project and check billing:

```sh
gcloud config get-value project
gcloud billing projects describe "$(gcloud config get-value project)" --format='value(billingEnabled)'
```

The billing flag should be `True`. A pending prepayment/account restriction can still prevent resource creation even if the project is linked to a billing account.

## Deploy

Run in Google Cloud Shell, using the Google account/project that holds the trial credit:

```sh
git clone https://github.com/Snigdha-pal205/PW-TUTOR.git
cd PW-TUTOR
bash scripts/deploy-google-cloud.sh
```

If already cloned, enter the repository and `git pull --ff-only` first. The script uses the currently selected project and defaults to `asia-south1` (Mumbai). Override with `PW_REGION=us-central1 bash scripts/deploy-google-cloud.sh` if needed.

It asks for your NVIDIA key. The entry is hidden and uploaded through stdin into Secret Manager. The key does not go in Git, Cloud Build substitutions, shell history or browser JavaScript.

The script enables APIs, creates dedicated build/runtime service accounts, grants build and secret-reading permissions, builds the image and deploys it. New service accounts can take 60 seconds or more to propagate across Google IAM. The script retries transient account-visibility errors with bounded exponential backoff and stops immediately for permanent permission errors. If an older script stopped just after creating the accounts, run `git pull --ff-only` and rerun it; existing accounts are reused. Cloud Build compiles whisper.cpp and bakes Whisper small weights into the image, so model download is not repeated at each cold start. The first build can take several minutes. Approve normal Cloud Shell authorization if Google requests it.

On success, the final `https://pw-tutor-….run.app` URL serves the complete tool. Open it, choose **Try example**, generate, play/download the video, then clear the workspace. The deployment sets `PW_PUBLIC_ACCESS=1`, so visitors receive isolated sessions without a password screen. The NVIDIA key remains server-side. The existing one-render-at-a-time limit still applies. To restore password access later, unset that flag and configure `PW_ACCESS_PASSWORD`.

## Resources and cost

The script configures **2 vCPU, 4 GiB RAM, one minimum/maximum instance**, with CPU allocated outside requests so background rendering can continue. Keeping one instance ready also retains process-local sessions between visits under normal operation. It **uses credits while idle**; it is not a forever-free deployment. Build time, image storage, Secret Manager and network traffic also consume credits. Check Billing → Reports/Credits and do not upgrade billing unless you intend to pay. Billing budgets are notifications, not a hard spending cap.

The app allows 30 MiB uploads in this mode, below Cloud Run's HTTP/1 request body limit. Only one lesson renders globally; other sessions receive a busy message. Scale-out is intentionally disabled because session/job state is in memory. Revision changes, maintenance, instance replacement or memory exhaustion can lose state and generated files. Download finished results promptly. This is an evaluation deployment rather than a durable multi-user video service.

## Logs and removal

```sh
# Show recent service logs.
gcloud run services logs read pw-tutor --region asia-south1 --limit 50

# Remove the live service after evaluation to stop its compute usage.
gcloud run services delete pw-tutor --region asia-south1

# Optional: remove built images when no longer needed.
gcloud artifacts repositories delete pw-tutor --location asia-south1
```

If a different region was selected, use it in these commands. Secret Manager secrets and build/source storage can remain after the service is deleted; remove unused resources from the project when finished. Do not delete a shared project containing unrelated resources.

## Verification limits

The single-origin HTTP paths, authentication, input previews, session isolation and browser connection are covered by local tests. The Google deployment script is shell-syntax checked; a successful Cloud Build/Cloud Run deploy still depends on active billing, project permissions, regional quota and the actual build environment. No Google Cloud deployment is claimed until the deploy command succeeds and the sample video is generated on the returned URL.

Official references: [source/container deployment](https://docs.cloud.google.com/run/docs/deploying), [gcloud run deploy flags](https://docs.cloud.google.com/sdk/gcloud/reference/run/deploy), [CPU allocation / instance billing](https://docs.cloud.google.com/run/docs/configuring/billing-settings), [Cloud Run quotas and limits](https://docs.cloud.google.com/run/quotas).

## Repair an NVIDIA HTTP 401 without rebuilding

A 401 during diagram planning means NVIDIA rejected the deployed credential. In Cloud Shell:

```sh
cd ~/PW-TUTOR
git pull --ff-only
bash scripts/update-google-key.sh
```

Paste the complete current NVIDIA key at the hidden prompt. The script removes accidental quotes or a copied `NVIDIA_API_KEY=` prefix, performs a minimal inference check, and only then updates Secret Manager and the Cloud Run revision. It never prints the key. No image rebuild is needed.

### Update the app without changing its share link

From the existing Cloud Shell checkout:

```sh
cd ~/PW-TUTOR
git pull --ff-only
bash scripts/redeploy-google-cloud.sh
```

This updates the existing `pw-tutor` service, preserves its URL and resource limits,
and reuses its Secret Manager reference. It verifies that credential against the
configured NVIDIA model before building, then pins the verified secret version.
If verification returns 401, use `bash scripts/update-google-key.sh` with the
working local NVIDIA key and rerun the update. No key is printed or committed.

The app checks NVIDIA access before OCR/transcription, caches successful checks
for five minutes, and exposes the running revision in the authenticated state
response for diagnosis. Refresh the page after a rollout and start a new job;
a previous job's failure is not a test of the new revision.

Cloud deployments use Faster Whisper's multilingual `small` model with CPU int8
inference and word timestamps. The model is baked into the container, so generation
does not download weights. Local runs retain whisper.cpp by default. CPU speed
still depends on the host, narration length, and any recovery passes needed.
