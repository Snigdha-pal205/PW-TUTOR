#!/usr/bin/env bash
# Run from the repository root in Google Cloud Shell. Never echoes secret values.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/google-cloud-retry.sh"
PW_PROJECT="$(gcloud config get-value project 2>/dev/null)"
PW_REGION="${PW_REGION:-asia-south1}"
if [[ -z "$PW_PROJECT" || "$PW_PROJECT" == '(unset)' ]]; then
  echo 'Select your Google Cloud project first: gcloud config set project YOUR_PROJECT_ID'; exit 1
fi
PW_BILLING="$(gcloud billing projects describe "$PW_PROJECT" --format='value(billingEnabled)')"
if [[ "${PW_BILLING,,}" != true ]]; then
  echo 'Billing is not active. Resolve the billing/prepayment notice in Google Cloud first.'; exit 1
fi
printf 'Project: %s | Region: %s\n' "$PW_PROJECT" "$PW_REGION"
echo 'This deploys one always-ready 2-CPU / 4-GiB instance. It consumes trial credits while idle.'
read -r -s -p 'Paste NVIDIA_API_KEY (hidden): ' PW_NVIDIA; echo
[[ -n "$PW_NVIDIA" ]] || { echo 'NVIDIA key is required.'; exit 1; }
read -r -s -p 'Choose a workspace password, at least 12 characters (hidden): ' PW_PASSWORD; echo
[[ ${#PW_PASSWORD} -ge 12 ]] || { echo 'Password must have at least 12 characters.'; exit 1; }
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com iam.googleapis.com --project "$PW_PROJECT"
PW_RUNTIME="pw-tutor-run@${PW_PROJECT}.iam.gserviceaccount.com"
PW_BUILDER="pw-tutor-build@${PW_PROJECT}.iam.gserviceaccount.com"
for PW_ACCOUNT in pw-tutor-run pw-tutor-build; do
  gcloud iam service-accounts describe "${PW_ACCOUNT}@${PW_PROJECT}.iam.gserviceaccount.com" --project "$PW_PROJECT" >/dev/null 2>&1 || \
    gcloud iam service-accounts create "$PW_ACCOUNT" --project "$PW_PROJECT"
done
for PW_EMAIL in "$PW_RUNTIME" "$PW_BUILDER"; do
  pw_retry_iam gcloud iam service-accounts describe "$PW_EMAIL" --project "$PW_PROJECT" >/dev/null
done
pw_retry_iam gcloud projects add-iam-policy-binding "$PW_PROJECT" --member "serviceAccount:$PW_BUILDER" --role roles/cloudbuild.builds.builder --condition=None --quiet >/dev/null
for PW_SECRET in pw-tutor-nvidia pw-tutor-password; do
  gcloud secrets describe "$PW_SECRET" --project "$PW_PROJECT" >/dev/null 2>&1 || \
    gcloud secrets create "$PW_SECRET" --replication-policy=automatic --project "$PW_PROJECT"
  pw_retry_iam gcloud secrets add-iam-policy-binding "$PW_SECRET" --member "serviceAccount:$PW_RUNTIME" --role roles/secretmanager.secretAccessor --project "$PW_PROJECT" --quiet >/dev/null
done
printf '%s' "$PW_NVIDIA" | gcloud secrets versions add pw-tutor-nvidia --data-file=- --project "$PW_PROJECT"
printf '%s' "$PW_PASSWORD" | gcloud secrets versions add pw-tutor-password --data-file=- --project "$PW_PROJECT"
unset PW_NVIDIA PW_PASSWORD
gcloud artifacts repositories describe pw-tutor --location "$PW_REGION" --project "$PW_PROJECT" >/dev/null 2>&1 || \
  gcloud artifacts repositories create pw-tutor --repository-format=docker --location "$PW_REGION" --project "$PW_PROJECT"
PW_IMAGE="${PW_REGION}-docker.pkg.dev/${PW_PROJECT}/pw-tutor/app:latest"
gcloud builds submit . --config cloudbuild.yaml --substitutions "_IMAGE=$PW_IMAGE" \
  --service-account "projects/$PW_PROJECT/serviceAccounts/$PW_BUILDER" --project "$PW_PROJECT"
gcloud run deploy pw-tutor --image "$PW_IMAGE" --region "$PW_REGION" --project "$PW_PROJECT" \
  --service-account "$PW_RUNTIME" --allow-unauthenticated \
  --port 8080 --cpu 2 --memory 4Gi --min 1 --max 1 \
  --concurrency 20 --timeout 3600 --no-cpu-throttling \
  --command python3 --args cloud_app.py \
  --set-secrets 'NVIDIA_API_KEY=pw-tutor-nvidia:latest,PW_ACCESS_PASSWORD=pw-tutor-password:latest'
echo 'Open this URL and enter the workspace password you chose:'
gcloud run services describe pw-tutor --region "$PW_REGION" --project "$PW_PROJECT" --format='value(status.url)'
