#!/usr/bin/env bash
# Update the existing service and URL, reusing its configured credential.
set -euo pipefail
PW_PROJECT="$(gcloud config get-value project 2>/dev/null)"
PW_REGION="${PW_REGION:-asia-south1}"
PW_CONFIG="$(mktemp)"
trap 'rm -f "$PW_CONFIG"' EXIT
gcloud run services describe pw-tutor --region "$PW_REGION" --project "$PW_PROJECT" --format=json > "$PW_CONFIG"
PW_REF="$(python3 - "$PW_CONFIG" <<'PY'
import json,sys
service=json.load(open(sys.argv[1]))
env=service['spec']['template']['spec']['containers'][0].get('env',[])
key=next((e for e in env if e['name']=='NVIDIA_API_KEY'),{})
ref=key.get('valueFrom',{}).get('secretKeyRef',{})
if not ref.get('name') or not ref.get('key'):
    sys.exit('No NVIDIA Secret Manager reference is configured. Run scripts/update-google-key.sh first.')
print(ref['name']+':'+ref['key'])
PY
)"
PW_SECRET="${PW_REF%:*}"
PW_VERSION="$(gcloud secrets versions describe "${PW_REF##*:}" --secret "$PW_SECRET" --project "$PW_PROJECT" --format='value(name)')"
PW_VERSION="${PW_VERSION##*/}"
echo "Checking the deployed NVIDIA secret version $PW_VERSION (value hidden)."
gcloud secrets versions access "$PW_VERSION" --secret "$PW_SECRET" --project "$PW_PROJECT" | python3 scripts/check-nvidia-key.py
PW_IMAGE="${PW_REGION}-docker.pkg.dev/${PW_PROJECT}/pw-tutor/app:$(git rev-parse --short HEAD)"
PW_BUILDER="pw-tutor-build@${PW_PROJECT}.iam.gserviceaccount.com"
gcloud builds submit . --config cloudbuild.yaml --substitutions "_IMAGE=$PW_IMAGE" \
  --service-account "projects/$PW_PROJECT/serviceAccounts/$PW_BUILDER" --project "$PW_PROJECT"
gcloud run services update pw-tutor --image "$PW_IMAGE" --region "$PW_REGION" --project "$PW_PROJECT" \
  --update-env-vars PW_SPEECH_ENGINE=faster-whisper \
  --update-secrets "NVIDIA_API_KEY=$PW_SECRET:$PW_VERSION"
echo 'Updated the existing service. Its share link is unchanged:'
gcloud run services describe pw-tutor --region "$PW_REGION" --project "$PW_PROJECT" --format='value(status.url)'
