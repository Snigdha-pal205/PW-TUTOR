#!/usr/bin/env bash
# Update a running Cloud Run service without rebuilding its container.
set -euo pipefail
PW_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PW_PROJECT="$(gcloud config get-value project 2>/dev/null)"
PW_REGION="${PW_REGION:-asia-south1}"
read -r -s -p 'Paste the complete NVIDIA API key (hidden): ' PW_KEY; echo
PW_KEY="$(printf '%s' "$PW_KEY" | python3 "$PW_SCRIPT_DIR/check-nvidia-key.py" --normalize-only)"
printf '%s' "$PW_KEY" | python3 "$PW_SCRIPT_DIR/check-nvidia-key.py"
PW_VERSION="$(printf '%s' "$PW_KEY" | gcloud secrets versions add pw-tutor-nvidia --data-file=- --project "$PW_PROJECT" --format='value(name)')"
unset PW_KEY
PW_VERSION="${PW_VERSION##*/}"
gcloud run services update pw-tutor --project "$PW_PROJECT" --region "$PW_REGION" --update-secrets "NVIDIA_API_KEY=pw-tutor-nvidia:$PW_VERSION"
echo 'Key updated. Refresh the tool, load the example and generate again.'
