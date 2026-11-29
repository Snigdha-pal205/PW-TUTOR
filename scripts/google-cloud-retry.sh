#!/usr/bin/env bash
# IAM reads are eventually consistent after creating a service account.
# Retry complete gcloud IAM operations; never use this helper with secret stdin.
pw_retry_iam() {
  local attempt=1 delay=2 maximum=8 status error_file
  error_file="$(mktemp)" || return 1
  while true; do
    if "$@" 2>"$error_file"; then
      rm -f "$error_file"
      return 0
    else
      status=$?
    fi
    cat "$error_file" >&2
    if (( attempt >= maximum )) || ! grep -Eiq 'does not exist|not found|NOT_FOUND|UNAVAILABLE|ABORTED|RESOURCE_EXHAUSTED|DEADLINE_EXCEEDED|INTERNAL|timed out|[[:space:]](409|429|500|502|503|504)([[:space:]]|:)' "$error_file"; then
      rm -f "$error_file"
      return "$status"
    fi
    printf 'Google IAM is still propagating. Retrying in %s seconds (%s/%s)…\n' "$delay" "$attempt" "$maximum" >&2
    sleep "$delay"
    attempt=$((attempt+1))
    if (( delay < 32 )); then delay=$((delay*2)); fi
  done
}
