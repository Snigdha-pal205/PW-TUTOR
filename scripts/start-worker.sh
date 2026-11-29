#!/bin/sh
set -eu
mkdir -p .models output
if [ ! -s .models/ggml-small.bin ]; then
  echo 'Preparing Whisper small model (first start only)…'
  curl --fail --location --retry 3 https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin -o .models/ggml-small.bin.part
  mv .models/ggml-small.bin.part .models/ggml-small.bin
fi
exec python3 web_worker.py
