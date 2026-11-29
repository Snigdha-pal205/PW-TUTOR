FROM node:22-bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv ffmpeg fonts-dejavu-core git cmake g++ make curl ca-certificates && rm -rf /var/lib/apt/lists/*
ARG WHISPER_VERSION=v1.7.6
RUN git clone --depth 1 --branch ${WHISPER_VERSION} https://github.com/ggml-org/whisper.cpp.git /tmp/whisper \
 && cmake -S /tmp/whisper -B /tmp/whisper/build -DGGML_NATIVE=OFF -DWHISPER_BUILD_TESTS=OFF -DBUILD_SHARED_LIBS=OFF \
 && cmake --build /tmp/whisper/build --config Release -j2 \
 && cp /tmp/whisper/build/bin/whisper-cli /usr/local/bin/ \
 && rm -rf /tmp/whisper
WORKDIR /app
COPY package*.json ./
RUN npm ci --omit=dev
COPY requirements.txt requirements-cloud.txt ./
RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir -r requirements.txt -r requirements-cloud.txt
ENV PATH="/opt/venv/bin:$PATH" PYTHONUNBUFFERED=1 PORT=8000
RUN useradd --uid 10001 --create-home tutor
COPY --chown=tutor:tutor . .
ARG PW_BAKE_MODEL=0
RUN mkdir -p .models output \
 && if [ "$PW_BAKE_MODEL" = "1" ]; then \
      curl --fail --location --retry 3 https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin -o .models/ggml-small.bin \
      && python3 -c "from faster_whisper.utils import download_model; download_model('small', output_dir='.models/faster-whisper-small')"; fi \
 && chown -R tutor:tutor /app
USER tutor
EXPOSE 8000
HEALTHCHECK --interval=30s --start-period=180s CMD python3 -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ['PORT']+'/health',timeout=5)"
CMD ["sh", "scripts/start-worker.sh"]
