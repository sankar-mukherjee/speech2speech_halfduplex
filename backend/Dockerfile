FROM nvidia/cuda:12.2.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-venv python3-pip python3-dev \
    libsndfile1 libglib2.0-0 espeak-ng \
    build-essential cmake ninja-build git pkg-config \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY backend/requirements.txt /app/backend/requirements.txt
ENV PIP_EXTRA_INDEX_URL=https://abetlen.github.io/llama-cpp-python/whl/cu122
RUN pip3 install --no-cache-dir -r /app/backend/requirements.txt
RUN pip3 install --no-cache-dir --only-binary=:all: llama-cpp-python==0.2.90
RUN pip3 install --no-cache-dir --index-url https://download.pytorch.org/whl/cu122 torch

COPY backend /app/backend
COPY web /app/web
COPY scripts /app/scripts

ENV PYTHONUNBUFFERED=1
ENV LIVEKIT_URL=ws://livekit:7880
ENV LIVEKIT_API_KEY=devkey
ENV LIVEKIT_API_SECRET=devsecretdevsecretdevsecretdevsecret
ENV LIVEKIT_ROOM=local-room

ENV STT_MODEL=/app/.cache/model/stt/Systran__faster-whisper-small
ENV STT_DEVICE=cuda
ENV STT_COMPUTE_TYPE=int8_float16
ENV STT_LANGUAGE=en

ENV LLM_MODEL_PATH=/app/.cache/model/llm/qwen2.5-3b-instruct-q5_k_m.gguf
ENV LLM_MAX_TOKENS=192
ENV LLM_TEMPERATURE=0.2
ENV LLM_N_CTX=2048
ENV LLM_THREADS=6
ENV LLM_N_GPU_LAYERS=20

ENV AUDIO_SAMPLE_RATE=16000
ENV TTS_BACKEND=kokoro
ENV HF_HOME=/app/.cache/model

EXPOSE 8000

CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"]
