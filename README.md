# Piklu — Local Speech-to-Speech with LiveKit

This runs a fully local voice agent:
- Browser captures mic audio and streams it over LiveKit
- Python agent runs STT → LLM → TTS locally
- Responses are sent back as audio to the browser

![UI Screenshot](UI.png)

## 1) Run everything in Docker

One-command local setup (everything in containers):

```bash
bash scripts/run_local.sh
```

This will:
- Start LiveKit + Redis + backend containers
- Download models inside the backend container (cached in `.cache/model`)
- Serve the web UI at `http://localhost:8000`

Open `http://localhost:8000`, press **Connect**, then **hold Talk** to speak.
Use **Stop Talking** to interrupt the agent if needed.

## Models Used
- **STT:** `Systran/faster-whisper-small`
- **LLM:** `Qwen/Qwen2.5-3B-Instruct-GGUF` (`qwen2.5-3b-instruct-q5_k_m.gguf`) via `llama-cpp-python`
- **TTS:** `Kokoro-82M` (default voice `af_bella`)

## Configuration
All runtime knobs are in `docker-compose.yml`. Highlights:
- `STT_DEVICE`, `STT_COMPUTE_TYPE` for Whisper
- `LLM_N_GPU_LAYERS`, `LLM_MAX_TOKENS` for LLM speed/quality
- `KOKORO_VOICE`, `KOKORO_LANG`, `KOKORO_SAMPLE_RATE` for TTS

## Notes
- GPU inside Docker requires NVIDIA Container Toolkit on the host.
- If GPU access is not available in Docker, set `STT_DEVICE=cpu` in `docker-compose.yml`.

## Notes
- If CUDA isn’t available, set `STT_DEVICE=cpu`.
- If you want faster responses, use a smaller LLM and lower `LLM_MAX_TOKENS`.
- Use a 16kHz Piper model to avoid resampling (or keep resampling on).
