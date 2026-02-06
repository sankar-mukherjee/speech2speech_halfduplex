import asyncio
import logging
import os
import psutil
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from livekit.api import AccessToken, VideoGrants

from backend.agent import AgentConfig, VADConfig, VoiceAgent
from backend.transcript_store import (
    get_last_agent_transcript,
    get_last_metrics,
    get_last_transcript,
)


ROOT_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT_DIR / "web"

LIVEKIT_URL = os.getenv("LIVEKIT_URL", "ws://localhost:7880")
LIVEKIT_PUBLIC_URL = os.getenv("LIVEKIT_PUBLIC_URL", LIVEKIT_URL)
LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY", "devkey")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET", "devsecret")
DEFAULT_ROOM = os.getenv("LIVEKIT_ROOM", "local-room")


app = FastAPI()


class _TranscriptLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        noisy = (
            ("GET /transcript" in msg)
            or ("GET /metrics" in msg)
            or ("GET /agent-transcript" in msg)
            or ("GET /utilization" in msg)
        )
        return not noisy


logging.getLogger("uvicorn.access").addFilter(_TranscriptLogFilter())


class TokenRequest(BaseModel):
    identity: str
    room: str | None = None


class VADConfigRequest(BaseModel):
    frame_ms: int
    vad_mode: int
    min_speech_ms: int
    silence_ms: int


@app.post("/token")
async def create_token(req: TokenRequest):
    room = req.room or DEFAULT_ROOM
    token = (
        AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
        .with_identity(req.identity)
        .with_grants(VideoGrants(room_join=True, room=room))
        .to_jwt()
    )
    return {"token": token, "url": LIVEKIT_PUBLIC_URL, "room": room}


@app.on_event("startup")
async def start_agent():
    config = AgentConfig(
        livekit_url=LIVEKIT_URL,
        api_key=LIVEKIT_API_KEY,
        api_secret=LIVEKIT_API_SECRET,
        room=DEFAULT_ROOM,
    )
    agent = VoiceAgent(config)
    app.state.agent = agent
    asyncio.create_task(agent.run())


@app.post("/vad-config")
async def update_vad_config(req: VADConfigRequest):
    agent = getattr(app.state, "agent", None)
    if agent is None:
        return {"ok": False, "error": "agent not ready"}
    agent.update_vad_config(
        VADConfig(
            frame_ms=req.frame_ms,
            vad_mode=req.vad_mode,
            min_speech_ms=req.min_speech_ms,
            silence_ms=req.silence_ms,
        )
    )
    return {"ok": True}


@app.post("/stop")
async def stop_talking():
    agent = getattr(app.state, "agent", None)
    if agent is None:
        return {"ok": False, "error": "agent not ready"}
    agent.stop_playback()
    return {"ok": True}


@app.get("/transcript")
async def get_transcript():
    return {"text": get_last_transcript()}


@app.get("/agent-transcript")
async def get_agent_transcript():
    return {"text": get_last_agent_transcript()}


@app.get("/metrics")
async def get_metrics():
    return get_last_metrics()


@app.get("/utilization")
async def get_utilization():
    cpu = psutil.cpu_percent(interval=None)
    mem = psutil.virtual_memory().percent
    try:
        with open("/sys/fs/cgroup/memory.current", "r") as f:
            mem_current = int(f.read().strip())
        with open("/sys/fs/cgroup/memory.max", "r") as f:
            mem_max_raw = f.read().strip()
        if mem_max_raw.isdigit():
            mem_max = int(mem_max_raw)
            if mem_max > 0:
                mem = (mem_current / mem_max) * 100
    except Exception:
        pass

    try:
        with open("/sys/fs/cgroup/cpu.max", "r") as f:
            cpu_max = f.read().strip().split()
        if len(cpu_max) == 2 and cpu_max[0].isdigit() and cpu_max[1].isdigit():
            quota = int(cpu_max[0])
            period = int(cpu_max[1])
            if quota > 0 and period > 0:
                cpu_cores = quota / period
                cpu = min(100.0, cpu / max(cpu_cores, 0.1))
    except Exception:
        pass
    gpu_util = None
    gpu_mem = None
    gpu_mem_gb = None
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        meminfo = pynvml.nvmlDeviceGetMemoryInfo(handle)
        gpu_util = util.gpu
        gpu_mem = int((meminfo.used / meminfo.total) * 100)
        gpu_mem_gb = round(meminfo.used / (1024 ** 3), 2)
    except Exception:
        pass
    return {"cpu": cpu, "mem": mem, "gpu": gpu_util, "gpu_mem": gpu_mem, "gpu_mem_gb": gpu_mem_gb}


app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
