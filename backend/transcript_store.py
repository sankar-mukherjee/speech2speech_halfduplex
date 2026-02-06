import threading


_lock = threading.Lock()
_last_transcript = ""
_last_agent_transcript = ""
_last_metrics = {
    "stt_ms": 0,
    "llm_ms": 0,
    "tts_ms": 0,
    "total_ms": 0,
    "ttft_ms": 0,
    "rtf": 0,
}


def set_last_transcript(text: str) -> None:
    global _last_transcript
    with _lock:
        _last_transcript = text


def set_last_agent_transcript(text: str) -> None:
    global _last_agent_transcript
    with _lock:
        _last_agent_transcript = text


def get_last_transcript() -> str:
    with _lock:
        return _last_transcript


def get_last_agent_transcript() -> str:
    with _lock:
        return _last_agent_transcript


def set_last_metrics(metrics: dict) -> None:
    with _lock:
        _last_metrics.update(metrics)


def get_last_metrics() -> dict:
    with _lock:
        return dict(_last_metrics)
