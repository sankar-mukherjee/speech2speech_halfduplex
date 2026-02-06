import asyncio
import os

import numpy as np
import time
import torch
from kokoro import KPipeline
from scipy.signal import resample_poly

from faster_whisper import WhisperModel

from backend.transcript_store import (
    set_last_agent_transcript,
    set_last_metrics,
    set_last_transcript,
)
from llama_cpp import Llama


class LocalSTT:
    def __init__(self, sample_rate: int = 16000):
        model_size = os.getenv("STT_MODEL", "small")
        device = os.getenv("STT_DEVICE", "cuda")
        compute_type = os.getenv("STT_COMPUTE_TYPE", "int8_float16")
        self.language = os.getenv("STT_LANGUAGE", "en")
        self.sample_rate = sample_rate
        self.vad_filter = os.getenv("STT_VAD_FILTER", "false").lower() == "true"
        self.no_speech_threshold = float(os.getenv("STT_NO_SPEECH_THRESHOLD", "0.6"))
        self.log_prob_threshold = float(os.getenv("STT_LOG_PROB_THRESHOLD", "-1.0"))
        self.compression_ratio_threshold = float(
            os.getenv("STT_COMPRESSION_RATIO_THRESHOLD", "2.4")
        )
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)

    def transcribe(self, pcm_int16: np.ndarray) -> str:
        if pcm_int16.size == 0:
            return ""
        audio = pcm_int16.astype(np.float32) / 32768.0
        segments, _info = self.model.transcribe(
            audio,
            language=self.language,
            beam_size=1,
            vad_filter=self.vad_filter,
            condition_on_previous_text=False,
            no_speech_threshold=self.no_speech_threshold,
            log_prob_threshold=self.log_prob_threshold,
            compression_ratio_threshold=self.compression_ratio_threshold,
        )
        text = " ".join([seg.text.strip() for seg in segments]).strip()
        return text


class LocalLLM:
    def __init__(self):
        model_path = os.getenv("LLM_MODEL_PATH")
        if not model_path:
            raise ValueError("LLM_MODEL_PATH is required")
        self.max_tokens = int(os.getenv("LLM_MAX_TOKENS", "192"))
        self.temperature = float(os.getenv("LLM_TEMPERATURE", "0.2"))
        n_ctx = int(os.getenv("LLM_N_CTX", "2048"))
        n_threads = int(os.getenv("LLM_THREADS", "6"))
        n_gpu_layers = int(os.getenv("LLM_N_GPU_LAYERS", "20"))
        chat_format = os.getenv("LLM_CHAT_FORMAT")
        self.llm = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_threads=n_threads,
            n_gpu_layers=n_gpu_layers,
            chat_format=chat_format,
        )

    def chat(self, messages: list[dict]) -> tuple[str, float, float]:
        t0 = time.perf_counter()
        use_stream = os.getenv("LLM_STREAM", "1") == "1"
        if use_stream:
            chunks = []
            ttft_ms = None
            for chunk in self.llm.create_chat_completion(
                messages=messages,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                stream=True,
            ):
                delta = chunk["choices"][0].get("delta", {})
                if "content" in delta:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000
                    chunks.append(delta["content"])
            text = "".join(chunks).strip()
            total_ms = (time.perf_counter() - t0) * 1000
            return text, ttft_ms or total_ms, total_ms

        result = self.llm.create_chat_completion(
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        total_ms = (time.perf_counter() - t0) * 1000
        text = result["choices"][0]["message"]["content"].strip()
        return text, total_ms, total_ms


class KokoroTTS:
    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        self.voice = os.getenv("KOKORO_VOICE", "af_bella")
        self.lang_code = os.getenv("KOKORO_LANG", "a")
        self.kokoro_sample_rate = int(os.getenv("KOKORO_SAMPLE_RATE", "24000"))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.pipeline = KPipeline(lang_code=self.lang_code, device=device)

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        if not text.strip():
            return np.zeros(0, dtype=np.int16), self.sample_rate
        audio_chunks = []
        sr = self.kokoro_sample_rate
        for _gs, _ps, audio in self.pipeline(text, voice=self.voice):
            if audio is None:
                continue
            audio_chunks.append(audio)
        if not audio_chunks:
            return np.zeros(0, dtype=np.int16), self.sample_rate
        audio = np.concatenate(audio_chunks)
        if sr != self.sample_rate:
            audio = self._resample(audio, sr, self.sample_rate)
        audio_int16 = np.clip(audio * 32767, -32768, 32767).astype(np.int16)
        return audio_int16, self.sample_rate

    def _resample(self, audio: np.ndarray, src: int, dst: int) -> np.ndarray:
        if src == dst:
            return audio
        gcd = np.gcd(src, dst)
        up = dst // gcd
        down = src // gcd
        return resample_poly(audio, up, down).astype(np.float32)


class LocalPipeline:
    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        self.stt = LocalSTT(sample_rate=sample_rate)
        self.llm = LocalLLM()
        self.tts = KokoroTTS(sample_rate=sample_rate)
        self.min_text_chars = int(os.getenv("MIN_TEXT_CHARS", "4"))
        self.min_words = int(os.getenv("MIN_WORDS", "2"))
        self.debug_stt = os.getenv("DEBUG_STT", "0") == "1"
        self.messages = [
            {
                "role": "system",
                "content": "You are a concise, friendly voice assistant. Keep responses short.",
            }
        ]
        self._lock = asyncio.Lock()

    async def process(self, pcm_int16: np.ndarray):
        async with self._lock:
            t0 = time.perf_counter()
            text = self.stt.transcribe(pcm_int16)
            stt_ms = (time.perf_counter() - t0) * 1000
            if self.debug_stt:
                print(f"[STT] {text!r}")
            set_last_transcript(text)
            if not text:
                set_last_metrics({"stt_ms": int(stt_ms), "llm_ms": 0, "tts_ms": 0, "total_ms": int(stt_ms)})
                return None
            clean = text.strip()
            if len(clean) < self.min_text_chars:
                set_last_metrics({"stt_ms": int(stt_ms), "llm_ms": 0, "tts_ms": 0, "total_ms": int(stt_ms)})
                return None
            if sum(1 for ch in clean if ch.isalnum()) < self.min_text_chars:
                set_last_metrics({"stt_ms": int(stt_ms), "llm_ms": 0, "tts_ms": 0, "total_ms": int(stt_ms)})
                return None
            if len(clean.split()) < self.min_words:
                set_last_metrics({"stt_ms": int(stt_ms), "llm_ms": 0, "tts_ms": 0, "total_ms": int(stt_ms)})
                return None
            self.messages.append({"role": "user", "content": text})
            reply, ttft_ms, llm_ms = self.llm.chat(self.messages)
            self.messages.append({"role": "assistant", "content": reply})
            set_last_agent_transcript(reply)
            t2 = time.perf_counter()
            audio, sr = self.tts.synthesize(reply)
            tts_ms = (time.perf_counter() - t2) * 1000
            total_ms = (time.perf_counter() - t0) * 1000
            audio_seconds = max(0.001, audio.shape[0] / float(self.sample_rate))
            rtf = (tts_ms / 1000.0) / audio_seconds
            set_last_metrics(
                {
                    "stt_ms": int(stt_ms),
                    "llm_ms": int(llm_ms),
                    "tts_ms": int(tts_ms),
                    "total_ms": int(total_ms),
                    "ttft_ms": int(ttft_ms),
                    "rtf": round(rtf, 3),
                }
            )
            return reply, audio, sr
