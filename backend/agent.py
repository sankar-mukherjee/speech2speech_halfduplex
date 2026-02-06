import asyncio
import os
from dataclasses import dataclass

import numpy as np

from livekit import rtc
from livekit.api import AccessToken, VideoGrants

from backend.pipeline import LocalPipeline
from backend.vad import SpeechSegmenter


@dataclass
class AgentConfig:
    livekit_url: str
    api_key: str
    api_secret: str
    room: str


@dataclass
class VADConfig:
    frame_ms: int = 20
    vad_mode: int = 2
    min_speech_ms: int = 200
    silence_ms: int = 400


class VoiceAgent:
    def __init__(self, config: AgentConfig):
        self.config = config
        self.identity = os.getenv("AGENT_IDENTITY", "agent")
        self.sample_rate = int(os.getenv("AUDIO_SAMPLE_RATE", "16000"))
        self.num_channels = 1
        self.pipeline = LocalPipeline(sample_rate=self.sample_rate)
        self._speak_lock = asyncio.Lock()
        self._play_task = None
        self._vad_config = VADConfig(
            frame_ms=int(os.getenv("VAD_FRAME_MS", "20")),
            vad_mode=int(os.getenv("VAD_MODE", "2")),
            min_speech_ms=int(os.getenv("VAD_MIN_SPEECH_MS", "400")),
            silence_ms=int(os.getenv("VAD_SILENCE_MS", "700")),
        )
        self._vad_version = 0
        self._barge_in_enabled = os.getenv("BARGE_IN", "1") == "1"
        self._track_tasks = {}

    def update_vad_config(self, config: VADConfig):
        self._vad_config = config
        self._vad_version += 1

    async def run(self):
        token = (
            AccessToken(self.config.api_key, self.config.api_secret)
            .with_identity(self.identity)
            .with_grants(VideoGrants(room_join=True, room=self.config.room))
            .to_jwt()
        )

        self.room = rtc.Room()
        self.room.on("track_subscribed", self._on_track_subscribed)
        self.room.on("track_unsubscribed", self._on_track_unsubscribed)
        self.room.on("participant_disconnected", self._on_participant_disconnected)
        await self.room.connect(self.config.livekit_url, token)

        self.audio_source = rtc.AudioSource(self.sample_rate, self.num_channels)
        track = rtc.LocalAudioTrack.create_audio_track("agent-audio", self.audio_source)
        options = rtc.TrackPublishOptions()
        options.source = rtc.TrackSource.SOURCE_MICROPHONE
        await self.room.local_participant.publish_track(track, options)

        await asyncio.Event().wait()

    def _on_track_subscribed(self, track, publication, participant):
        if participant.identity == self.identity:
            return
        if track.kind != rtc.TrackKind.KIND_AUDIO:
            return
        self._cancel_track_task(participant.identity)
        task = asyncio.create_task(self._handle_audio_track(track, participant.identity))
        self._track_tasks[participant.identity] = task

    def _on_track_unsubscribed(self, track, publication, participant):
        self._cancel_track_task(participant.identity)

    def _on_participant_disconnected(self, participant):
        self._cancel_track_task(participant.identity)

    def _cancel_track_task(self, participant_id: str):
        task = self._track_tasks.pop(participant_id, None)
        if task and not task.done():
            task.cancel()

    async def _handle_audio_track(self, track, participant_id: str):
        local_version = self._vad_version
        segmenter = SpeechSegmenter(
            sample_rate=self.sample_rate,
            frame_ms=self._vad_config.frame_ms,
            vad_mode=self._vad_config.vad_mode,
            min_speech_ms=self._vad_config.min_speech_ms,
            silence_ms=self._vad_config.silence_ms,
        )

        audio_stream = rtc.AudioStream(
            track=track,
            sample_rate=self.sample_rate,
            num_channels=self.num_channels,
            frame_size_ms=20,
        )

        async for event in audio_stream:
            if local_version != self._vad_version:
                local_version = self._vad_version
                segmenter = SpeechSegmenter(
                    sample_rate=self.sample_rate,
                    frame_ms=self._vad_config.frame_ms,
                    vad_mode=self._vad_config.vad_mode,
                    min_speech_ms=self._vad_config.min_speech_ms,
                    silence_ms=self._vad_config.silence_ms,
                )
            frame = event.frame
            pcm = np.frombuffer(frame.data, dtype=np.int16)
            if pcm.size == 0:
                continue
            utterance = segmenter.add_frame(pcm)
            if utterance is not None:
                if self._barge_in_enabled:
                    self._barge_in()
                asyncio.create_task(self._respond(utterance, participant_id))

    async def _respond(self, pcm_int16: np.ndarray, participant_id: str):
        async with self._speak_lock:
            result = await self.pipeline.process(pcm_int16)
            if result is None:
                return
            reply_text, audio_int16, sample_rate = result
            self._play_task = asyncio.create_task(
                self._play_audio(audio_int16, sample_rate)
            )
            try:
                await self._play_task
            except asyncio.CancelledError:
                # Stop requested; allow future responses
                return

    def _barge_in(self):
        if self._play_task and not self._play_task.done():
            self._play_task.cancel()

    def stop_playback(self):
        if self._play_task and not self._play_task.done():
            self._play_task.cancel()

    async def _play_audio(self, audio_int16: np.ndarray, sample_rate: int):
        if sample_rate != self.sample_rate:
            raise ValueError(
                f"TTS sample rate {sample_rate} does not match LiveKit {self.sample_rate}"
            )
        frame_samples = int(self.sample_rate * 0.02)
        audio_int16 = audio_int16.astype(np.int16)
        total = audio_int16.shape[0]
        idx = 0
        while idx < total:
            chunk = audio_int16[idx : idx + frame_samples]
            if chunk.shape[0] < frame_samples:
                pad = np.zeros(frame_samples - chunk.shape[0], dtype=np.int16)
                chunk = np.concatenate([chunk, pad])
            frame = rtc.AudioFrame(
                data=chunk.tobytes(),
                sample_rate=self.sample_rate,
                num_channels=1,
                samples_per_channel=frame_samples,
            )
            await self.audio_source.capture_frame(frame)
            idx += frame_samples
