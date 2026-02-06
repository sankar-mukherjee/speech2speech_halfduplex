import numpy as np
import webrtcvad


class SpeechSegmenter:
    def __init__(
        self,
        sample_rate: int = 16000,
        frame_ms: int = 20,
        vad_mode: int = 2,
        min_speech_ms: int = 200,
        silence_ms: int = 400,
    ):
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.frame_samples = int(sample_rate * frame_ms / 1000)
        self.vad = webrtcvad.Vad(vad_mode)
        self.min_speech_frames = max(1, int(min_speech_ms / frame_ms))
        self.silence_frames = max(1, int(silence_ms / frame_ms))
        self._reset()

    def _reset(self):
        self.in_speech = False
        self.silence_count = 0
        self.buffer = []

    def add_frame(self, frame_int16: np.ndarray):
        if frame_int16.shape[0] != self.frame_samples:
            return None
        is_speech = self.vad.is_speech(frame_int16.tobytes(), self.sample_rate)
        if is_speech:
            self.in_speech = True
            self.silence_count = 0
            self.buffer.append(frame_int16.copy())
            return None

        if not self.in_speech:
            return None

        self.silence_count += 1
        if self.silence_count < self.silence_frames:
            self.buffer.append(frame_int16.copy())
            return None

        if len(self.buffer) >= self.min_speech_frames:
            utterance = np.concatenate(self.buffer)
        else:
            utterance = None
        self._reset()
        return utterance
