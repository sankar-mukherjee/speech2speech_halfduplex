import { Room, RoomEvent } from "https://unpkg.com/livekit-client/dist/livekit-client.esm.mjs";

const connectBtn = document.getElementById("connectBtn");
const talkBtn = document.getElementById("talkBtn");
const stopBtn = document.getElementById("stopBtn");
const statusEl = document.getElementById("status");
const remoteAudio = document.getElementById("remoteAudio");
const meterFill = document.getElementById("meterFill");
const vadMode = document.getElementById("vadMode");
const minSpeech = document.getElementById("minSpeech");
const minSpeechVal = document.getElementById("minSpeechVal");
const silenceMs = document.getElementById("silenceMs");
const silenceVal = document.getElementById("silenceVal");
const applyVad = document.getElementById("applyVad");
const transcriptText = document.getElementById("transcriptText");
const latencyText = document.getElementById("latencyText");
const sttBar = document.getElementById("sttBar");
const llmBar = document.getElementById("llmBar");
const ttsBar = document.getElementById("ttsBar");
const sttMs = document.getElementById("sttMs");
const llmMs = document.getElementById("llmMs");
const ttsMs = document.getElementById("ttsMs");
const totalMs = document.getElementById("totalMs");
const inputChars = document.getElementById("inputChars");
const outputChars = document.getElementById("outputChars");
const ttftMs = document.getElementById("ttftMs");
const rtfVal = document.getElementById("rtfVal");
const cpuUtil = document.getElementById("cpuUtil");
const memUtil = document.getElementById("memUtil");
const gpuUtil = document.getElementById("gpuUtil");
const gpuMemUtil = document.getElementById("gpuMemUtil");
const agentTranscriptText = document.getElementById("agentTranscriptText");

let room;
let micEnabled = false;
let micStream;
let audioContext;
let analyser;
let meterFrame;
let localSpeaking = false;
let assistantSpeaking = false;
let transcriptTimer;

const setStatus = (text) => {
  statusEl.textContent = text;
};

async function fetchToken() {
  const res = await fetch("/token", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      identity: "user",
      room: "local-room",
    }),
  });
  if (!res.ok) {
    throw new Error("Failed to get token");
  }
  return res.json();
}

function loadVadSettings() {
  if (!vadMode || !minSpeech || !silenceMs || !minSpeechVal || !silenceVal) {
    return;
  }
  const stored = JSON.parse(localStorage.getItem("vadSettings") || "{}");
  if (stored.vadMode != null) vadMode.value = String(stored.vadMode);
  if (stored.minSpeech != null) minSpeech.value = String(stored.minSpeech);
  if (stored.silenceMs != null) silenceMs.value = String(stored.silenceMs);
  minSpeechVal.textContent = minSpeech.value;
  silenceVal.textContent = silenceMs.value;
}

async function applyVadSettings() {
  if (!vadMode || !minSpeech || !silenceMs || !minSpeechVal || !silenceVal) {
    return;
  }
  const payload = {
    frame_ms: 20,
    vad_mode: Number(vadMode.value),
    min_speech_ms: Number(minSpeech.value),
    silence_ms: Number(silenceMs.value),
  };
  localStorage.setItem("vadSettings", JSON.stringify({
    vadMode: payload.vad_mode,
    minSpeech: payload.min_speech_ms,
    silenceMs: payload.silence_ms,
  }));
  minSpeechVal.textContent = minSpeech.value;
  silenceVal.textContent = silenceMs.value;
  const res = await fetch("/vad-config", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    throw new Error("Failed to update VAD settings");
  }
}

function startMeter(stream) {
  if (audioContext) return;
  audioContext = new AudioContext();
  const source = audioContext.createMediaStreamSource(stream);
  analyser = audioContext.createAnalyser();
  analyser.fftSize = 1024;
  source.connect(analyser);
  const data = new Uint8Array(analyser.fftSize);
  const threshold = 0.02;

  const tick = () => {
    analyser.getByteTimeDomainData(data);
    let sum = 0;
    for (let i = 0; i < data.length; i += 1) {
      const v = (data[i] - 128) / 128;
      sum += v * v;
    }
    const rms = Math.sqrt(sum / data.length);
    const pct = Math.min(1, rms * 12);
    if (meterFill) {
      meterFill.style.width = `${pct * 100}%`;
    }

    const speakingNow = rms > threshold;
    if (micEnabled && !assistantSpeaking) {
      if (speakingNow) {
        setStatus("Listening");
      } else if (localSpeaking && !speakingNow) {
        setStatus("Thinking...");
      }
    }
    localSpeaking = speakingNow;

    meterFrame = requestAnimationFrame(tick);
  };
  tick();
}

async function connect() {
  if (!navigator?.mediaDevices?.getUserMedia) {
    throw new Error("getUserMedia not available. Use http://localhost or HTTPS.");
  }
  micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
  startMeter(micStream);
  const data = await fetchToken();
  room = new Room();

  room.on(RoomEvent.TrackSubscribed, (track) => {
    if (track.kind === "audio") {
      track.attach(remoteAudio);
    }
  });

  room.on(RoomEvent.Disconnected, () => {
    talkBtn.disabled = true;
    stopBtn.disabled = true;
    connectBtn.textContent = "Connect";
    setStatus("Disconnected");
  });

  await room.connect(data.url, data.token);
  startTranscriptPolling();
  try {
    await applyVadSettings();
  } catch (err) {
    console.error(err);
  }
  await room.localParticipant.setMicrophoneEnabled(false, {
    echoCancellation: true,
    noiseSuppression: true,
    autoGainControl: true,
  });
  micEnabled = false;

  talkBtn.disabled = false;
  stopBtn.disabled = false;
  talkBtn.textContent = "Talk";
  connectBtn.textContent = "Disconnect";
  setStatus("Connected");
}

async function disconnect() {
  talkBtn.disabled = true;
  stopBtn.disabled = true;
  if (room && micEnabled) {
    await room.localParticipant.setMicrophoneEnabled(false);
    micEnabled = false;
  }
  if (meterFrame) {
    cancelAnimationFrame(meterFrame);
    meterFrame = null;
  }
  if (audioContext) {
    await audioContext.close();
    audioContext = null;
  }
  if (micStream) {
    micStream.getTracks().forEach((t) => t.stop());
    micStream = null;
  }
  if (room) {
    await room.disconnect();
    room = null;
  }
  stopTranscriptPolling();
}

connectBtn.addEventListener("click", async () => {
  try {
    if (!room) {
      setStatus("Connecting...");
      await connect();
    } else {
      await disconnect();
    }
  } catch (err) {
    console.error(err);
    const message = err?.message ? err.message : "Error connecting";
    setStatus(message);
  }
});

stopBtn.addEventListener("click", async () => {
  try {
    await fetch("/stop", { method: "POST" });
  } catch {
    // ignore
  }
  setStatus("Stopped");
});

talkBtn.addEventListener("click", () => {
  // push-to-talk uses press/release handlers
});

talkBtn.addEventListener("mousedown", async () => {
  if (!room) return;
  if (!micEnabled) {
    await room.localParticipant.setMicrophoneEnabled(true);
    micEnabled = true;
    talkBtn.textContent = "Talking...";
    setStatus("Listening");
  }
});

talkBtn.addEventListener("mouseup", async () => {
  if (!room) return;
  if (micEnabled) {
    await room.localParticipant.setMicrophoneEnabled(false);
    micEnabled = false;
    talkBtn.textContent = "Talk";
    setStatus("Thinking...");
  }
});

talkBtn.addEventListener("mouseleave", async () => {
  if (!room) return;
  if (micEnabled) {
    await room.localParticipant.setMicrophoneEnabled(false);
    micEnabled = false;
    talkBtn.textContent = "Talk";
    setStatus("Connected");
  }
});

remoteAudio.addEventListener("play", () => {
  assistantSpeaking = true;
  setStatus("Speaking");
});

remoteAudio.addEventListener("ended", () => {
  assistantSpeaking = false;
  setStatus(micEnabled ? "Listening" : "Muted");
});

remoteAudio.addEventListener("pause", () => {
  assistantSpeaking = false;
  setStatus(micEnabled ? "Listening" : "Muted");
});

if (minSpeech && minSpeechVal) {
  minSpeech.addEventListener("input", () => {
    minSpeechVal.textContent = minSpeech.value;
  });
}

if (silenceMs && silenceVal) {
  silenceMs.addEventListener("input", () => {
    silenceVal.textContent = silenceMs.value;
  });
}

if (applyVad) {
  applyVad.addEventListener("click", async () => {
    try {
      await applyVadSettings();
      setStatus(micEnabled ? "Listening" : "Muted");
    } catch (err) {
      console.error(err);
      setStatus("Failed to update VAD");
    }
  });
}

loadVadSettings();

function startTranscriptPolling() {
  if (transcriptTimer) return;
  const poll = async () => {
    try {
      const res = await fetch("/transcript");
      if (res.ok) {
        const data = await res.json();
        if (data.text && data.text.trim()) {
          transcriptText.textContent = data.text;
        }
      }
      const mres = await fetch("/metrics");
      if (mres.ok) {
        const m = await mres.json();
        if (latencyText) {
          latencyText.textContent = `${m.total_ms} ms`;
        }
        if (sttMs) sttMs.textContent = `${m.stt_ms} ms`;
        if (llmMs) llmMs.textContent = `${m.llm_ms} ms`;
        if (ttsMs) ttsMs.textContent = `${m.tts_ms} ms`;
        if (totalMs) totalMs.textContent = `${m.total_ms} ms`;
        if (ttftMs) ttftMs.textContent = `${m.ttft_ms} ms`;
        if (rtfVal) rtfVal.textContent = m.rtf != null ? `${m.rtf}x` : "—";
        const total = Math.max(1, m.total_ms || 1);
        if (sttBar) sttBar.style.width = `${Math.min(100, (m.stt_ms / total) * 100)}%`;
        if (llmBar) llmBar.style.width = `${Math.min(100, (m.llm_ms / total) * 100)}%`;
        if (ttsBar) ttsBar.style.width = `${Math.min(100, (m.tts_ms / total) * 100)}%`;
      }
      const ures = await fetch("/utilization");
      if (ures.ok) {
        const u = await ures.json();
        if (cpuUtil && u.cpu != null) cpuUtil.textContent = Math.round(u.cpu);
        if (memUtil && u.mem != null) memUtil.textContent = Math.round(u.mem);
        if (gpuUtil) gpuUtil.textContent = u.gpu != null ? Math.round(u.gpu) : "—";
        if (gpuMemUtil) gpuMemUtil.textContent = u.gpu_mem_gb != null ? u.gpu_mem_gb.toFixed(2) : "—";
      }
      const ares = await fetch("/agent-transcript");
      if (ares.ok) {
        const a = await ares.json();
        if (a.text && a.text.trim()) {
          agentTranscriptText.textContent = a.text;
        }
      }
      if (inputChars) {
        const text = transcriptText?.textContent || "";
        inputChars.textContent = text && text !== "—" ? text.length : "—";
      }
      if (outputChars) {
        const text = agentTranscriptText?.textContent || "";
        outputChars.textContent = text && text !== "—" ? text.length : "—";
      }
    } catch {
      // ignore
    }
    transcriptTimer = setTimeout(poll, 1500);
  };
  poll();
}

function stopTranscriptPolling() {
  if (transcriptTimer) {
    clearTimeout(transcriptTimer);
    transcriptTimer = null;
  }
}
