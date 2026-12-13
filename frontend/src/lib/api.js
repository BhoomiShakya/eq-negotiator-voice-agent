export class ApiError extends Error {
  constructor(status, code, message) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

// FastAPI errors arrive as { detail: { code, message } } (ours) or { detail: [...] } (validation).
async function ok(res) {
  if (res.ok) return res;
  let code = "http_error";
  let message = `${res.status} ${res.statusText}`;
  try {
    const { detail } = await res.json();
    if (Array.isArray(detail)) {
      code = "invalid_request";
      message = detail.map((d) => d.msg).join("; ");
    } else if (detail && typeof detail === "object") {
      code = detail.code ?? code;
      message = detail.message ?? message;
    } else if (typeof detail === "string") {
      message = detail;
    }
  } catch {
    /* body was not JSON */
  }
  throw new ApiError(res.status, code, message);
}

export async function getHealth() {
  return (await ok(await fetch("/api/health"))).json();
}

export async function sendText({ sessionId, text, emotion, hmmEnabled, textModel }) {
  const res = await fetch("/api/turn/text", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    // `emotion` is optional: leave it out and the backend detects it from the text, with `textModel`
    // (a key from /api/health text_models) or, if that is left out too, the backend's default reader.
    body: JSON.stringify({
      session_id: sessionId,
      text,
      ...(emotion ? { emotion } : {}),
      ...(textModel ? { text_model: textModel } : {}),
      hmm_enabled: hmmEnabled,
    }),
  });
  return (await ok(res)).json();
}

export async function sendAudio({ sessionId, wav, hmmEnabled, textModel, voiceModel }) {
  const form = new FormData();
  form.append("audio", wav, "speech.wav");
  form.append("session_id", sessionId);
  form.append("hmm_enabled", String(hmmEnabled));
  if (textModel) form.append("text_model", textModel);
  if (voiceModel) form.append("voice_model", voiceModel);
  return (await ok(await fetch("/api/turn/audio", { method: "POST", body: form }))).json();
}

// Start loading a text emotion model in the backend; returns its status straight away.
export async function loadTextModel(key) {
  return (await ok(await fetch(`/api/text-models/${encodeURIComponent(key)}/load`, { method: "POST" }))).json();
}

// Same for a voice emotion model (a key of /api/health voice_models).
export async function loadVoiceModel(key) {
  return (await ok(await fetch(`/api/voice-models/${encodeURIComponent(key)}/load`, { method: "POST" }))).json();
}

export async function fetchSpeech({ text, emotion }) {
  const res = await fetch("/api/tts", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, emotion }),
  });
  return (await ok(res)).blob();
}

// One friendly sentence per failure the user can actually do something about.
export function describeError(err) {
  if (err?.code === "no_speech") return "I couldn't hear any speech. Try again, a little closer to the mic.";
  if (err?.code === "models_loading") return "The emotion models are still loading. Give it a few seconds and try again.";
  if (err?.code === "too_short") return "That was too short. Keep talking a little longer before you stop.";
  if (err instanceof ApiError) return err.message;
  if (err?.name === "NotAllowedError") return "Microphone access is blocked. Allow it from the address bar, then try again.";
  if (err?.name === "NotFoundError") return "No microphone was found on this device.";
  // fetch() reports a dead network as a TypeError: "Failed to fetch" (Chrome), "Load failed" (Safari), "NetworkError…" (Firefox)
  if (err instanceof TypeError && /fetch|network|load failed/i.test(err.message)) return "Can't reach the backend. Is it running on port 8000?";
  return err?.message || "Something went wrong.";
}
