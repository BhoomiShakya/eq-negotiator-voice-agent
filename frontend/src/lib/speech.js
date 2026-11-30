// Speak the agent's reply with emotional prosody.
//   1. ask the backend for the reply spoken with this emotion's delivery (per-phrase rate / pitch / loudness
//      and pauses, returned as one WAV);
//   2. if that fails (offline, autoplay blocked), fall back to the browser's own speech synthesis,
//      using the same prosody numbers so it still sounds like the same emotion.
import { fetchSpeech } from "./api.js";

let cancelCurrent = null;

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

export function stopSpeaking() {
  if (cancelCurrent) {
    const cancel = cancelCurrent;
    cancelCurrent = null;
    cancel();
  }
  if ("speechSynthesis" in window) window.speechSynthesis.cancel();
}

function browserSpeak(text, prosody, done) {
  if (!("speechSynthesis" in window)) return done();
  const p = prosody ?? { rate: 0, pitch: 0, volume: 0 };
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.rate = clamp(1 + p.rate / 100, 0.5, 2);
  utterance.pitch = clamp(1 + p.pitch / 40, 0.2, 2);
  utterance.volume = clamp(0.85 + p.volume / 100, 0.3, 1);
  const voice = window.speechSynthesis.getVoices().find((v) => /^en[-_](US|GB)/i.test(v.lang));
  if (voice) utterance.voice = voice;
  utterance.onend = done;
  utterance.onerror = done;
  window.speechSynthesis.speak(utterance);
}

// Resolves when the reply has finished playing (or was stopped). Never rejects.
export function speak({ text, emotion, prosody }) {
  stopSpeaking();
  return new Promise((resolve) => {
    let stopped = false;
    let audio = null;
    let url = null;

    const release = () => {
      if (audio) {
        audio.pause();
        audio.removeAttribute("src");
      }
      if (url) URL.revokeObjectURL(url);
      audio = null;
      url = null;
    };
    const finish = () => {
      release();
      if (cancelCurrent === cancel) cancelCurrent = null;
      resolve();
    };
    const cancel = () => {
      stopped = true;
      finish();
    };
    cancelCurrent = cancel;

    const fallback = () => {
      if (stopped) return;
      release();
      browserSpeak(text, prosody, finish);
    };

    (async () => {
      try {
        const blob = await fetchSpeech({ text, emotion });
        if (stopped) return;
        url = URL.createObjectURL(blob);
        audio = new Audio(url);
        audio.onended = finish;
        audio.onerror = fallback;
        await audio.play();
      } catch {
        fallback();
      }
    })();
  });
}
