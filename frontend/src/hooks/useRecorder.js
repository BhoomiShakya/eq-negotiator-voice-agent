import { useCallback, useEffect, useRef, useState } from "react";

const SPEECH_RMS = 0.035; // above this the mic is "hearing a voice"
const SILENCE_MS = 1500; // stop this long after the last voice (auto-stop on)
const NO_SPEECH_MS = 10000; // give up if nobody says anything
const MAX_MS = 30000; // hard cap on one utterance
const UI_INTERVAL_MS = 60; // throttle React updates; the analyser itself runs every frame

// Records one utterance from the microphone. `onFinish(blob)` fires once recording has stopped.
export function useRecorder({ autoStop, onFinish, onError }) {
  const [recording, setRecording] = useState(false);
  const [level, setLevel] = useState(0);
  const [elapsed, setElapsed] = useState(0);

  const callbacks = useRef({ autoStop, onFinish, onError });
  callbacks.current = { autoStop, onFinish, onError };
  const active = useRef(null); // every live resource of the current recording

  const teardown = useCallback(() => {
    const r = active.current;
    if (!r) return;
    cancelAnimationFrame(r.raf);
    r.stream.getTracks().forEach((t) => t.stop());
    r.ctx.close().catch(() => {});
    active.current = null;
    setRecording(false);
    setLevel(0);
    setElapsed(0);
  }, []);

  const stop = useCallback(() => {
    const r = active.current;
    if (r && r.recorder.state === "recording") r.recorder.stop();
  }, []);

  const start = useCallback(async () => {
    if (active.current) return;

    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
      });
    } catch (err) {
      callbacks.current.onError?.(err);
      return;
    }
    if (active.current) {
      stream.getTracks().forEach((t) => t.stop()); // a second click raced us
      return;
    }

    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    const ctx = new AudioCtx();
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 1024;
    ctx.createMediaStreamSource(stream).connect(analyser);

    const recorder = new MediaRecorder(stream);
    const chunks = [];
    const state = { stream, ctx, recorder, raf: 0 };
    active.current = state;

    recorder.ondataavailable = (e) => {
      if (e.data.size) chunks.push(e.data);
    };
    recorder.onstop = () => {
      const blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
      teardown();
      callbacks.current.onFinish?.(blob);
    };
    recorder.start();
    setRecording(true);

    const samples = new Uint8Array(analyser.fftSize);
    const startedAt = performance.now();
    let lastVoice = startedAt;
    let lastPaint = 0;
    let heardVoice = false;

    const tick = () => {
      if (active.current !== state) return;
      analyser.getByteTimeDomainData(samples);
      let sum = 0;
      for (let i = 0; i < samples.length; i++) {
        const v = (samples[i] - 128) / 128;
        sum += v * v;
      }
      const rms = Math.sqrt(sum / samples.length);
      const now = performance.now();

      if (rms > SPEECH_RMS) {
        heardVoice = true;
        lastVoice = now;
      }
      if (now - lastPaint > UI_INTERVAL_MS) {
        lastPaint = now;
        setLevel(Math.round(Math.min(1, rms * 6) * 20) / 20);
        setElapsed(Math.floor((now - startedAt) / 1000) * 1000);
      }

      const quietFor = now - lastVoice;
      const waited = now - startedAt;
      const auto = callbacks.current.autoStop;
      if (waited > MAX_MS || (auto && ((heardVoice && quietFor > SILENCE_MS) || (!heardVoice && waited > NO_SPEECH_MS)))) {
        stop();
        return;
      }
      state.raf = requestAnimationFrame(tick);
    };
    state.raf = requestAnimationFrame(tick);
  }, [stop, teardown]);

  // Leaving the page mid-recording must release the microphone without sending anything.
  useEffect(
    () => () => {
      const r = active.current;
      if (r) {
        r.recorder.onstop = null;
        if (r.recorder.state === "recording") r.recorder.stop();
      }
      teardown();
    },
    [teardown]
  );

  return { recording, level, elapsed, start, stop };
}
