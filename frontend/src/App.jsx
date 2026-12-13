import { useCallback, useEffect, useRef, useState } from "react";
import Composer from "./components/Composer.jsx";
import Conversation from "./components/Conversation.jsx";
import Header from "./components/Header.jsx";
import { Icon } from "./components/Icon.jsx";
import PolicyPanel from "./components/PolicyPanel.jsx";
import TextModelPanel from "./components/TextModelPanel.jsx";
import Timeline from "./components/Timeline.jsx";
import VoiceModelPanel from "./components/VoiceModelPanel.jsx";
import { useRecorder } from "./hooks/useRecorder.js";
import { describeError, getHealth, loadTextModel, loadVoiceModel, sendAudio, sendText } from "./lib/api.js";
import { DEMO_STEPS } from "./lib/demo.js";
import { loadPref, savePref } from "./lib/prefs.js";
import { speak, stopSpeaking } from "./lib/speech.js";
import { blobToWav16k } from "./lib/wav.js";

// ?demo=1 plays the paper's example silently on load (handy for screenshots and quick checks);
// add &turns=5 to stop after five turns, e.g. right when tough mode switches on.
const QUERY = new URLSearchParams(window.location.search);
const AUTO_DEMO = QUERY.get("demo") === "1";
const DEMO_LIMIT = Number(QUERY.get("turns")) || DEMO_STEPS.length;
const THEMES = ["auto", "light", "dark"];
// ?theme=dark|light|auto overrides the saved theme for this load.
const QUERY_THEME = THEMES.includes(QUERY.get("theme")) ? QUERY.get("theme") : null;
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const newId = () => (crypto.randomUUID ? crypto.randomUUID() : Math.random().toString(36).slice(2) + Date.now().toString(36));

export default function App() {
  const [sessionId, setSessionId] = useState(newId);
  const [health, setHealth] = useState(null);
  const [turns, setTurns] = useState([]);
  const [pending, setPending] = useState(null);
  const [error, setError] = useState(null);
  const [speakingTurn, setSpeakingTurn] = useState(null);
  const [demoRunning, setDemoRunning] = useState(false);

  const [inputMode, setInputMode] = useState(() => (AUTO_DEMO ? "type" : loadPref("mode", "voice")));
  const [speakOn, setSpeakOn] = useState(() => (AUTO_DEMO ? false : loadPref("speak", true)));
  const [hmmOn, setHmmOn] = useState(() => loadPref("hmm", true));
  const [autoStop, setAutoStop] = useState(() => loadPref("autoStop", true));
  const [theme, setTheme] = useState(() => QUERY_THEME ?? loadPref("theme", "auto"));
  // Which model reads the emotion in the text (a key of /api/health text_models). null until the backend
  // has told us the choices; then the saved pick, or the backend's default.
  const [textModel, setTextModel] = useState(() => loadPref("textModel", null));
  // Same for the voice emotion model (a key of /api/health voice_models).
  const [voiceModel, setVoiceModel] = useState(() => loadPref("voiceModel", null));

  // Latest values for callbacks that must not be re-created on every render.
  const live = useRef({});
  live.current = { sessionId, hmmOn, speakOn, inputMode, textModel, voiceModel };
  const demoCancel = useRef(false);
  const demoActive = useRef(false);
  const generation = useRef(0); // bumped whenever the conversation is reset, so late replies are dropped
  const checkHealthNow = useRef(() => {});
  const loadRequested = useRef(new Set());

  // ---- backend health: poll quickly while models load, slowly afterwards ----
  useEffect(() => {
    let alive = true;
    let timer;
    let inFlight = false;
    let again = false;
    const tick = async () => {
      if (inFlight) {
        again = true; // asked for a fresh look while one is under way: run once more when it lands
        return;
      }
      inFlight = true;
      clearTimeout(timer);
      let next;
      try {
        next = await getHealth();
      } catch {
        next = { offline: true };
      }
      inFlight = false;
      if (!alive) return;
      setHealth(next);
      if (again) {
        again = false;
        tick();
        return;
      }
      timer = setTimeout(tick, !next.offline && !next.warming ? 15000 : 2000);
    };
    checkHealthNow.current = tick;
    tick();
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, []);

  // ---- the text emotion model ----
  const ensureLoaded = useCallback(async (key) => {
    loadRequested.current.add(key);
    try {
      const status = await loadTextModel(key);
      setHealth((h) => (h?.text_models ? { ...h, text_models: h.text_models.map((m) => (m.key === key ? status : m)) } : h));
    } catch (err) {
      setError(describeError(err));
    }
    checkHealthNow.current();
  }, []);

  const pickTextModel = useCallback(
    (key) => {
      setTextModel(key);
      ensureLoaded(key);
    },
    [ensureLoaded]
  );

  // Once the choices are known: fall back to the default if the saved pick no longer exists, and load
  // the picked model if the backend has not (e.g. after a backend restart).
  useEffect(() => {
    const models = health?.text_models;
    if (!models) return;
    const picked = models.find((m) => m.key === textModel);
    if (!picked || picked.status === "unavailable") {
      setTextModel(health.text_model_default);
    } else if (picked.status === "not_loaded" && !loadRequested.current.has(picked.key)) {
      ensureLoaded(picked.key);
    }
  }, [health, textModel, ensureLoaded]);

  // ---- the voice emotion model (same pattern) ----
  const ensureVoiceLoaded = useCallback(async (key) => {
    loadRequested.current.add(`voice:${key}`);
    try {
      const status = await loadVoiceModel(key);
      setHealth((h) => (h?.voice_models ? { ...h, voice_models: h.voice_models.map((m) => (m.key === key ? status : m)) } : h));
    } catch (err) {
      setError(describeError(err));
    }
    checkHealthNow.current();
  }, []);

  const pickVoiceModel = useCallback(
    (key) => {
      setVoiceModel(key);
      ensureVoiceLoaded(key);
    },
    [ensureVoiceLoaded]
  );

  useEffect(() => {
    const models = health?.voice_models;
    if (!models) return;
    const picked = models.find((m) => m.key === voiceModel);
    if (!picked) {
      if (health.voice_model_default) setVoiceModel(health.voice_model_default);
    } else if (picked.status === "not_loaded" && !loadRequested.current.has(`voice:${picked.key}`)) {
      ensureVoiceLoaded(picked.key);
    }
  }, [health, voiceModel, ensureVoiceLoaded]);

  // ---- preferences ----
  useEffect(() => savePref("mode", inputMode), [inputMode]);
  useEffect(() => {
    if (!AUTO_DEMO) savePref("speak", speakOn);
  }, [speakOn]);
  useEffect(() => savePref("hmm", hmmOn), [hmmOn]);
  useEffect(() => savePref("autoStop", autoStop), [autoStop]);
  useEffect(() => {
    if (textModel) savePref("textModel", textModel);
  }, [textModel]);
  useEffect(() => {
    if (voiceModel) savePref("voiceModel", voiceModel);
  }, [voiceModel]);
  useEffect(() => {
    if (!QUERY_THEME) savePref("theme", theme);
    if (theme === "auto") delete document.documentElement.dataset.theme;
    else document.documentElement.dataset.theme = theme;
  }, [theme]);

  // ---- one conversational turn: request -> show -> (optionally) speak ----
  const runTurn = useCallback(async (request, optimistic) => {
    const gen = generation.current;
    stopSpeaking();
    setSpeakingTurn(null);
    setError(null);
    setPending(optimistic);
    let turn;
    try {
      turn = await request();
    } catch (err) {
      if (gen === generation.current) {
        setError(describeError(err));
        setPending(null);
      }
      return null;
    }
    if (gen !== generation.current) return null; // the conversation was reset while this was in flight
    setTurns((prev) => [...prev, turn]);
    setPending(null);
    const demoStopped = demoActive.current && demoCancel.current;
    if (live.current.speakOn && !demoStopped) {
      setSpeakingTurn(turn.turn);
      await speak({ text: turn.agent.text, emotion: turn.agent.emotion, prosody: turn.agent.prosody });
      setSpeakingTurn((current) => (current === turn.turn ? null : current));
    }
    return turn;
  }, []);

  const submitText = useCallback(
    (text) => {
      const clean = text.trim();
      if (!clean) return null;
      const { sessionId: id, hmmOn: hmm, textModel: model } = live.current;
      // No emotion is sent: the backend reads it from the text, with the model picked in the side panel.
      return runTurn(() => sendText({ sessionId: id, text: clean, hmmEnabled: hmm, textModel: model }), { kind: "text", text: clean });
    },
    [runTurn]
  );

  const onRecorded = useCallback(
    (blob) => {
      const { sessionId: id, hmmOn: hmm, textModel: model, voiceModel: vModel } = live.current;
      runTurn(
        async () => {
          const { wav, duration } = await blobToWav16k(blob);
          if (duration < 0.4) throw Object.assign(new Error("too short"), { code: "too_short" });
          return sendAudio({ sessionId: id, wav, hmmEnabled: hmm, textModel: model, voiceModel: vModel });
        },
        { kind: "voice" }
      );
    },
    [runTurn]
  );

  const recorder = useRecorder({ autoStop, onFinish: onRecorded, onError: (err) => setError(describeError(err)) });
  const busy = pending !== null;

  const toggleMic = useCallback(() => {
    if (recorder.recording) {
      recorder.stop();
    } else if (!busy) {
      stopSpeaking();
      setSpeakingTurn(null);
      setError(null);
      recorder.start();
    }
  }, [recorder, busy]);
  const toggleMicRef = useRef(toggleMic);
  toggleMicRef.current = toggleMic;

  // Space = talk / send, unless the user is typing or focused on a control.
  useEffect(() => {
    const onKey = (e) => {
      if (e.code !== "Space" || e.repeat || live.current.inputMode !== "voice") return;
      const target = e.target;
      if (["INPUT", "TEXTAREA", "SELECT", "BUTTON", "SUMMARY"].includes(target?.tagName) || target?.isContentEditable) return;
      e.preventDefault();
      toggleMicRef.current();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  // ---- the paper's example, replayed turn by turn ----
  const runDemo = useCallback(async () => {
    if (demoActive.current) {
      demoCancel.current = true;
      stopSpeaking();
      return;
    }
    demoActive.current = true;
    demoCancel.current = false;
    generation.current += 1;
    setDemoRunning(true);
    const id = newId();
    setSessionId(id);
    setTurns([]);
    for (const step of DEMO_STEPS.slice(0, DEMO_LIMIT)) {
      if (demoCancel.current) break;
      const turn = await runTurn(
        () => sendText({ sessionId: id, text: step.text, emotion: step.emotion, hmmEnabled: live.current.hmmOn }),
        { kind: "text", text: step.text, emotion: step.emotion }
      );
      if (!turn) break;
      await sleep(450);
    }
    demoActive.current = false;
    setDemoRunning(false);
  }, [runTurn]);

  const autoDemoStarted = useRef(false);
  useEffect(() => {
    if (AUTO_DEMO && health && !health.offline && !autoDemoStarted.current) {
      autoDemoStarted.current = true;
      runDemo();
    }
  }, [health, runDemo]);

  const newConversation = useCallback(() => {
    demoCancel.current = true;
    generation.current += 1;
    stopSpeaking();
    setSpeakingTurn(null);
    setTurns([]);
    setPending(null);
    setError(null);
    setSessionId(newId());
  }, []);

  const replay = useCallback((turn) => {
    stopSpeaking();
    setSpeakingTurn(turn.turn);
    speak({ text: turn.agent.text, emotion: turn.agent.emotion, prosody: turn.agent.prosody }).then(() =>
      setSpeakingTurn((current) => (current === turn.turn ? null : current))
    );
  }, []);

  const stopReplay = useCallback(() => {
    stopSpeaking();
    setSpeakingTurn(null);
  }, []);

  const cycleTheme = useCallback(() => setTheme((t) => THEMES[(THEMES.indexOf(t) + 1) % THEMES.length]), []);

  const voice = {
    ready: !!health && !health.offline && Object.values(health.voice).every((s) => s.ready),
    error: !!health && !health.offline && Object.values(health.voice).some((s) => s.error),
  };

  return (
    <div className="app">
      <Header health={health} theme={theme} onTheme={cycleTheme} onDemo={runDemo} demoRunning={demoRunning} onNew={newConversation} />

      {error && (
        <div className="banner" role="alert">
          <span>{error}</span>
          <button className="icon-btn icon-btn--bare" onClick={() => setError(null)} aria-label="Dismiss">
            <Icon name="x" size={16} />
          </button>
        </div>
      )}

      <main className="grid">
        <section className="card chat" aria-label="Conversation with the agent">
          <Conversation
            turns={turns}
            pending={pending}
            speakingTurn={speakingTurn}
            onReplay={replay}
            onStop={stopReplay}
            onDemo={runDemo}
            demoRunning={demoRunning}
          />
          <Composer
            mode={inputMode}
            onMode={setInputMode}
            recording={recorder.recording}
            level={recorder.level}
            elapsed={recorder.elapsed}
            onMic={toggleMic}
            busy={busy}
            voice={voice}
            onSendText={submitText}
            speakOn={speakOn}
            onSpeak={setSpeakOn}
            autoStop={autoStop}
            onAutoStop={setAutoStop}
          />
        </section>

        <aside className="side">
          <TextModelPanel models={health?.text_models ?? []} value={textModel} onPick={pickTextModel} latest={turns[turns.length - 1]} />
          <VoiceModelPanel models={health?.voice_models ?? []} value={voiceModel} onPick={pickVoiceModel} latest={turns[turns.length - 1]} />
          <PolicyPanel latest={turns[turns.length - 1]} hmmOn={hmmOn} onHmm={setHmmOn} />
          <Timeline turns={turns} />
        </aside>
      </main>

      <footer className="foot">
        Research demo of <em>EQ-Negotiator: An Emotion-Reasoning LLM Agent in Credit Dialogues</em> (Liu, Long &amp; Brintrup, 2025). Voice and text
        emotion by the models picked in the side panel. Not for use on real debtors.
      </footer>
    </div>
  );
}
