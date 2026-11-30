import { useState } from "react";
import { Icon } from "./Icon.jsx";

function Switch({ checked, onChange, label }) {
  return (
    <label className="switch">
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      <span className="switch__track" aria-hidden="true" />
      <span>{label}</span>
    </label>
  );
}

function micHint({ recording, elapsed, busy, voice }) {
  if (recording) return `Listening… ${Math.round(elapsed / 1000)}s · tap to send`;
  if (busy) return "Working on a reply…";
  if (voice.error) return "Voice models failed to load. Use Type mode, or check the backend log.";
  if (!voice.ready) return "Loading voice models… Type mode is available meanwhile.";
  return "Tap to talk · or press Space";
}

export default function Composer(props) {
  const {
    mode, onMode, recording, level, elapsed, onMic, busy, voice,
    onSendText, speakOn, onSpeak, autoStop, onAutoStop,
  } = props;
  const [text, setText] = useState("");

  const submit = (e) => {
    e.preventDefault();
    if (!text.trim() || busy) return;
    onSendText(text);
    setText("");
  };

  const micDisabled = !recording && (busy || !voice.ready);

  return (
    <div className="composer">
      <div className="composer__bar">
        <div className="seg" role="tablist" aria-label="Input mode">
          {["voice", "type"].map((m) => (
            <button key={m} role="tab" aria-selected={mode === m} className={mode === m ? "is-on" : ""} onClick={() => onMode(m)}>
              {m === "voice" ? "Voice" : "Type"}
            </button>
          ))}
        </div>
        <div className="composer__switches">
          <Switch checked={speakOn} onChange={onSpeak} label="Speak replies" />
          {mode === "voice" && <Switch checked={autoStop} onChange={onAutoStop} label="Auto-stop" />}
        </div>
      </div>

      {mode === "voice" ? (
        <div className="voice">
          <button
            className={`mic ${recording ? "mic--rec" : ""}`}
            style={{ "--level": level }}
            onClick={onMic}
            disabled={micDisabled}
            aria-pressed={recording}
            aria-label={recording ? "Stop recording and send" : "Start recording"}
          >
            <Icon name={recording ? "stop" : "mic"} size={30} />
          </button>
          <p className="voice__hint">{micHint({ recording, elapsed, busy, voice })}</p>
        </div>
      ) : (
        <div className="typed">
          <form className="typed__row" onSubmit={submit}>
            <input
              value={text}
              onChange={(e) => setText(e.target.value)}
              placeholder="Type what the client says…"
              maxLength={1000}
              aria-label="Client message"
              disabled={busy}
            />
            <button type="submit" className="send" disabled={busy || !text.trim()} aria-label="Send">
              <Icon name="send" size={18} />
            </button>
          </form>
          <p className="typed__hint">The client's emotion is read from your words automatically.</p>
        </div>
      )}
    </div>
  );
}
