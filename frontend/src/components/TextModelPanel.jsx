import { memo } from "react";
import { EMOTIONS, meta } from "../lib/emotions.js";
import { EmotionDot } from "./EmotionBadge.jsx";

// Status is always dot + words, never colour alone (same pills as the header).
const STATUS = {
  ready: { tone: "good", label: "Ready" },
  loading: { tone: "warn", label: "Loading…" },
  not_loaded: { tone: "idle", label: "Not loaded" },
  error: { tone: "bad", label: "Failed to load" },
  unavailable: { tone: "idle", label: "Not set up" },
};

export function StatusPill({ status }) {
  const s = STATUS[status] ?? { tone: "idle", label: "…" };
  return (
    <span className={`pill pill--${s.tone}`}>
      <i className="pill__dot" aria-hidden="true" />
      {s.label}
    </span>
  );
}

// What the picked model said about the latest message: every emotion's score when the model gives
// scores (the local models), just the label for Claude (it names one emotion without a probability).
function LastReading({ turn }) {
  const c = turn.client;
  const ms = turn.meta?.timings_ms?.emotion ?? turn.meta?.timings_ms?.text_emotion;
  const words = c.source === "voice+text" ? c.parts?.text : c;
  const reader = words?.reader;
  if (!reader) return null;

  const rows = c.source === "text" ? EMOTIONS.map((e) => [e, c.scores?.[e] ?? 0]).sort((a, b) => b[1] - a[1]) : null;
  return (
    <div className="scores scores--client">
      <h3>
        Last message <small>{[reader, ms != null ? `${ms} ms` : null].filter(Boolean).join(" · ")}</small>
      </h3>
      <p className="last-text">&ldquo;{c.text}&rdquo;</p>
      {rows ? (
        rows.map(([emotion, value]) => (
          <div key={emotion} className={`score ${emotion === c.emotion ? "is-chosen" : ""}`}>
            <span className="score__name">
              <EmotionDot emotion={emotion} />
              {meta(emotion).label}
            </span>
            <span className="score__bar" aria-hidden="true">
              <i style={{ width: `${value * 100}%` }} />
            </span>
            <span className="score__val">{Math.round(value * 100)}%</span>
          </div>
        ))
      ) : (
        <p className="caption">
          Read as <strong>{meta(words.emotion).label}</strong>
          {c.source === "voice+text" ? " from your words (blended with your voice for the final emotion)." : ". Claude names one emotion without scores."}
        </p>
      )}
    </div>
  );
}

function TextModelPanel({ models, value, onPick, latest }) {
  const selected = models.find((m) => m.key === value);
  return (
    <section className="card panel" aria-labelledby="textmodel-h">
      <div className="panel__head">
        <h2 id="textmodel-h">Emotion model</h2>
        {selected && <StatusPill status={selected.status} />}
      </div>

      <label className="field">
        <span className="field__label">Reads the emotion in what you type (and in your spoken words)</span>
        <span className="select-wrap">
          <select className="select" value={value ?? ""} onChange={(e) => onPick(e.target.value)} disabled={!models.length}>
            {!models.length && <option value="">Backend not connected</option>}
            {models.map((m) => (
              <option key={m.key} value={m.key} disabled={m.status === "unavailable"}>
                {m.label}
                {m.status === "unavailable" ? " (not set up)" : ""}
              </option>
            ))}
          </select>
        </span>
      </label>

      {selected && <p className="caption">{selected.note}</p>}
      {selected?.status === "loading" && (
        <p className="caption">
          Loading the model. The first time, it is downloaded{selected.kind === "onnx" ? " and converted" : ""} first, so this can take a minute or two.
        </p>
      )}
      {selected?.status === "error" && <p className="caption caption--bad">Could not load it: {selected.error}</p>}

      {latest && <LastReading turn={latest} />}
    </section>
  );
}

export default memo(TextModelPanel);
