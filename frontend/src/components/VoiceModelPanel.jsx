import { memo } from "react";
import { EMOTIONS, meta } from "../lib/emotions.js";
import { EmotionDot } from "./EmotionBadge.jsx";
import { StatusPill } from "./TextModelPanel.jsx";

// What the picked voice model heard in the latest spoken turn: every emotion's score, before the blend
// with the words (the final emotion is shown in the conversation and the policy panel).
function LastHeard({ turn }) {
  const c = turn.client;
  const v = c.source === "voice+text" ? c.parts?.voice : c.source === "voice" ? c : null;
  if (!v?.scores) return null;
  const ms = turn.meta?.timings_ms?.emotion;
  const rows = EMOTIONS.map((e) => [e, v.scores[e] ?? 0]).sort((a, b) => b[1] - a[1]);
  return (
    <div className="scores scores--client">
      <h3>
        Last spoken turn <small>{[v.reader ?? c.reader, ms != null ? `${ms} ms` : null].filter(Boolean).join(" · ")}</small>
      </h3>
      {rows.map(([emotion, value]) => (
        <div key={emotion} className={`score ${emotion === v.emotion ? "is-chosen" : ""}`}>
          <span className="score__name">
            <EmotionDot emotion={emotion} />
            {meta(emotion).label}
          </span>
          <span className="score__bar" aria-hidden="true">
            <i style={{ width: `${value * 100}%` }} />
          </span>
          <span className="score__val">{Math.round(value * 100)}%</span>
        </div>
      ))}
      {c.source === "voice+text" && (
        <p className="caption">
          The voice heard <strong>{meta(v.emotion).label}</strong>; blended with your words, the final emotion was{" "}
          <strong>{meta(c.emotion).label}</strong>.
        </p>
      )}
    </div>
  );
}

function VoiceModelPanel({ models, value, onPick, latest }) {
  const selected = models.find((m) => m.key === value);
  const spoken = latest && (latest.client.source === "voice" || latest.client.source === "voice+text") ? latest : null;
  return (
    <section className="card panel" aria-labelledby="voicemodel-h">
      <div className="panel__head">
        <h2 id="voicemodel-h">Voice emotion model</h2>
        {selected && <StatusPill status={selected.status} />}
      </div>

      <label className="field">
        <span className="field__label">Listens to how you sound when you speak</span>
        <span className="select-wrap">
          <select className="select" value={value ?? ""} onChange={(e) => onPick(e.target.value)} disabled={!models.length}>
            {!models.length && <option value="">Backend not connected</option>}
            {models.map((m) => (
              <option key={m.key} value={m.key}>
                {m.label}
              </option>
            ))}
          </select>
        </span>
      </label>

      {selected && <p className="caption">{selected.note}</p>}
      {selected?.status === "loading" && (
        <p className="caption">Loading the model. The first time, it is downloaded first, so this can take a minute or two.</p>
      )}
      {selected?.status === "error" && <p className="caption caption--bad">Could not load it: {selected.error}</p>}

      {spoken && <LastHeard turn={spoken} />}
    </section>
  );
}

export default memo(VoiceModelPanel);
