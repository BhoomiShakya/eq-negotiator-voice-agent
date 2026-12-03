import { memo } from "react";
import { NEGATIVE, meta } from "../lib/emotions.js";
import { EmotionDot } from "./EmotionBadge.jsx";
import { Icon } from "./Icon.jsx";

function HmmScores({ scores, chosen }) {
  const rows = Object.entries(scores).sort((a, b) => b[1] - a[1]);
  const top = rows[0][1] || 1;
  return (
    <div className="scores">
      <h3>
        HMM scores <small>transition × emission × bias</small>
      </h3>
      {rows.map(([emotion, value]) => (
        <div key={emotion} className={`score ${emotion === chosen ? "is-chosen" : ""}`}>
          <span className="score__name">
            <EmotionDot emotion={emotion} />
            {meta(emotion).label}
          </span>
          <span className="score__bar" aria-hidden="true">
            <i style={{ width: `${(value / top) * 100}%` }} />
          </span>
          <span className="score__val">{Math.round(value * 100)}%</span>
        </div>
      ))}
    </div>
  );
}

function PolicyPanel({ latest, hmmOn, onHmm }) {
  const p = latest?.policy;
  const size = p?.window_size ?? 5;
  const trigger = p?.trigger ?? 4;
  const tough = p?.mode === "HMM";
  // The last `size` client emotions, oldest first; unfilled slots stay empty.
  const slots = Array.from({ length: size }, (_, i) => (p ? p.window[p.window.length - size + i] : undefined));

  return (
    <section className="card panel" aria-labelledby="policy-h">
      <div className="panel__head">
        <h2 id="policy-h">How it decides</h2>
        <label className="switch switch--sm" title="Switch the paper's HMM policy on or off">
          <input type="checkbox" checked={hmmOn} onChange={(e) => onHmm(e.target.checked)} />
          <span className="switch__track" aria-hidden="true" />
          <span>Tough mode</span>
        </label>
      </div>

      <div className={`mode ${tough ? "mode--tough" : ""}`}>
        <span className="mode__icon" aria-hidden="true">
          <Icon name={tough ? "shield" : "check"} size={18} />
        </span>
        <div>
          <strong>{p ? (tough ? "Tough mode" : "Normal mode") : "Waiting for the first turn"}</strong>
          <span>{tough ? "Hidden Markov Model" : "Win-Stay, Lose-Shift"}</span>
        </div>
      </div>

      <div className="window" role="img" aria-label="The client's last five emotions">
        {slots.map((emotion, i) => (
          <span
            key={i}
            className={`slot ${emotion ? (NEGATIVE.has(emotion) ? "slot--filled slot--neg" : "slot--filled") : "slot--empty"}`}
            style={emotion ? { "--emo": `var(--e-${emotion})` } : undefined}
            title={emotion ? meta(emotion).label : "no turn yet"}
          >
            {emotion ? meta(emotion).abbr : ""}
          </span>
        ))}
      </div>
      <p className="caption">
        {p
          ? `${p.negatives} of the last ${p.window.length} client turns were negative · tough mode needs ${trigger} of ${size}`
          : `Tough mode switches on when ${trigger} of the client's last ${size} messages are negative.`}
      </p>

      {p && <p className="reason">{p.reason}</p>}
      {p?.scores && <HmmScores scores={p.scores} chosen={p.agent_emotion} />}
    </section>
  );
}

export default memo(PolicyPanel);
