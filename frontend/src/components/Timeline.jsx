import { memo, useState } from "react";
import { TIMELINE_ORDER, confidenceToShow, meta } from "../lib/emotions.js";
import { EmotionDot } from "./EmotionBadge.jsx";

// The paper's Figure 3, live: the client's emotion and the agent's emotion, turn by turn.
// Rows run positive -> neutral -> negative. Two series: You (blue circles) and Agent (orange squares).
const W = 340;
const ROW = 27;
const LEFT = 84;
const RIGHT = 52;
const TOP = 8;
const BOTTOM = 24;
const H = TOP + TIMELINE_ORDER.length * ROW + BOTTOM;
const PLOT_W = W - LEFT - RIGHT;
const NEG_FROM = TIMELINE_ORDER.indexOf("sadness"); // first negative row

const yOf = (emotion) => TOP + TIMELINE_ORDER.indexOf(emotion) * ROW + ROW / 2;
const xOf = (i, n) => (n <= 1 ? LEFT + PLOT_W / 2 : LEFT + (i * PLOT_W) / (n - 1));
const line = (points) => points.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`).join(" ");

function Tip({ turn, index, n }) {
  const pct = (xOf(index, n) / W) * 100;
  const you = meta(turn.client.emotion);
  const agent = meta(turn.agent.emotion);
  return (
    <div className="tl-tip" style={{ left: `clamp(86px, ${pct}%, calc(100% - 86px))` }} role="status">
      <strong>Turn {turn.turn}</strong>
      <div className="tl-tip__row">
        <i className="key key--you" aria-hidden="true" />
        <span>You</span>
        <b>
          <EmotionDot emotion={turn.client.emotion} />
          {you.label}
        </b>
        {confidenceToShow(turn.client) != null && <span>{Math.round(turn.client.confidence * 100)}%</span>}
      </div>
      <div className="tl-tip__row">
        <i className="key key--agent" aria-hidden="true" />
        <span>Agent</span>
        <b>
          <EmotionDot emotion={turn.agent.emotion} />
          {agent.label}
        </b>
        <span>{turn.policy.mode === "HMM" ? "tough mode" : "normal mode"}</span>
      </div>
    </div>
  );
}

function Timeline({ turns }) {
  const [hover, setHover] = useState(null);
  const n = turns.length;

  const you = turns.map((t, i) => [xOf(i, n), yOf(t.client.emotion)]);
  const agent = turns.map((t, i) => [xOf(i, n), yOf(t.agent.emotion)]);
  const hitW = Math.max(24, n <= 1 ? PLOT_W : PLOT_W / (n - 1));

  // Direct end-labels only when the two last points are apart; otherwise the legend carries identity.
  const last = n - 1;
  const showEndLabels = n > 0 && Math.abs(you[last][1] - agent[last][1]) >= 16;

  return (
    <section className="card panel" aria-labelledby="timeline-h">
      <div className="panel__head">
        <h2 id="timeline-h">Emotion timeline</h2>
        <div className="legend" aria-hidden="true">
          <span>
            <i className="key key--you" /> You
          </span>
          <span>
            <i className="key key--agent" /> Agent
          </span>
        </div>
      </div>

      <div className="tl" onPointerLeave={() => setHover(null)}>
        <svg
          viewBox={`0 0 ${W} ${H}`}
          role="group"
          aria-label={n ? `Emotion timeline over ${n} turns. Use the table view below for exact values.` : "Emotion timeline, no turns yet"}
        >
          <rect className="tl-wash" x={0} y={TOP + NEG_FROM * ROW} width={W} height={(TIMELINE_ORDER.length - NEG_FROM) * ROW} />
          {TIMELINE_ORDER.map((emotion, i) => (
            <g key={emotion}>
              <line className="tl-grid" x1={LEFT - 4} x2={W - RIGHT + 8} y1={TOP + i * ROW} y2={TOP + i * ROW} />
              <text className="tl-label" x={LEFT - 10} y={yOf(emotion) + 4} textAnchor="end">
                {meta(emotion).label}
              </text>
            </g>
          ))}
          <line className="tl-axis" x1={LEFT - 4} x2={W - RIGHT + 8} y1={TOP + TIMELINE_ORDER.length * ROW} y2={TOP + TIMELINE_ORDER.length * ROW} />

          {turns.map((t, i) =>
            n <= 10 || i % 2 === 0 || i === last ? (
              <text key={t.turn} className="tl-tick" x={xOf(i, n)} y={H - 7} textAnchor="middle">
                {t.turn}
              </text>
            ) : null
          )}

          {hover !== null && turns[hover] && <line className="tl-cross" x1={xOf(hover, n)} x2={xOf(hover, n)} y1={TOP} y2={TOP + TIMELINE_ORDER.length * ROW} />}

          {n > 1 && <path className="tl-line tl-line--you" d={line(you)} />}
          {n > 1 && <path className="tl-line tl-line--agent" d={line(agent)} />}

          {turns.map((t, i) => {
            const same = you[i][1] === agent[i][1]; // nudge apart so both markers stay visible
            return (
              <g key={t.turn} className={hover === i ? "is-hover" : ""}>
                <circle className="tl-dot tl-dot--you" cx={you[i][0] + (same ? -3.5 : 0)} cy={you[i][1]} r={5} />
                <rect className="tl-dot tl-dot--agent" x={agent[i][0] + (same ? 3.5 : 0) - 4.5} y={agent[i][1] - 4.5} width={9} height={9} rx={2} />
              </g>
            );
          })}

          {showEndLabels && (
            <>
              <text className="tl-end" x={you[last][0] + 12} y={you[last][1] + 4}>
                You
              </text>
              <text className="tl-end" x={agent[last][0] + 12} y={agent[last][1] + 4}>
                Agent
              </text>
            </>
          )}

          {/* hit targets: at least 24px wide, reachable by pointer and keyboard */}
          {turns.map((t, i) => (
            <rect
              key={t.turn}
              className="tl-hit"
              x={xOf(i, n) - hitW / 2}
              y={0}
              width={hitW}
              height={H}
              tabIndex={0}
              aria-label={`Turn ${t.turn}: you ${t.client.emotion}, agent ${t.agent.emotion}`}
              onPointerEnter={() => setHover(i)}
              onFocus={() => setHover(i)}
              onBlur={() => setHover(null)}
            />
          ))}
        </svg>

        {n === 0 && <p className="tl-empty">The timeline fills in as you talk.</p>}
        {hover !== null && turns[hover] && <Tip turn={turns[hover]} index={hover} n={n} />}
      </div>

      {n > 0 && (
        <details className="tl-table">
          <summary>Table view</summary>
          <table>
            <thead>
              <tr>
                <th>Turn</th>
                <th>You</th>
                <th>Agent</th>
                <th>Mode</th>
              </tr>
            </thead>
            <tbody>
              {turns.map((t) => (
                <tr key={t.turn}>
                  <td>{t.turn}</td>
                  <td>{meta(t.client.emotion).label}</td>
                  <td>{meta(t.agent.emotion).label}</td>
                  <td>{t.policy.mode === "HMM" ? "Tough (HMM)" : "Normal (WSLS)"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      )}
    </section>
  );
}

export default memo(Timeline);
