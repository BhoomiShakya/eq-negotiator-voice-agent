import { meta } from "../lib/emotions.js";

// A small dot in the emotion's own hue. It always sits next to the emotion's name, so colour is never the only cue.
export function EmotionDot({ emotion }) {
  return <i className="emo-dot" style={{ "--emo": `var(--e-${emotion})` }} aria-hidden="true" />;
}

export default function EmotionBadge({ emotion, confidence, prefix }) {
  const m = meta(emotion);
  return (
    <span className="chip" style={{ "--emo": `var(--e-${emotion})` }}>
      <EmotionDot emotion={emotion} />
      <span>
        {prefix ? `${prefix} ` : ""}
        {m.label}
      </span>
      {confidence != null && <span className="chip__pct">{Math.round(confidence * 100)}%</span>}
    </span>
  );
}
