import { meta } from "../lib/emotions.js";

// Emotion is never colour alone: every badge carries an emoji and the emotion's name.
export default function EmotionBadge({ emotion, confidence, prefix }) {
  const m = meta(emotion);
  return (
    <span className="chip" style={{ "--emo": `var(--e-${emotion})` }}>
      <span aria-hidden="true">{m.emoji}</span>
      <span>
        {prefix ? `${prefix} ` : ""}
        {m.label}
      </span>
      {confidence != null && <span className="chip__pct">{Math.round(confidence * 100)}%</span>}
    </span>
  );
}
