// The paper's 7-emotion space (same order as the backend tables).
export const EMOTIONS = ["joy", "sadness", "anger", "fear", "surprise", "disgust", "neutral"];

// Paper §3.2: these four count towards the "tough mode" trigger.
export const NEGATIVE = new Set(["sadness", "anger", "fear", "disgust"]);

// `abbr` is the three-letter code used where there is no room for the full name.
export const META = {
  joy: { label: "Joy", abbr: "Joy" },
  sadness: { label: "Sadness", abbr: "Sad" },
  anger: { label: "Anger", abbr: "Ang" },
  fear: { label: "Fear", abbr: "Fea" },
  surprise: { label: "Surprise", abbr: "Sur" },
  disgust: { label: "Disgust", abbr: "Dis" },
  neutral: { label: "Neutral", abbr: "Neu" },
};

// Timeline rows, top to bottom: positive, neutral, then the four negatives.
export const TIMELINE_ORDER = ["joy", "surprise", "neutral", "sadness", "fear", "anger", "disgust"];

export const meta = (emotion) => META[emotion] ?? META.neutral;

// A confidence percentage is only meaningful when a model produced real scores (emotion2vec+, or the
// local text model). Claude names one emotion and gives no probability, so nothing is shown for it, and
// nothing for the scripted replay's own labels. For a spoken turn the blend counts only if the words
// were read by a model that has scores.
export function confidenceToShow(client) {
  if (client.source === "voice" || client.source === "text") return client.confidence;
  if (client.source === "voice+text" && client.parts?.text?.source === "text") return client.confidence;
  return null;
}
