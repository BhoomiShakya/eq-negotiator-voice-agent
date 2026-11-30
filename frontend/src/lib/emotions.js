// The paper's 7-emotion space (same order as the backend tables).
export const EMOTIONS = ["joy", "sadness", "anger", "fear", "surprise", "disgust", "neutral"];

// Paper §3.2: these four count towards the "tough mode" trigger.
export const NEGATIVE = new Set(["sadness", "anger", "fear", "disgust"]);

export const META = {
  joy: { label: "Joy", emoji: "😊" },
  sadness: { label: "Sadness", emoji: "😢" },
  anger: { label: "Anger", emoji: "😠" },
  fear: { label: "Fear", emoji: "😨" },
  surprise: { label: "Surprise", emoji: "😮" },
  disgust: { label: "Disgust", emoji: "🤢" },
  neutral: { label: "Neutral", emoji: "😐" },
};

// Timeline rows, top to bottom: positive, neutral, then the four negatives.
export const TIMELINE_ORDER = ["joy", "surprise", "neutral", "sadness", "fear", "anger", "disgust"];

export const meta = (emotion) => META[emotion] ?? META.neutral;
