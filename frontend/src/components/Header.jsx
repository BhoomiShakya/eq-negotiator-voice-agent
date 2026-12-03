import { Icon } from "./Icon.jsx";

function Pill({ tone, label, title }) {
  return (
    <span className={`pill pill--${tone}`} title={title}>
      <i className="pill__dot" aria-hidden="true" />
      {label}
    </span>
  );
}

// Status is always dot + words, never colour alone.
function deriveStatus(health) {
  if (!health) return { voice: { tone: "idle", label: "Connecting…" }, llm: null };
  if (health.offline) {
    return {
      voice: { tone: "bad", label: "Backend offline", title: "Start it with: uvicorn app.main:app --port 8000" },
      llm: null,
    };
  }
  const states = Object.values(health.voice);
  const errors = states.filter((s) => s.error).map((s) => `${s.model}: ${s.error}`);
  let voice;
  if (errors.length) voice = { tone: "bad", label: "Voice unavailable", title: errors.join("\n") };
  else if (states.every((s) => s.ready)) voice = { tone: "good", label: "Voice ready", title: "emotion2vec+ and Whisper are loaded" };
  else voice = { tone: "warn", label: "Loading voice models…", title: "First start downloads the models; later starts take a few seconds." };

  const llm = health.llm.live
    ? {
        tone: "good",
        label: `Claude · ${health.llm.model}`,
        title: `Replies are written and restyled by Claude${health.llm.provider === "claude-cli" ? " (through the claude CLI)" : ""}`,
      }
    : { tone: "idle", label: "Offline replies", title: "No ANTHROPIC_API_KEY set and LLM_PROVIDER is not 'cli' - using the built-in reply engine" };
  return { voice, llm };
}

export default function Header({ health, theme, onTheme, onDemo, demoRunning, onNew }) {
  const { voice, llm } = deriveStatus(health);
  const themeIcon = theme === "light" ? "sun" : theme === "dark" ? "moon" : "auto";
  const themeLabel = theme === "auto" ? "Theme: follow system" : `Theme: ${theme}`;

  return (
    <header className="top">
      <div className="brand">
        <div className="brand__mark" aria-hidden="true">
          <Icon name="mic" size={20} />
        </div>
        <div>
          <h1>EQ-Negotiator</h1>
          <p>An emotion-reasoning credit agent · paper demo</p>
        </div>
      </div>

      <div className="top__right">
        <div className="pills">
          <Pill {...voice} />
          {llm && <Pill {...llm} />}
        </div>
        <button className="btn btn--ghost" onClick={onDemo} title="Run the 8-turn example from the paper's Figure 3">
          <Icon name={demoRunning ? "stop" : "play"} size={15} />
          {demoRunning ? "Stop example" : "Paper example"}
        </button>
        <button className="btn btn--ghost" onClick={onNew}>
          <Icon name="plus" size={15} />
          New
        </button>
        <button className="icon-btn" onClick={onTheme} aria-label={themeLabel} title={themeLabel}>
          <Icon name={themeIcon} size={17} />
        </button>
      </div>
    </header>
  );
}
