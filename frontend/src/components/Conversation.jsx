import { memo, useEffect, useRef } from "react";
import EmotionBadge from "./EmotionBadge.jsx";
import { Icon } from "./Icon.jsx";
import { confidenceToShow } from "../lib/emotions.js";

function Avatar() {
  return (
    <div className="avatar" aria-hidden="true">
      EQ
    </div>
  );
}

function SpeakingBars() {
  return (
    <span className="eq" aria-hidden="true">
      <i />
      <i />
      <i />
      <i />
    </span>
  );
}

// Where the client's emotion came from. "manual" is only the scripted replay of the paper's Figure 3.
const SOURCE_NOTE = {
  voice: "heard by emotion2vec+",
  text: "read from the text",
  llm: "read from the text by Claude",
  manual: "scripted emotion (paper example)",
};

// For a spoken turn the badge is a blend of two readings; show both so a wrong call can be traced.
// `reader` names the text model picked in the side panel, so readings from different models can be compared.
function sourceNote(client, ms) {
  if (client.source === "voice+text" && client.parts) {
    const by = client.parts.text.reader ? ` by ${client.parts.text.reader}` : "";
    return `voice sounded ${client.parts.voice.emotion} · words read as ${client.parts.text.emotion}${by}`;
  }
  if ((client.source === "text" || client.source === "llm") && client.reader) {
    return `read by ${client.reader}${ms != null ? ` · ${ms} ms` : ""}`;
  }
  return SOURCE_NOTE[client.source] ?? "";
}

function ClientBubble({ client, ms }) {
  return (
    <div className="row row--client">
      <div className="bubble bubble--client">
        <p>{client.text}</p>
        {client.emotion && (
          <div className="meta">
            <EmotionBadge emotion={client.emotion} confidence={confidenceToShow(client)} />
            <span className="meta__note">{sourceNote(client, ms)}</span>
          </div>
        )}
      </div>
    </div>
  );
}

function AgentBubble({ turn, speaking, onReplay, onStop }) {
  const { agent, policy, meta } = turn;
  const restyled = agent.draft && agent.draft !== agent.text;
  return (
    <div className="row row--agent">
      <Avatar />
      <div className="bubble bubble--agent" style={{ "--emo": `var(--e-${agent.emotion})` }}>
        <p>{agent.text}</p>
        <div className="meta">
          <EmotionBadge emotion={agent.emotion} prefix="Agent tone:" />
          <span className={`mode-tag ${policy.mode === "HMM" ? "mode-tag--tough" : ""}`}>
            {policy.mode === "HMM" ? "Tough mode · HMM" : "Normal · WSLS"}
          </span>
          {speaking ? (
            <button className="link-btn" onClick={onStop} aria-label="Stop speaking">
              <SpeakingBars /> Stop
            </button>
          ) : (
            <button className="link-btn" onClick={() => onReplay(turn)} aria-label="Play this reply aloud">
              <Icon name="volume" size={14} /> Play
            </button>
          )}
        </div>
        {restyled && (
          <details className="orig">
            <summary>See the original, un-styled reply</summary>
            <p>{agent.draft}</p>
          </details>
        )}
        {meta.warning && <p className="warn-note">{meta.warning}</p>}
      </div>
    </div>
  );
}

// `pending.emotion` is only set by the scripted replay. A typed message shows no emotion badge until
// the backend has read one from the text.
function Pending({ pending }) {
  return (
    <>
      {pending.kind === "text" ? (
        <ClientBubble client={{ text: pending.text, emotion: pending.emotion, source: "manual" }} />
      ) : (
        <div className="row row--client">
          <div className="bubble bubble--client bubble--ghost">
            <p>Listening to how you said it…</p>
          </div>
        </div>
      )}
      <div className="row row--agent">
        <Avatar />
        <div className="bubble bubble--agent bubble--typing" aria-label="The agent is replying">
          <span className="dots" aria-hidden="true">
            <i />
            <i />
            <i />
          </span>
        </div>
      </div>
    </>
  );
}

function EmptyState({ onDemo, demoRunning }) {
  return (
    <div className="empty">
      <div className="empty__orb" aria-hidden="true" />
      <h2>Talk to an agent that has an emotional strategy</h2>
      <p>
        Speak as a client in debt would. <strong>emotion2vec+</strong> listens to <em>how</em> you say it, the paper&apos;s policy decides
        what the agent should feel, and the reply is written <em>and spoken</em> in that tone.
      </p>
      <ul className="hints">
        <li>&ldquo;I&apos;m drowning in debt. Is settlement even worth it?&rdquo;</li>
        <li>&ldquo;What kind of ridiculous fees are they hiding?&rdquo;</li>
        <li>&ldquo;Wait, you mean my credit can bounce back?&rdquo;</li>
      </ul>
      <button className="btn btn--soft" onClick={onDemo} disabled={demoRunning}>
        <Icon name="play" size={15} /> Replay the paper&apos;s 8-turn example
      </button>
    </div>
  );
}

function Conversation({ turns, pending, speakingTurn, onReplay, onStop, onDemo, demoRunning }) {
  const scroller = useRef(null);
  useEffect(() => {
    const el = scroller.current;
    if (el) el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
  }, [turns.length, pending]);

  const empty = turns.length === 0 && !pending;
  return (
    <div className="convo" ref={scroller} role="log" aria-live="polite" aria-label="Conversation">
      {empty ? (
        <EmptyState onDemo={onDemo} demoRunning={demoRunning} />
      ) : (
        <>
          {turns.map((turn) => (
            <div className="exchange" key={turn.turn}>
              <ClientBubble client={turn.client} ms={turn.meta?.timings_ms?.emotion} />
              <AgentBubble turn={turn} speaking={speakingTurn === turn.turn} onReplay={onReplay} onStop={onStop} />
            </div>
          ))}
          {pending && <Pending pending={pending} />}
        </>
      )}
    </div>
  );
}

export default memo(Conversation);
