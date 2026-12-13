# EQ-Negotiator, as a working app

A talk-to-it implementation of **"EQ-Negotiator: An Emotion-Reasoning LLM Agent in Credit Dialogues"**
(Liu, Long & Brintrup, arXiv 2503.21080). You speak as a client in debt. The agent hears *how* you
said it, decides what emotion it should show using the paper's policy, writes its reply in that tone,
and speaks it with matching prosody. Every step is visible on screen.

![light theme, paper example](docs/screenshot-light.png)

## What happens on each turn

```
 mic ──► 16 kHz WAV ──► faster-whisper ──► transcript ─────────────────────────┐
              │                                                                 │
              └────────► voice model  ──► client emotion (7 classes) ──┐        │
                                                                        ▼        ▼
   last 5 client emotions ──► policy: WSLS table  or  HMM "tough mode" ──► agent emotion
                                                                        │
              Claude drafts a neutral reply, then restyles it ◄─────────┘
                                   │
                                   ▼
        text on screen  +  edge-tts speech (rate / pitch / volume set by the emotion)
```

| Paper | In this app | File |
|---|---|---|
| Step 1: emotion recognition (fine-tuned RoBERTa on **text**) | **Typed text:** Claude Haiku reads the emotion (a deliberate change: the paper's own RoBERTa is not published, and the off-the-shelf DistilRoBERTa I tried first was wrong too often), with that local DistilRoBERTa as the fallback. **Voice:** a voice emotion model on your voice (emotion2vec+ base unless you pick another), blended with a reading of the words, plus Whisper for the transcript | `backend/app/agent.py`, `backend/app/recognition.py`, `backend/app/emotions.py`, `backend/app/voice_models.py` |
| Step 2a: Win-Stay, Lose-Shift payoff table (Table 1) | `PAYOFF`, `EQPolicy.payoff_choice` | `backend/app/policy.py` |
| Step 2b: HMM, switched on when ≥ 4 of the last 5 client emotions are negative (Tables 2-3) | `EQPolicy.hmm_scores`, `EQPolicy.decide` | `backend/app/policy.py` |
| Step 3: GPT-4o rewrites the reply in the chosen emotion | Claude drafts, then restyles ("See the original" on every reply) | `backend/app/agent.py` |
| *(not in the paper)* emotional speech | per-phrase delivery (rate, pitch, loudness, pauses) per emotion on edge-tts, with a browser fallback | `backend/app/tts.py`, `frontend/src/lib/speech.js` |

## Quick start

Needs Python 3.10+ and Node 18+. On this machine the venv and `node_modules` are already installed.

```bash
cd backend
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # optional: put your ANTHROPIC_API_KEY in it
cd ../frontend && npm install

cd .. && ./run.sh               # backend :8000 + frontend :5173  ->  open http://localhost:5173
```

The first start downloads emotion2vec+ base (1.1 GB), Whisper `base.en` (150 MB) and the text emotion
model (DistilRoBERTa, about 330 MB) into `~/.cache/huggingface`; the header shows "Loading voice
models…" for a couple of minutes (about 2.5 here). After that the models are ready in about 7 seconds.
With Claude connected, Type mode works as soon as the server is up (Claude reads the emotion). The small
text model is only the fallback for when a Claude call fails, or the only reader when there is no Claude
connection; a message sent before it has loaded gets a "still loading, try again" notice. The venv is
about 1.7 GB (PyTorch), so budget roughly 3.5 GB of disk.

Without a key or login the app still runs end to end using a small built-in reply engine (header pill:
*Offline replies*). For real replies there are two options:

- **API key:** put `ANTHROPIC_API_KEY` in `backend/.env`.
- **No API key (team / group Claude plan):** put `LLM_PROVIDER=cli` in `backend/.env`. Each reply then
  runs through the `claude` command-line tool (`claude -p`) using the account it is logged in with, so
  `claude` must be installed and logged in (run `claude` once in a terminal to check). Pick the model with
  `ANTHROPIC_MODEL` (for example `claude-sonnet-5-5`). This uses your plan's quota, and each call takes a few
  seconds, because it starts a process. See *Latency* below.

## Using it

- **Voice:** tap the mic (or press <kbd>Space</kbd>), speak, then tap again. With *Auto-stop* on it
  also stops after a pause. Tapping the mic while the agent is talking interrupts it.
- **Type:** just type. The client's emotion is detected from your words (the badge under your message
  shows it); you don't choose it. This is the quickest way to watch the
  policy work. The API's `emotion` field is optional: leave it out to detect, or send one to force it
  (the scripted paper example does this, because it replays the paper's own labels).
- **Paper example:** replays the 8 client turns of the paper's Figure 3. The agent should answer
  *sadness, neutral, surprise, surprise, anger, disgust, disgust, joy*, which is what the paper shows
  and what `tests/test_policy.py` asserts.
- **Emotion model** dropdown (top right): picks who reads the emotion in your words, so you can compare
  them on your own messages. Claude Haiku, DistilRoBERTa-base (the original local model), RoBERTa-large
  (same author, 92% vs 78% on `backend/eval`'s 40 messages), **RoBERTa-large ONNX int8** (the same model
  converted to ONNX with 8-bit weights: same 92%, about 14 ms instead of 36 ms; converted once on first
  pick and kept in `ONNX_CACHE_DIR`, no retraining involved) or DeBERTa-v3 zero-shot (90%, MIT licence,
  slower). A local model loads the first time you pick it (RoBERTa-large is a 1.4 GB download). Each
  message then says which model read it and how long it took, and the panel shows every emotion's score
  for the latest message. The list lives in `backend/app/text_models.py`.
- **Voice emotion model** dropdown (below it): picks who listens to *how* you sound on spoken turns.
  emotion2vec+ base (the default, loaded at start-up), emotion2vec+ large, **SenseVoice-Small** or
  WavLM-large (trained on MSP-Podcast). Each loads the first time you pick it (0.9 to 2.4 GB download).
  The panel shows every emotion's score the voice heard on the last spoken turn, and the final emotion
  after blending with the words. SenseVoice is always asked to name an emotion (its own "unknown" is left
  out), the setting that held up best on phone audio. The list lives in `backend/app/voice_models.py`.
- **Tough mode** switch: turns the HMM policy off so you can compare against WSLS alone.
- **Right-hand side:** which policy decided this turn, the client's last five emotions, the HMM's
  score for every option, and the client-vs-agent emotion timeline (hover it, or open *Table view*).
- URL options: `?demo=1` (autoplay the example, silently), `&turns=5` (stop after N turns),
  `&theme=dark|light`.

![dark theme, tough mode](docs/screenshot-dark-tough-mode.png)

## How an emotion becomes a voice

**What the free engine can and cannot do.** The Edge speech service behind edge-tts accepts one rate,
pitch and volume per request. It *rejects* Azure's emotion styles (`mstts:express-as`), and also
`<break>`, `<emphasis>` and pitch contours (each returns "no audio"; tested with edge-tts 7.3.1). So
there is no "sad voice" to switch on. The emotion has to come from *how the reply is delivered*.

A real caller's delivery moves within a sentence, so the reply is not spoken with one flat setting:

1. The reply is split into phrases: sentences, and long sentences at commas.
2. Each phrase gets its own rate / pitch following the emotion's contour (below), and every question
   lifts a little in any mood.
3. Loudness is applied to the audio itself (the service's volume setting moved anger vs sadness by only
   about 1 dB): each phrase is levelled, then the emotion's volume becomes real gain.
4. The phrases are joined with pauses of our own (longer for sadness and disgust, shorter for anger) into
   one WAV. Code: `backend/app/tts.py`.

| Emotion | Base delivery (rate · pitch · volume) | Contour across the reply |
|---|---|---|
| Joy | +8% · +6 Hz · +5% | brighter at the start, lifts on `!` and `?` |
| Sadness | −14% · −6 Hz · −8% | each phrase lower, slower and quieter; long pauses; trails off |
| Anger (firm) | +6% · −3 Hz · +12% | louder, short phrases clipped and a touch faster, firm drop at the end |
| Fear | +6% · +4 Hz · −4% | uneven pitch, quicker and quieter as it goes |
| Surprise | +10% · +10 Hz · +5% | starts high and quick, then settles |
| Disgust | −8% · −8 Hz · 0 | drags and drops, slow pauses |
| Neutral | 0 · 0 · 0 | flat (only questions lift) |

Measured on the live service for one three-sentence reply: anger −17.5 dB vs sadness −24.7 dB (it was
about 1.6 dB before), sadness takes 9.8 s vs 7.1 s for surprise, and sadness falls from 191 Hz to
180 Hz across the reply. **These are measurements, not a listening test.** The result is still the same
neural voice with moving pitch, pace and volume, so it will not sound like a person who is truly crying
or shouting; that needs an expressive TTS model or a cloud voice with emotion styles. All the numbers
are at the top of `tts.py` to tune by ear.

The words change too: the restyle prompt gives each emotion a tone (e.g. anger = "firm, measured
frustration… calm and professional") and forbids insults, threats and shaming. The base numbers go
to the browser's own speech synthesis if edge-tts is unreachable.

## Choices I made where the paper is silent

These are the places a reader of the paper would otherwise assume something. Each is labelled
`ASSUMPTION` in `backend/app/policy.py`.

1. **Voice and text.** The paper classifies text. For spoken turns you asked for emotion2vec+, which
   classifies speech, so the transcript is used for the reply and the *voice* for the emotion.
   emotion2vec+'s 9 labels are mapped onto the paper's 7 (`other` and `<unk>` are dropped). For typed
   turns the *text* is classified, and the paper's own RoBERTa is not published. I first used an
   off-the-shelf DistilRoBERTa (`j-hartmann/emotion-english-distilroberta-base`, whose labels already are
   the paper's 7), and real use showed it was not good enough: it read "i how are you?" as surprise 90%
   and angry complaints as surprise or disgust. On 40 realistic helpline messages (`backend/eval`) it was
   right 78% of the time; **Claude Haiku, asked for one of the 7 labels, was right about 95%** (92-98% over
   five runs) and always made the right negative/not-negative call (the local model: 95%). So Claude reads
   typed text and the words of spoken turns, and the local model is only the fallback. Caveats: the
   test set is small, I wrote its labels myself, and Claude gives one label with no probability (so
   the UI shows no percentage for it). The cost is one more Claude call per message, about 2.6 s.
   Set `TEXT_EMOTION_ENGINE=local` to go back to the local model only.
2. **The bias weights w(e) are not published.** I used anger 3.5, disgust 3.0, sadness 1.0, surprise 1.0,
   neutral 1.0, fear 0.6, joy 0.5, chosen so the policy reproduces the paper's own Figure 3 (the one
   published result to anchor on). They are my numbers, not the authors'. With no bias at all the HMM
   just mirrors the client (there is a test showing this).
3. **Ties in the payoff table** (e.g. anger → surprise *or* neutral, both score 2) go to the first in
   the paper's column order, which matches every WSLS turn in Figure 3. One exception of mine: a
   *negative* client emotion never gets joy out of a tie. The disgust row ties joy, disgust and neutral,
   and plain column order sent a disgusted customer a cheerful reply; it now gets disgust (the pairing
   Figure 3 shows for turn 6). No Figure 3 WSLS turn involves that tie.
4. **The HMM needs a full 5-turn window.** Figure 3 shows turn 4 still on WSLS even though four
   negatives have already occurred; the HMM first appears at turn 5.
5. **Two rows sum to 1.05** in the paper's Tables 2 and 3 (Surprise, Disgust). Rows are renormalised.
6. **Online learning is not implemented.** The paper says the matrices are updated by maximum
   likelihood; no procedure is given, so the published starting values stay fixed.
7. **Claude instead of GPT-4o** for the reply. The default is `claude-opus-5-5` at low effort.

## Things worth knowing

- **Confidence is not calibrated.** emotion2vec+ returns very peaked scores (≈0 or ≈1), so "100%"
  means "the model is sure", not "it is right". It was trained mostly on acted speech, in English and
  Chinese, and judges one utterance with no context, so sarcasm and flat delivery fool it. macOS `say`
  reads as neutral; the model's own sample clip reads as anger.
- **Voice and words are combined.** Because emotion2vec+ hears *delivery*, a calm voice saying "I'm sick of
  getting ripped off!" comes back as `neutral` at ~100% (0 of the 8 calmly spoken Figure 3 lines were
  recognised). So for spoken turns the words are also run through the text model and the two readings are
  blended (`emotions.fuse`): when the voice sounds neutral the words decide, when it sounds emotional it
  leads. On those 8 lines this takes agreement with the paper's labels from 0/8 to 4/8, which equals the
  text model alone, because that clip has no vocal emotion to add. The weights are my judgement, not
  tuned on real emotional speech. The UI shows both readings ("voice sounded neutral · words read as
  anger") and the log records them. Turn it off with `EMOTION_FUSION=0`.
- **Phone audio is harder for the voice models.** On 600 acted clips (CREMA-D) played through a simulated
  US phone line (8 kHz, 300-3400 Hz, G.711), emotion2vec+ base fell from 88% to 39% (it mostly answers
  neutral, so the words decide), while SenseVoice-Small held up best (55% to 52%, and caught 86% of the
  negative clips) but hears fear and disgust as sadness. Most of the loss comes from the drop to 8 kHz.
  These are acted clips, not real calls; see *Benchmarks on real calls* below.
- **A quirk the paper has too.** In Figure 3's last tough-mode turn the client is surprised and
  hopeful ("you mean my credit can bounce back?") and the agent answers with disgust, because the
  HMM is still active. This app reproduces it faithfully. A real system would want a de-escalation rule.
- **Latency.** Two LLM calls plus synthesis is a few seconds on Opus. For snappier voice set
  `ANTHROPIC_MODEL=claude-haiku-5-5` and/or `RESPONSE_MODE=single`. Through the CLI (`LLM_PROVIDER=cli`) a
  call costs about 3 s of process startup plus the model's writing time, so a two-stage turn on Sonnet
  measured roughly 7 s; `RESPONSE_MODE=single` roughly halves it (and then there is no separate original
  to show under "See the original"). Reading the emotion with Claude adds one more call to every typed
  or spoken turn (about 2.6 s with Haiku), so a typed turn takes about 6 s in single mode.
- **How the CLI is invoked.** `claude -p` with no built-in tools, no MCP servers, no slash commands, no
  hooks, no session saved to disk, and a neutral working directory. Without that it loads your whole
  setup (about 80k tokens of plugins and connectors) on every call.
- **Refusal fallback.** Claude calls opt into the server-side refusal fallback (beta). If the API
  rejects the parameter the app retries without it; set `ANTHROPIC_FALLBACKS=0` to disable it.
- **Privacy.** Audio never leaves your machine (Whisper, the voice emotion models and the local text emotion models all run locally). The transcript goes
  to Anthropic if you set a key or use the CLI. The reply text goes to Microsoft for speech unless you set
  `TTS_ENGINE=browser`.
- **Research demo only.** Debt-collection rules in most places restrict tone and conduct. Do not point this
  at real debtors.

## Configuration

Everything is optional; see `backend/.env.example`.

| Variable | Default | |
|---|---|---|
| `ANTHROPIC_API_KEY` | – | no key → offline reply engine (unless `LLM_PROVIDER=cli`) |
| `LLM_PROVIDER` | `auto` | `auto` \| `anthropic` \| `cli` (use the logged-in `claude` CLI, no key) \| `template` |
| `CLAUDE_CLI_PATH` | `claude` | only for `LLM_PROVIDER=cli`, if `claude` is not on the PATH |
| `ANTHROPIC_MODEL` / `ANTHROPIC_EFFORT` | `claude-opus-5-5` / `low` | also the model the CLI is asked for |
| `RESPONSE_MODE` | `two_stage` | `single` = one call, faster |
| `TEXT_EMOTION_ENGINE` | `auto` | who reads the emotion of typed text and of the words in spoken turns: `llm` (Claude), `local`, or `auto` (Claude when replies use Claude, else local) |
| `TEXT_EMOTION_LLM_MODEL` / `TEXT_EMOTION_LLM_TIMEOUT_S` | `claude-haiku-5-5` / `15` | the Claude model for that, and how long to wait before using the local model for that message |
| `TEXT_EMOTION_MODEL` | `j-hartmann/emotion-english-distilroberta-base` | the local fallback reader; any HuggingFace text classifier that outputs the 7 labels (anger, disgust, fear, joy, neutral, sadness, surprise) works |
| `EMOTION_FUSION` | `1` | spoken turns: blend the voice reading with the words' reading; `0` = voice only |
| `ONNX_CACHE_DIR` | `~/.cache/eq-negotiator/onnx` | where the ONNX int8 text model is kept after its one-time conversion (about 360 MB) |
| `ONNX_THREADS` | `1` | CPU threads per message for the ONNX int8 model (1 is closest to a busy server; 4 was ~9 ms on a laptop) |
| `EMOTION2VEC_MODEL` | `emotion2vec/emotion2vec_plus_base` | the voice model loaded at start-up and used when none is picked; `…_large` is the bigger, slower variant |
| `WHISPER_MODEL` / `WHISPER_LANGUAGE` | `base.en` / `en` | multilingual model + empty language = auto-detect |
| `TTS_ENGINE` / `TTS_VOICE` | `edge` / `en-IN-NeerjaNeural` | `browser` = fully local speech |

## API

| | |
|---|---|
| `GET /api/health` | model, LLM and TTS status; `text_models` and `voice_models` list the pickable emotion readers and their status |
| `POST /api/turn/audio` | multipart: `audio` (16-bit WAV), `session_id`, `hmm_enabled`, optional `text_model`, optional `voice_model` (a key from `voice_models`) → transcript, emotion, policy decision, reply |
| `POST /api/turn/text` | JSON: `session_id`, `text`, `emotion`, `hmm_enabled`, optional `text_model` (a key from `text_models`) → same shape |
| `POST /api/text-models/{key}/load` | start loading a text emotion model; returns its status |
| `POST /api/voice-models/{key}/load` | start loading a voice emotion model; returns its status |
| `POST /api/tts` | JSON: `text`, `emotion` → `audio/mpeg` |

Errors are `{"detail": {"code", "message"}}`, e.g. `no_speech` (422), `models_loading` (503).

## Tests

```bash
cd backend && .venv/bin/python -m pytest      # 199 tests, ~2 s, no network or models needed
cd backend && PYTHONPATH=. .venv/bin/python eval/text_emotion_eval.py   # emotion readers on 40 labelled messages (needs the models and Claude)
```

They pin the policy to the paper's Figure 3 trace, the table values and the trigger rule; check the API
contract; and run the Claude code paths against a fake client and a fake `claude` subprocess (draft →
restyle, fallback retry, refusal, bad-key / not-logged-in / timeout degradation). The real models, edge-tts and the browser UI were exercised by hand.

## Benchmarks on real calls

- **Text models:** `angry_calls_emotion_test.xlsx`. 309 real caller lines from US debt-collection calls
  (names masked), one tab per emotion, labelled by reading each line; the 4 local text models and Claude
  Haiku side by side, with accuracy, tough-mode catch rate and time per line.
- **Voice models:** `backend/eval/voice_call_bench/` cuts the same 309 lines out of the call recordings
  and runs every voice model on them, alone and blended with the words, on a VM inside the US production
  environment (the recordings stay there). The result will be `voice_call_emotion_test.xlsx`, laid out like
  the text one. It has not been run yet: it is waiting on SSH access to the VM. Steps are in that folder's
  README. Note the labels come from the words, so it measures how often the voice agrees with them.
- Neither workbook, nor `backend/eval/voice_call_bench/data/`, should be committed: they hold real caller text.

## Layout

```
backend/app/   config · emotions (7-class space, voice model mappings) · policy (the paper)
               recognition (Whisper + voice and text emotion readers) · text_models / voice_models (the UI's pickers)
               agent (Claude API / claude CLI / offline) · tts · session · main (FastAPI)
backend/eval/  text_emotion_eval (40 messages) · voice_call_bench (real-call voice benchmark, VM scripts)
backend/tests/ policy, API, agent, text and voice model pickers
frontend/src/  App · components/ (Conversation, Composer, TextModelPanel, VoiceModelPanel, PolicyPanel, Timeline, …) · hooks/useRecorder
               lib/ (api, wav 16 kHz encoder, speech, demo script)
```
