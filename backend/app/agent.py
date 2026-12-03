"""Paper Step 3: write the reply, then restyle it into the emotion the policy chose.

Three engines share one interface:

* AnthropicAgent - Claude drafts a neutral answer, then rewrites it in the chosen emotion
  (the paper's "emotion prompting"). Set RESPONSE_MODE=single to do both in one call.
  Needs an ANTHROPIC_API_KEY.
* ClaudeCLIAgent - the same two-stage logic, but each call goes through the `claude` command-line
  tool (`claude -p`) using whatever account you are logged in with. For people on a team/group
  plan who have no API key. Set LLM_PROVIDER=cli.
* TemplateAgent  - a small offline engine (keyword answers + emotional openers/closers) so the
  whole pipeline runs end to end with no key and no login.

`generate_reply` never raises: if the LLM fails it falls back to the offline engine and says so
in `Reply.warning`, which the UI shows.
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import os
import re
import tempfile
from dataclasses import dataclass
from typing import Protocol

import anthropic

from .config import Settings

log = logging.getLogger("eq.agent")

# How each emotion should *sound* in writing. Anger and disgust are deliberately "measured":
# the paper wants firm, controlled displeasure, not abuse.
TONE_GUIDE: dict[str, str] = {
    "joy": "warm, upbeat and encouraging",
    "sadness": "gentle, sympathetic and soft-spoken, acknowledging how hard this is",
    "anger": "firm, measured frustration - clearly displeased with the situation or the behaviour, yet calm and professional",
    "fear": "worried and cautious, stressing the risk and the urgency without panic",
    "surprise": "pleasantly surprised, curious and engaged, reacting to what was just said",
    "disgust": "disapproving and stern about an unfair situation or unproductive behaviour, controlled and professional",
    "neutral": "calm, even and professional",
}

DRAFT_SYSTEM = """You are the voice of a debt-settlement helpline run by a lender. You are talking with a client who is struggling financially.

How to reply:
- Answer the client's latest message directly, accurately and practically.
- Keep it short: one or two short sentences, about 30 words at most. Your words are read aloud, so write for the ear.
- Make it a conversation. Where it fits, end with one short, easy question that invites the client to answer in a few words. Ask only one question, and never give a list of options or several suggestions at once.
- Do not repeat back everything the client just said, and do not open with the same phrase every turn.
- If the client hints at hurting themselves, put their safety first: one caring sentence and a mention of a local crisis line. Otherwise do not mention crisis lines.
- Stay general. Never invent balances, fees, interest rates, deadlines or legal claims. Point to the next sensible step.
- Plain text only: no markdown, lists, emojis or stage directions."""

RESTYLE_SYSTEM = """You rewrite a debt-helpline agent's reply so that its emotional tone is: {tone}.

Rules:
- Keep every fact, recommendation and caveat of the original. Do not add new facts.
- Keep about the same length or shorter (one or two short sentences, about 30 words at most). Keep a closing short question if the original has one. It will be read aloud.
- Show the emotion through word choice and rhythm. Do not name the emotion, and add no emojis, markdown or stage directions.
- Never insult, threaten, shame or shout at the client. Firm or displeased is fine; abusive or intimidating is not.
Reply with the rewritten text only."""

SINGLE_ADDENDUM = """

Tone: deliver the reply in a {tone} voice. Show it through word choice and rhythm without naming the emotion. Firm or displeased is fine; never insult, threaten or shame the client. Stay within the length limit above: one or two short sentences."""

EMOTION_SYSTEM = """You label the emotion a customer expresses in one message to a debt-settlement or customer-service helpline.
Choose exactly one of: joy, sadness, anger, fear, surprise, disgust, neutral.
- joy: happy, excited, relieved, grateful, proud
- sadness: hopeless, ashamed, discouraged, grieving
- anger: irritated, frustrated, insulted, hostile, demanding
- fear: anxious, worried, scared, panicking
- surprise: astonished or taken aback, including pleasantly
- disgust: revulsion or contempt at something unfair, shameful or predatory
- neutral: no clear emotion - a greeting, a plain question or a plain statement of fact
A question is neutral unless the wording itself carries emotion. Judge the feeling expressed, not the topic.
Reply with the single lowercase label and nothing else."""

_MARKDOWN = re.compile(r"[*_`#>]+")


def clean(text: str) -> str:
    text = _MARKDOWN.sub("", text).strip().strip('"“”').strip()
    return re.sub(r"\s+", " ", text)


class LLMRefusal(RuntimeError):
    """The model declined to answer (stop_reason == 'refusal')."""


class CLIError(RuntimeError):
    """The `claude` command-line tool could not produce a reply (not installed, not logged in, timed out...)."""


@dataclass
class Reply:
    draft: str
    styled: str
    provider: str
    warning: str | None = None


class Agent(Protocol):
    name: str

    async def reply(self, history: list[dict], user_text: str, emotion: str, mode: str) -> Reply: ...


# ---------------------------------------------------------------------------------------
# Offline engine
# ---------------------------------------------------------------------------------------
_KNOWLEDGE: list[tuple[tuple[str, ...], str]] = [
    (("bankrupt",), "Bankruptcy can clear many debts but it stays on your credit report for years, while a negotiated settlement usually does less long-term damage. It is worth comparing both with a licensed advisor."),
    (("grant", "funding", "benefit", "eligib"), "A settled debt can appear in your credit history, and some funding programs look at that, so check the rules of any grant you rely on before you agree to anything."),
    (("fee", "ripped", "charge", "hidden", "cost"), "Settlement programs often charge setup and monthly fees, or a percentage of the debt settled, so always ask for the full fee schedule in writing before you sign."),
    (("collection", "collector"), "A debt that has gone to collections can usually still be settled. Get any agreement documented in writing and keep proof of every payment."),
    (("medical", "hospital", "doctor"), "Medical debt is often negotiable and providers frequently accept a reduced payment, so ask for an itemized bill and request a discount."),
    (("rebuild", "bounce", "habit", "stability", "fresh start", "score", "new chapter"), "You can rebuild your credit by paying on time, keeping your credit usage low and avoiding new debt. Checking your report regularly helps you catch errors early."),
    (("can't pay", "cannot pay", "can't even", "manage the payment", "hopeless", "afford", "payment"), "If you cannot keep up with an agreed plan, contact your creditor right away. They can often adjust the terms or set up a hardship arrangement."),
    (("settle", "settlement", "worth"), "Settlement can be worth it if you cannot realistically repay in full, but it can affect your credit score. Compare the total cost with your other options before deciding."),
]
_FALLBACK_ANSWER = "I can help with that. Tell me a little more about your situation and we can look at your options together."

_OPENERS: dict[str, tuple[str, str]] = {
    "joy": ("Good to hear from you! ", " We will get this sorted together."),
    "sadness": ("I am really sorry you are going through this. ", " Take it one step at a time. I am here with you."),
    "anger": ("Let us be straight about this. The situation is frustrating and it needs attention. ", " Let us deal with it properly and not put it off."),
    "fear": ("I understand the worry, and there is real risk here, so let us be careful. ", " Acting early will help."),
    "surprise": ("Oh, that is interesting! ", " That could change things."),
    "disgust": ("Honestly, that is an unfair way to treat anyone. ", " Let us stick to what is workable."),
    "neutral": ("", ""),
}


class TemplateAgent:
    name = "template"

    def answer(self, user_text: str) -> str:
        lowered = user_text.lower()
        for keywords, answer in _KNOWLEDGE:
            if any(k in lowered for k in keywords):
                return answer
        return _FALLBACK_ANSWER

    def style(self, draft: str, emotion: str) -> str:
        opener, closer = _OPENERS.get(emotion, _OPENERS["neutral"])
        return f"{opener}{draft}{closer}".strip()

    async def reply(self, history: list[dict], user_text: str, emotion: str, mode: str) -> Reply:
        draft = self.answer(user_text)
        return Reply(draft, self.style(draft, emotion), self.name)


# ---------------------------------------------------------------------------------------
# Claude engine
# ---------------------------------------------------------------------------------------
class _ClaudeAgent:
    """The paper's Step 3 (draft, then restyle). Subclasses only say how to make one LLM call."""

    name: str

    async def _complete(self, system: str, messages: list[dict]) -> str:
        raise NotImplementedError

    async def classify_emotion(self, text: str) -> str:
        """The emotion in `text` as the single word the model answers with (parsed by emotions.from_llm_label)."""
        return await self._complete(EMOTION_SYSTEM, [{"role": "user", "content": text}])

    async def reply(self, history: list[dict], user_text: str, emotion: str, mode: str) -> Reply:
        convo = [*history[-10:], {"role": "user", "content": user_text}]
        tone = TONE_GUIDE.get(emotion, TONE_GUIDE["neutral"])

        if mode == "single":
            text = await self._complete(DRAFT_SYSTEM + SINGLE_ADDENDUM.format(tone=tone), convo)
            return Reply(text, text, self.name)

        draft = await self._complete(DRAFT_SYSTEM, convo)
        if emotion == "neutral":
            return Reply(draft, draft, self.name)
        styled = await self._complete(
            RESTYLE_SYSTEM.format(tone=tone),
            [{"role": "user", "content": f"Client said: {user_text}\n\nOriginal reply: {draft}"}],
        )
        return Reply(draft, styled, self.name)


class AnthropicAgent(_ClaudeAgent):
    def __init__(self, settings: Settings) -> None:
        self._s = settings
        self._fallbacks = settings.anthropic_fallbacks
        self._client = anthropic.AsyncAnthropic(timeout=settings.llm_timeout_s, max_retries=2)
        self.name = f"anthropic:{settings.anthropic_model}"

    async def _complete(self, system: str, messages: list[dict]) -> str:
        kwargs: dict = {
            "model": self._s.anthropic_model,
            "max_tokens": self._s.anthropic_max_tokens,
            "system": system,
            "messages": messages,
        }
        if self._s.anthropic_effort:
            kwargs["output_config"] = {"effort": self._s.anthropic_effort}

        try:
            response = await self._create(self._fallbacks, kwargs)
        except anthropic.BadRequestError as exc:
            if not self._fallbacks:
                raise
            # The server-side refusal-fallback beta is optional; if this account/model rejects it,
            # keep working without it (and remember, so we do not pay the failed round-trip again).
            log.warning("fallbacks parameter rejected (%s); retrying without it", exc)
            self._fallbacks = False
            response = await self._create(False, kwargs)

        if response.stop_reason == "refusal":
            raise LLMRefusal("the model declined to answer")
        text = clean("".join(block.text for block in response.content if block.type == "text"))
        if not text:
            raise RuntimeError("the model returned no text")
        return text

    async def _create(self, with_fallbacks: bool, kwargs: dict):
        if with_fallbacks:
            return await self._client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
            )
        return await self._client.messages.create(**kwargs)


# ---------------------------------------------------------------------------------------
# Claude CLI engine - no API key, uses the account `claude` is logged in with
# ---------------------------------------------------------------------------------------
def render_prompt(messages: list[dict]) -> str:
    """`claude -p` takes one prompt, not a message list, so flatten the conversation into text."""
    if len(messages) == 1:
        return messages[0]["content"]
    labels = {"user": "Client", "assistant": "Agent"}
    lines = [f"{labels.get(m['role'], m['role'])}: {m['content']}" for m in messages]
    return (
        "Conversation so far (the last line is the client's latest message):\n\n"
        + "\n".join(lines)
        + "\n\nWrite the agent's next reply only, with no speaker label."
    )


class ClaudeCLIAgent(_ClaudeAgent):
    """Each LLM call is one `claude -p` subprocess: prompt on stdin, JSON result on stdout.

    The flags keep a call cheap and side-effect free: no built-in tools (it can only write text),
    no MCP servers / slash commands (they otherwise add ~80k tokens of context per call), nothing
    saved to disk, and a neutral working directory so no project CLAUDE.md is picked up.
    """

    def __init__(self, settings: Settings) -> None:
        self._s = settings
        self.name = f"claude-cli:{settings.anthropic_model}"

    def _argv(self, system: str) -> list[str]:
        argv = [
            self._s.claude_cli_path, "-p",
            "--model", self._s.anthropic_model,
            "--output-format", "json",
            "--tools", "",
            "--strict-mcp-config",
            "--disable-slash-commands",
            "--settings", '{"disableAllHooks": true}',  # your plugins' session hooks would add ~1 s per call
            "--no-session-persistence",
            "--system-prompt", system,
        ]
        if self._s.anthropic_effort:
            argv += ["--effort", self._s.anthropic_effort]
        return argv

    async def _complete(self, system: str, messages: list[dict]) -> str:
        # An empty ANTHROPIC_API_KEY (e.g. a blank line in .env) must not mask the CLI's own login.
        env = {k: v for k, v in os.environ.items() if not (k == "ANTHROPIC_API_KEY" and not v)}
        try:
            proc = await asyncio.create_subprocess_exec(
                *self._argv(system),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=tempfile.gettempdir(),
                env=env,
            )
        except FileNotFoundError as exc:
            raise CLIError(
                f"'{self._s.claude_cli_path}' was not found - install Claude Code or set CLAUDE_CLI_PATH"
            ) from exc

        try:
            out, err = await asyncio.wait_for(
                proc.communicate(render_prompt(messages).encode("utf-8")), timeout=self._s.llm_timeout_s
            )
        except asyncio.TimeoutError:
            raise CLIError(f"timed out after {self._s.llm_timeout_s:g}s") from None
        finally:
            if proc.returncode is None:  # timed out or the request was cancelled
                proc.kill()
                await proc.wait()

        raw = out.decode("utf-8", "replace").strip()
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            detail = (err.decode("utf-8", "replace").strip() or raw)[:200]
            raise CLIError(f"unreadable output (exit {proc.returncode}): {detail}") from None

        if data.get("is_error") or proc.returncode != 0:
            raise CLIError(str(data.get("result") or err.decode("utf-8", "replace").strip() or "failed")[:200])
        if data.get("stop_reason") == "refusal":
            raise LLMRefusal("the model declined to answer")
        text = clean(str(data.get("result") or ""))
        if not text:
            raise RuntimeError("the model returned no text")
        return text


def build_agent(settings: Settings) -> Agent:
    provider = settings.llm_provider.lower()
    has_credentials = bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))
    if provider == "cli":
        return ClaudeCLIAgent(settings)
    if provider == "anthropic" or (provider == "auto" and has_credentials):
        return AnthropicAgent(settings)
    return TemplateAgent()


def build_emotion_classifier(settings: Settings, reply_agent: Agent) -> _ClaudeAgent | None:
    """The Claude client that reads emotion in text, or None to use only the local model.

    It talks to Claude the same way the replies do (the claude CLI or the API) but with a small, quick
    model and a short timeout, so a slow call cannot hold up a turn for long.
    """
    engine = settings.text_emotion_engine.lower()
    if engine == "local" or not isinstance(reply_agent, _ClaudeAgent):
        if engine == "llm" and not isinstance(reply_agent, _ClaudeAgent):
            log.warning("TEXT_EMOTION_ENGINE=llm but there is no Claude connection (see LLM_PROVIDER); using the local model")
        return None
    config = dataclasses.replace(
        settings,
        anthropic_model=settings.text_emotion_llm_model,
        llm_timeout_s=settings.text_emotion_llm_timeout_s,
        # a one-word answer needs no extra thinking; the CLI is told so, the API call is left at its default
        anthropic_effort="low" if isinstance(reply_agent, ClaudeCLIAgent) else "",
    )
    return type(reply_agent)(config)


def _explain(exc: Exception) -> str:
    """One human-readable line per failure type (most specific first)."""
    if isinstance(exc, LLMRefusal):
        return "Claude declined to answer this one"
    if isinstance(exc, CLIError):
        return f"the claude CLI failed ({exc})"
    if isinstance(exc, anthropic.AuthenticationError):
        return "Anthropic rejected the API key"
    if isinstance(exc, anthropic.RateLimitError):
        return "Anthropic rate limit hit"
    if isinstance(exc, anthropic.APITimeoutError):
        return "Claude took too long to answer"
    if isinstance(exc, anthropic.APIConnectionError):
        return "could not reach the Anthropic API"
    if isinstance(exc, anthropic.APIStatusError):
        return f"Anthropic API error {exc.status_code}"
    return f"{type(exc).__name__}: {exc}"


async def generate_reply(
    agent: Agent,
    fallback: TemplateAgent,
    history: list[dict],
    user_text: str,
    emotion: str,
    mode: str,
) -> Reply:
    try:
        return await agent.reply(history, user_text, emotion, mode)
    except Exception as exc:  # any engine failure degrades to the offline engine, visibly
        if isinstance(agent, TemplateAgent):
            raise
        warning = f"Using offline replies: {_explain(exc)}."
        log.warning("%s (%s)", warning, exc)
        reply = await fallback.reply(history, user_text, emotion, mode)
        reply.warning = warning
        return reply
