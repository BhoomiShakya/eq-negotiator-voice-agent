"""The Claude path, exercised against a fake client (no key, no network).

These pin the behaviour that cannot be seen without an API key: draft -> restyle in the chosen
tone, the optional refusal-fallback beta, and graceful degradation to the offline engine.
"""
import asyncio
import dataclasses
from types import SimpleNamespace

import anthropic
import httpx2

from app import agent as agent_mod
from app.agent import AnthropicAgent, TemplateAgent, generate_reply
from app.config import settings

FALLBACK_BETA = "server-side-fallback-2026-07-01"


def run(coro):
    return asyncio.run(coro)


def text_response(text, stop="end_turn"):
    # real responses also carry (empty) thinking blocks; the agent must skip them
    return SimpleNamespace(
        stop_reason=stop,
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
    )


class FakeMessages:
    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.handler(kwargs)


def make_agent(handler, **overrides):
    agent = AnthropicAgent(dataclasses.replace(settings, **overrides))
    plain, beta = FakeMessages(handler), FakeMessages(handler)
    agent._client = SimpleNamespace(messages=plain, beta=SimpleNamespace(messages=beta))
    return agent, plain, beta


def drafting_or_restyling(kwargs):
    return text_response("STYLED" if "You rewrite" in kwargs["system"] else "DRAFT")


def api_error(cls, status):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls("boom", response=httpx2.Response(status, request=request), body=None)


def test_two_stage_drafts_then_restyles_in_the_chosen_tone():
    agent, plain, beta = make_agent(drafting_or_restyling, anthropic_fallbacks=True)
    reply = run(agent.reply([], "What are the fees?", "anger", "two_stage"))

    assert (reply.draft, reply.styled) == ("DRAFT", "STYLED")
    assert len(beta.calls) == 2 and not plain.calls
    first, second = beta.calls
    assert first["betas"] == [FALLBACK_BETA] and first["fallbacks"] == "default"
    assert first["model"] == settings.anthropic_model
    assert agent_mod.TONE_GUIDE["anger"] in second["system"]
    assert "Original reply: DRAFT" in second["messages"][0]["content"]


def test_neutral_needs_no_restyle():
    agent, _, beta = make_agent(drafting_or_restyling)
    reply = run(agent.reply([], "hello", "neutral", "two_stage"))
    assert len(beta.calls) == 1 and reply.styled == reply.draft == "DRAFT"


def test_single_mode_is_one_call_with_the_tone_in_the_prompt():
    agent, _, beta = make_agent(lambda kw: text_response("ONE SHOT"))
    reply = run(agent.reply([], "hello", "sadness", "single"))
    assert len(beta.calls) == 1 and reply.styled == "ONE SHOT"
    assert agent_mod.TONE_GUIDE["sadness"] in beta.calls[0]["system"]


def test_fallbacks_can_be_switched_off():
    agent, plain, beta = make_agent(drafting_or_restyling, anthropic_fallbacks=False)
    run(agent.reply([], "hello", "neutral", "two_stage"))
    assert len(plain.calls) == 1 and not beta.calls
    assert "betas" not in plain.calls[0] and "fallbacks" not in plain.calls[0]


def test_effort_is_sent_in_output_config_and_can_be_omitted():
    agent, _, beta = make_agent(drafting_or_restyling, anthropic_effort="low")
    run(agent.reply([], "hello", "neutral", "two_stage"))
    assert beta.calls[0]["output_config"] == {"effort": "low"}

    agent, _, beta = make_agent(drafting_or_restyling, anthropic_effort="")
    run(agent.reply([], "hello", "neutral", "two_stage"))
    assert "output_config" not in beta.calls[0]


def test_conversation_history_precedes_the_new_message():
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    agent, _, beta = make_agent(drafting_or_restyling)
    run(agent.reply(history, "next question", "neutral", "single"))
    assert beta.calls[0]["messages"] == [*history, {"role": "user", "content": "next question"}]


def test_a_rejected_fallbacks_parameter_is_retried_without_it():
    def handler(kwargs):
        if "fallbacks" in kwargs:
            raise api_error(anthropic.BadRequestError, 400)
        return text_response("DRAFT")

    agent, plain, _ = make_agent(handler, anthropic_fallbacks=True)
    reply = run(agent.reply([], "hello", "neutral", "two_stage"))
    assert reply.draft == "DRAFT"
    assert agent._fallbacks is False and len(plain.calls) == 1


def test_a_refusal_degrades_to_the_offline_engine_with_a_warning():
    agent, _, _ = make_agent(lambda kw: text_response("", stop="refusal"))
    reply = run(generate_reply(agent, TemplateAgent(), [], "What are the fees?", "anger", "two_stage"))
    assert reply.provider == "template" and reply.styled
    assert "declined" in reply.warning


def test_a_bad_api_key_degrades_with_a_clear_warning():
    def handler(kwargs):
        raise api_error(anthropic.AuthenticationError, 401)

    agent, _, _ = make_agent(handler)
    reply = run(generate_reply(agent, TemplateAgent(), [], "hello", "joy", "two_stage"))
    assert reply.provider == "template" and "API key" in reply.warning


def test_markdown_is_stripped_before_it_reaches_the_speaker():
    agent, _, _ = make_agent(lambda kw: text_response('**Sure** - "we can help" #1'))
    reply = run(agent.reply([], "hello", "neutral", "single"))
    assert "*" not in reply.styled and "#" not in reply.styled
