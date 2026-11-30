"""The `claude -p` path, exercised against a fake subprocess (no login, no network).

Pins how a turn is turned into a command line and a prompt, how the JSON result is read back,
and that every way the CLI can fail degrades to the offline engine with a readable warning.
"""
import asyncio
import dataclasses
import json
import os

import pytest

from app import agent as agent_mod
from app.agent import ClaudeCLIAgent, TemplateAgent, build_agent, generate_reply, render_prompt
from app.config import settings


def run(coro):
    return asyncio.run(coro)


def cli_json(result="OK", **extra):
    return json.dumps({"type": "result", "is_error": False, "stop_reason": "end_turn", "result": result, **extra}).encode()


class FakeProc:
    def __init__(self, stdout=b"", stderr=b"", code=0, hang=False):
        self._stdout, self._stderr, self._code, self._hang = stdout, stderr, code, hang
        self.returncode = None
        self.stdin_text = None
        self.killed = False

    async def communicate(self, input=None):
        self.stdin_text = input.decode()
        if self._hang:
            await asyncio.sleep(30)
        self.returncode = self._code
        return self._stdout, self._stderr

    def kill(self):
        self.killed = True
        self.returncode = -9

    async def wait(self):
        return self.returncode


class FakeSpawner:
    """Stands in for asyncio.create_subprocess_exec; `handler(argv)` returns the FakeProc."""

    def __init__(self, handler):
        self.handler = handler
        self.calls = []  # (argv, kwargs, proc)

    async def __call__(self, *argv, **kwargs):
        proc = self.handler(list(argv))
        self.calls.append((list(argv), kwargs, proc))
        return proc


def make_agent(monkeypatch, handler, **overrides):
    spawner = FakeSpawner(handler)
    monkeypatch.setattr(agent_mod.asyncio, "create_subprocess_exec", spawner)
    cfg = dataclasses.replace(settings, llm_provider="cli", **overrides)
    return ClaudeCLIAgent(cfg), spawner


def system_of(argv):
    return argv[argv.index("--system-prompt") + 1]


def drafting_or_restyling(argv):
    return FakeProc(cli_json("STYLED" if "You rewrite" in system_of(argv) else "DRAFT"))


def test_two_stage_drafts_then_restyles_through_the_cli(monkeypatch):
    agent, spawner = make_agent(monkeypatch, drafting_or_restyling)
    reply = run(agent.reply([], "What are the fees?", "anger", "two_stage"))

    assert (reply.draft, reply.styled) == ("DRAFT", "STYLED")
    assert reply.provider == f"claude-cli:{settings.anthropic_model}"
    assert len(spawner.calls) == 2
    (_, _, first), (second_argv, _, second) = spawner.calls
    assert first.stdin_text == "What are the fees?"
    assert agent_mod.TONE_GUIDE["anger"] in system_of(second_argv)
    assert "Original reply: DRAFT" in second.stdin_text


def test_neutral_needs_no_restyle_and_single_mode_is_one_call(monkeypatch):
    agent, spawner = make_agent(monkeypatch, drafting_or_restyling)
    assert run(agent.reply([], "hello", "neutral", "two_stage")).styled == "DRAFT"
    assert len(spawner.calls) == 1

    agent, spawner = make_agent(monkeypatch, lambda argv: FakeProc(cli_json("ONE SHOT")))
    reply = run(agent.reply([], "hello", "sadness", "single"))
    assert reply.styled == "ONE SHOT" and len(spawner.calls) == 1
    assert agent_mod.TONE_GUIDE["sadness"] in system_of(spawner.calls[0][0])


def test_command_line_is_cheap_and_side_effect_free(monkeypatch):
    agent, spawner = make_agent(monkeypatch, drafting_or_restyling, anthropic_model="claude-sonnet-5-5", anthropic_effort="low")
    run(agent.reply([], "hello", "neutral", "single"))
    argv, kwargs, _ = spawner.calls[0]

    assert argv[:2] == [settings.claude_cli_path, "-p"]
    assert argv[argv.index("--model") + 1] == "claude-sonnet-5-5"
    assert argv[argv.index("--output-format") + 1] == "json"
    assert argv[argv.index("--tools") + 1] == ""  # no built-in tools: it can only write text
    assert argv[argv.index("--effort") + 1] == "low"
    for flag in ("--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence"):
        assert flag in argv
    assert json.loads(argv[argv.index("--settings") + 1]) == {"disableAllHooks": True}
    assert kwargs["cwd"] != os.getcwd()  # neutral directory, so no project CLAUDE.md is loaded

    agent, spawner = make_agent(monkeypatch, drafting_or_restyling, anthropic_effort="")
    run(agent.reply([], "hello", "neutral", "single"))
    assert "--effort" not in spawner.calls[0][0]


def test_an_empty_api_key_does_not_mask_the_clis_own_login(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    agent, spawner = make_agent(monkeypatch, drafting_or_restyling)
    run(agent.reply([], "hello", "neutral", "single"))
    assert "ANTHROPIC_API_KEY" not in spawner.calls[0][1]["env"]


def test_history_is_flattened_into_one_prompt():
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    prompt = render_prompt([*history, {"role": "user", "content": "next question"}])
    assert prompt.index("Client: hi") < prompt.index("Agent: hello") < prompt.index("Client: next question")
    assert render_prompt([{"role": "user", "content": "only this"}]) == "only this"


def test_markdown_is_stripped_from_the_result(monkeypatch):
    agent, _ = make_agent(monkeypatch, lambda argv: FakeProc(cli_json('**Sure** - "we can help" #1')))
    reply = run(agent.reply([], "hello", "neutral", "single"))
    assert "*" not in reply.styled and "#" not in reply.styled


@pytest.mark.parametrize(
    "proc, expected",
    [
        (FakeProc(json.dumps({"is_error": True, "result": "Not logged in - Please run /login"}).encode(), code=1), "Not logged in"),
        (FakeProc(b"", b"boom on stderr", code=1), "boom on stderr"),
        (FakeProc(b"this is not json"), "unreadable output"),
        (FakeProc(cli_json("")), "no text"),
        (FakeProc(cli_json("", stop_reason="refusal")), "declined"),
    ],
)
def test_cli_failures_degrade_to_the_offline_engine_with_a_warning(monkeypatch, proc, expected):
    agent, _ = make_agent(monkeypatch, lambda argv: proc)
    reply = run(generate_reply(agent, TemplateAgent(), [], "What are the fees?", "anger", "two_stage"))
    assert reply.provider == "template" and reply.styled
    assert expected in reply.warning


def test_a_missing_claude_binary_says_how_to_fix_it(monkeypatch):
    def handler(argv):
        raise FileNotFoundError(argv[0])

    agent, _ = make_agent(monkeypatch, handler)
    reply = run(generate_reply(agent, TemplateAgent(), [], "hello", "joy", "two_stage"))
    assert reply.provider == "template" and "CLAUDE_CLI_PATH" in reply.warning


def test_a_hung_cli_is_killed_after_the_timeout(monkeypatch):
    proc = FakeProc(hang=True)
    agent, _ = make_agent(monkeypatch, lambda argv: proc, llm_timeout_s=0.05)
    reply = run(generate_reply(agent, TemplateAgent(), [], "hello", "joy", "two_stage"))
    assert proc.killed
    assert reply.provider == "template" and "timed out" in reply.warning


def test_build_agent_picks_the_cli_only_when_asked(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    assert isinstance(build_agent(dataclasses.replace(settings, llm_provider="cli")), ClaudeCLIAgent)
    # no key and no explicit choice must never silently spend a login's quota
    assert isinstance(build_agent(dataclasses.replace(settings, llm_provider="auto")), TemplateAgent)
