"""Test environment: offline reply engine, so no API key or network is ever needed."""
import os

os.environ["LLM_PROVIDER"] = "template"
os.environ.pop("ANTHROPIC_API_KEY", None)
