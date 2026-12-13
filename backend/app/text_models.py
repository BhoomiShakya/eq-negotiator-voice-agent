"""The text emotion models you can switch between in the UI, to compare them on your own messages.

The notes are from my own tests: accuracy on the 40 helpline-style messages in backend/eval (labelled by
me, so a rough guide, not a benchmark) and speed with PyTorch on a laptop CPU. Exporting the local models
to ONNX makes them roughly 2x faster (RoBERTa-large int8: ~14 ms).
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

from .config import Settings
from .recognition import OnnxEmotionAnalyzer, TextEmotionAnalyzer, ZeroShotEmotionAnalyzer


@dataclass(frozen=True)
class TextModel:
    key: str
    label: str
    kind: str  # "llm" (Claude, through the existing reply connection) | "classifier" | "onnx" | "zeroshot"
    repo: str | None  # Hugging Face model id; None for Claude
    note: str


CATALOG: tuple[TextModel, ...] = (
    TextModel(
        "claude", "Claude Haiku (LLM)", "llm", None,
        "95% on our 40-message test · about 2.6 s per message · paid API; the text is sent to Anthropic",
    ),
    TextModel(
        "distilroberta", "DistilRoBERTa-base · j-hartmann", "classifier", "j-hartmann/emotion-english-distilroberta-base",
        "78% on our 40-message test · about 6 ms · 330 MB · licence not stated",
    ),
    TextModel(
        "roberta-large", "RoBERTa-large · j-hartmann", "classifier", "j-hartmann/emotion-english-roberta-large",
        "92% on our 40-message test · about 36 ms · 1.4 GB download on first use · licence not stated",
    ),
    TextModel(
        "roberta-large-onnx", "RoBERTa-large · ONNX int8 (fast)", "onnx", "j-hartmann/emotion-english-roberta-large",
        "The same model, optimised (no retraining): 92% on our 40-message test · about 14 ms on 1 CPU thread · "
        "the first pick converts it once, which takes a minute or two",
    ),
    TextModel(
        "deberta-zeroshot", "DeBERTa-v3 zero-shot", "zeroshot", "MoritzLaurer/deberta-v3-base-zeroshot-v2.0",
        "90% on our 40-message test · about 320 ms · MIT licence · 370 MB",
    ),
)
BY_KEY: dict[str, TextModel] = {m.key: m for m in CATALOG}


class TextModelRegistry:
    """Local text models loaded on request: each one once, in a background thread, then kept in memory."""

    def __init__(self, settings: Settings) -> None:
        self._s = settings
        self._lock = threading.Lock()
        self._analyzers: dict[str, TextEmotionAnalyzer | OnnxEmotionAnalyzer | ZeroShotEmotionAnalyzer] = {}

    def get(self, key: str) -> TextEmotionAnalyzer | OnnxEmotionAnalyzer | ZeroShotEmotionAnalyzer | None:
        """The analyzer for `key` if loading has been started, else None."""
        with self._lock:
            return self._analyzers.get(key)

    def start(self, key: str) -> TextEmotionAnalyzer | OnnxEmotionAnalyzer | ZeroShotEmotionAnalyzer:
        """Start loading `key` (a local model) unless it is already loading or loaded."""
        spec = BY_KEY[key]
        if spec.kind == "llm" or spec.repo is None:
            raise ValueError(f"{key} is not a local model")
        with self._lock:
            analyzer = self._analyzers.get(key)
            if analyzer is not None:
                return analyzer
            cls = {"zeroshot": ZeroShotEmotionAnalyzer, "onnx": OnnxEmotionAnalyzer}.get(spec.kind, TextEmotionAnalyzer)
            analyzer = cls(self._s, spec.repo)
            self._analyzers[key] = analyzer
        threading.Thread(target=analyzer.warmup, name=f"text-model-{key}", daemon=True).start()
        return analyzer
