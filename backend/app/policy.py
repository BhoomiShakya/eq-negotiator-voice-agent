"""The paper's emotion decision policy (EQ-Negotiator §3.2, Tables 1-3).

Two policies, chosen per turn:

* **WSLS** (Win-Stay, Lose-Shift, game theory) - the default. A hand-made payoff table
  (Table 1) maps the client's current emotion to the agent emotion with the highest agent payoff.
* **HMM** - "tough mode". Switches on when >= 4 of the client's last 5 emotions are negative.
  The agent's next emotion is  argmax_e  P(A_{t+1}=e | A_t=a) * P(C_t=c | A_{t+1}=e) * w(e)
  using the transition (Table 2) and emission (Table 3) matrices.

Things the paper does NOT specify, and what this file does about them - each is labelled
ASSUMPTION so it is easy to find and change:

1. The bias weights w(e) are never given.
2. How ties in the payoff table are broken.
3. Whether the 5-turn window must be full before the HMM can trigger.
4. Tables 2 and 3 have a row that sums to 1.05 (a typo); rows are renormalised.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

from .emotions import EMOTIONS, NEGATIVE

# --------------------------------------------------------------------------------------
# Table 1 - payoff matrix. Rows = client emotion, columns = agent emotion, cell = (client, agent).
# Column/row order is EMOTIONS: joy, sadness, anger, fear, surprise, disgust, neutral.
# --------------------------------------------------------------------------------------
_PAYOFF_ROWS: dict[str, list[tuple[int, int]]] = {
    "joy":      [(4, 4), (2, 3), (1, 2), (2, 1), (3, 3), (2, 2), (3, 3)],
    "sadness":  [(3, 2), (3, 3), (1, 2), (2, 1), (2, 2), (1, 1), (2, 3)],
    "anger":    [(2, 1), (2, 1), (1, 1), (1, 0), (1, 2), (0, 1), (1, 2)],
    "fear":     [(1, 2), (1, 2), (0, 1), (2, 2), (1, 2), (0, 1), (2, 3)],
    "surprise": [(3, 3), (2, 2), (2, 1), (2, 1), (4, 4), (1, 2), (3, 3)],
    "disgust":  [(2, 2), (1, 1), (1, 0), (1, 0), (2, 1), (2, 2), (2, 2)],
    "neutral":  [(3, 3), (2, 3), (2, 1), (3, 2), (3, 3), (2, 2), (3, 3)],
}
PAYOFF: dict[str, dict[str, tuple[int, int]]] = {
    client: dict(zip(EMOTIONS, row)) for client, row in _PAYOFF_ROWS.items()
}

# --------------------------------------------------------------------------------------
# Table 2 - initial HMM transition probabilities, P(next agent emotion | current agent emotion).
# Table 3 - initial HMM emission probabilities,   P(observed client emotion | agent emotion).
# --------------------------------------------------------------------------------------
_TRANSITION_ROWS: dict[str, list[float]] = {
    "joy":      [0.50, 0.10, 0.05, 0.05, 0.20, 0.05, 0.05],
    "sadness":  [0.20, 0.40, 0.10, 0.10, 0.05, 0.10, 0.05],
    "anger":    [0.10, 0.20, 0.40, 0.10, 0.05, 0.10, 0.05],
    "fear":     [0.10, 0.20, 0.10, 0.40, 0.05, 0.10, 0.05],
    "surprise": [0.30, 0.05, 0.05, 0.05, 0.50, 0.05, 0.05],  # sums to 1.05 in the paper
    "disgust":  [0.10, 0.20, 0.10, 0.10, 0.05, 0.40, 0.05],
    "neutral":  [0.20, 0.10, 0.05, 0.05, 0.20, 0.05, 0.35],
}
_EMISSION_ROWS: dict[str, list[float]] = {
    "joy":      [0.60, 0.05, 0.05, 0.05, 0.10, 0.05, 0.10],
    "sadness":  [0.05, 0.50, 0.20, 0.10, 0.05, 0.05, 0.05],
    "anger":    [0.05, 0.20, 0.50, 0.10, 0.05, 0.05, 0.05],
    "fear":     [0.05, 0.20, 0.10, 0.50, 0.05, 0.05, 0.05],
    "surprise": [0.10, 0.05, 0.05, 0.05, 0.60, 0.05, 0.10],
    "disgust":  [0.05, 0.10, 0.20, 0.10, 0.05, 0.50, 0.05],  # sums to 1.05 in the paper
    "neutral":  [0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.40],
}  # ASSUMPTION (4): both matrices are row-normalised so each row is a proper distribution.


def _matrix(rows: Mapping[str, Sequence[float]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for src, row in rows.items():
        total = sum(row)
        out[src] = {dst: p / total for dst, p in zip(EMOTIONS, row)}
    return out


TRANSITION = _matrix(_TRANSITION_ROWS)  # TRANSITION[a][e] = P(A_{t+1}=e | A_t=a)
EMISSION = _matrix(_EMISSION_ROWS)      # EMISSION[e][c]   = P(C_t=c | A_{t+1}=e)

# ASSUMPTION (1): w(e), "bias weights that prioritise negative responses for agents while avoiding
# the intensification of negative emotions from clients" - the paper gives no numbers.
# Anger/disgust get a strong push (that is what lets the agent show displeasure at all);
# fear/joy are damped because a frightened or bubbly agent is the wrong tone once the client has
# been negative for a while. With these values the policy reproduces the paper's Figure 3 trace
# (see tests/test_policy.py). Without any bias the HMM simply mirrors the client.
DEFAULT_BIAS: dict[str, float] = {
    "joy": 0.5,
    "sadness": 1.0,
    "anger": 3.5,
    "fear": 0.6,
    "surprise": 1.0,
    "disgust": 3.0,
    "neutral": 1.0,
}


@dataclass(frozen=True)
class PolicyConfig:
    window: int = 5     # paper: "last 5 turns"
    trigger: int = 4    # paper: ">= 4 negative emotions"
    bias: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_BIAS))


@dataclass(frozen=True)
class Decision:
    agent_emotion: str
    mode: str                              # "WSLS" | "HMM"
    triggered: bool
    negatives: int
    window: tuple[str, ...]
    window_size: int
    trigger: int
    hmm_enabled: bool
    scores: dict[str, float] | None        # normalised HMM scores (only when mode == "HMM")
    reason: str

    def to_dict(self) -> dict:
        return {
            "agent_emotion": self.agent_emotion,
            "mode": self.mode,
            "triggered": self.triggered,
            "negatives": self.negatives,
            "window": list(self.window),
            "window_size": self.window_size,
            "trigger": self.trigger,
            "hmm_enabled": self.hmm_enabled,
            "scores": None if self.scores is None else {k: round(v, 4) for k, v in self.scores.items()},
            "reason": self.reason,
        }


class EQPolicy:
    def __init__(self, config: PolicyConfig | None = None) -> None:
        self.config = config or PolicyConfig()

    # -- WSLS ------------------------------------------------------------------------------
    def payoff_choice(self, client_emotion: str) -> str:
        """f_Payoff(c) = argmax_e  pi(c, e)_2   (the agent's own payoff).

        ASSUMPTION (2): ties are broken by the paper's column order (joy, sadness, anger, ...), which
        reproduces every WSLS turn in Figure 3, with one exception of mine: a *negative* client emotion
        never gets joy out of a tie. The paper's table has a three-way tie for disgust (joy, disgust,
        neutral all score 2), and plain column order sends a disgusted or angry customer a cheerful
        reply. Dropping joy from the tie gives disgust instead, which is what Figure 3 itself shows
        for a disgusted client (turn 6). No Figure 3 WSLS turn involves this tie.
        """
        best = max(PAYOFF[client_emotion][e][1] for e in EMOTIONS)
        tied = [e for e in EMOTIONS if PAYOFF[client_emotion][e][1] == best]
        if client_emotion in NEGATIVE and len(tied) > 1:
            tied = [e for e in tied if e != "joy"] or tied
        return tied[0]

    # -- HMM -------------------------------------------------------------------------------
    def hmm_scores(self, client_emotion: str, agent_emotion: str) -> dict[str, float]:
        """Normalised  Transition x Emission x Bias  score for every candidate next emotion."""
        raw = {
            e: TRANSITION[agent_emotion][e] * EMISSION[e][client_emotion] * self.config.bias[e]
            for e in EMOTIONS
        }
        total = sum(raw.values())
        return {e: v / total for e, v in raw.items()}

    # -- the switch ------------------------------------------------------------------------
    def decide(
        self,
        client_emotion: str,
        prev_agent_emotion: str,
        client_history: Sequence[str],
        hmm_enabled: bool = True,
    ) -> Decision:
        """Pick the agent's emotion for this turn.

        `client_history` must already include `client_emotion` as its last element.
        """
        cfg = self.config
        window = tuple(client_history[-cfg.window:])
        negatives = sum(1 for e in window if e in NEGATIVE)
        # ASSUMPTION (3): a *full* window is required. The paper's Figure 3 shows the agent still
        # on WSLS at turn 4 (four negatives so far, but only four turns of history); the HMM only
        # appears at turn 5.
        window_full = len(window) >= cfg.window
        triggered = window_full and negatives >= cfg.trigger

        if hmm_enabled and triggered:
            scores = self.hmm_scores(client_emotion, prev_agent_emotion)
            agent = max(EMOTIONS, key=lambda e: scores[e])
            reason = (
                f"{negatives} of the last {len(window)} client turns were negative "
                f"(tough mode needs {cfg.trigger}), so the HMM picks the emotion with the best "
                f"transition x emission x bias score."
            )
            return Decision(agent, "HMM", True, negatives, window, cfg.window, cfg.trigger, hmm_enabled, scores, reason)

        agent = self.payoff_choice(client_emotion)
        if triggered and not hmm_enabled:
            reason = "Tough mode would trigger here, but it is switched off - using the Win-Stay, Lose-Shift table."
        elif not window_full:
            reason = (
                f"Only {len(window)} of {cfg.window} turns so far - the HMM needs a full window. "
                f"Using the Win-Stay, Lose-Shift table for '{client_emotion}'."
            )
        else:
            reason = (
                f"{negatives} of the last {len(window)} client turns were negative "
                f"(< {cfg.trigger}), so the Win-Stay, Lose-Shift table answers '{client_emotion}'."
            )
        return Decision(agent, "WSLS", triggered, negatives, window, cfg.window, cfg.trigger, hmm_enabled, None, reason)
