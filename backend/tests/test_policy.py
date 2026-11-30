"""The policy is the paper. These tests pin it to the paper's own numbers and example."""
import math

import pytest

from app.emotions import EMOTIONS, NEGATIVE, from_emotion2vec, from_manual
from app.policy import DEFAULT_BIAS, EMISSION, PAYOFF, TRANSITION, EQPolicy, PolicyConfig

# Paper Figure 3: the client's emotions over 8 turns, and what the EQ-Negotiator did in reply.
FIG3_CLIENT = ["sadness", "fear", "anger", "anger", "sadness", "disgust", "surprise", "joy"]
FIG3_AGENT = ["sadness", "neutral", "surprise", "surprise", "anger", "disgust", "disgust", "joy"]


def replay(client_sequence, hmm_enabled=True, policy=None):
    policy = policy or EQPolicy()
    history, previous, decisions = [], "neutral", []
    for emotion in client_sequence:
        history.append(emotion)
        decision = policy.decide(emotion, previous, history, hmm_enabled)
        decisions.append(decision)
        previous = decision.agent_emotion
    return decisions


def test_reproduces_paper_figure_3():
    assert [d.agent_emotion for d in replay(FIG3_CLIENT)] == FIG3_AGENT


def test_figure_3_mode_per_turn():
    modes = [d.mode for d in replay(FIG3_CLIENT)]
    assert modes == ["WSLS"] * 4 + ["HMM"] * 3 + ["WSLS"]


def test_hmm_needs_a_full_window():
    # four negatives in the first four turns: the paper's Figure 3 still shows WSLS here
    decisions = replay(["sadness", "fear", "anger", "anger"])
    assert decisions[-1].negatives == 4
    assert decisions[-1].mode == "WSLS"


@pytest.mark.parametrize("negatives,expected", [(3, "WSLS"), (4, "HMM"), (5, "HMM")])
def test_trigger_is_four_of_five(negatives, expected):
    sequence = ["anger"] * negatives + ["joy"] * (5 - negatives)
    assert replay(sequence)[-1].mode == expected


def test_tough_mode_switch_off_keeps_wsls():
    decisions = replay(FIG3_CLIENT, hmm_enabled=False)
    assert all(d.mode == "WSLS" for d in decisions)
    assert decisions[4].triggered  # it *would* have triggered
    assert "switched off" in decisions[4].reason


def test_wsls_alone_never_makes_the_agent_angry():
    policy = EQPolicy()
    assert all(policy.payoff_choice(c) != "anger" for c in EMOTIONS)


@pytest.mark.parametrize(
    "client,agent",
    [("joy", "joy"), ("sadness", "sadness"), ("anger", "surprise"), ("fear", "neutral"), ("surprise", "surprise")],
)
def test_wsls_lookup_matches_table_1(client, agent):
    assert EQPolicy().payoff_choice(client) == agent


def test_tables_are_complete_and_proper():
    for client in EMOTIONS:
        assert set(PAYOFF[client]) == set(EMOTIONS)
        assert math.isclose(sum(TRANSITION[client].values()), 1.0)
        assert math.isclose(sum(EMISSION[client].values()), 1.0)
    assert set(DEFAULT_BIAS) == set(EMOTIONS)
    assert NEGATIVE == {"sadness", "anger", "fear", "disgust"}


def test_hmm_scores_form_a_distribution():
    scores = EQPolicy().hmm_scores("anger", "surprise")
    assert set(scores) == set(EMOTIONS)
    assert math.isclose(sum(scores.values()), 1.0)


def test_without_the_bias_the_hmm_just_mirrors_the_client():
    # This is why the (unpublished) bias weights matter: remove them and tough mode never shows displeasure.
    flat = EQPolicy(PolicyConfig(bias={e: 1.0 for e in EMOTIONS}))
    sequence = ["sadness"] * 5
    assert replay(sequence, policy=flat)[-1].agent_emotion == "sadness"


def test_emotion2vec_labels_map_onto_the_papers_seven():
    labels = ["生气/angry", "厌恶/disgusted", "恐惧/fearful", "开心/happy", "中立/neutral", "其他/other", "难过/sad", "吃惊/surprised", "<unk>"]
    scores = [0.70, 0.05, 0.02, 0.03, 0.10, 0.02, 0.05, 0.02, 0.01]
    result = from_emotion2vec(labels, scores)
    assert result.label == "anger"
    assert set(result.scores) == set(EMOTIONS)
    assert math.isclose(sum(result.scores.values()), 1.0, abs_tol=1e-6)
    assert 0.7 < result.confidence < 0.75


def test_emotion2vec_mostly_unknown_falls_back_to_neutral():
    labels = ["生气/angry", "厌恶/disgusted", "恐惧/fearful", "开心/happy", "中立/neutral", "其他/other", "难过/sad", "吃惊/surprised", "<unk>"]
    scores = [0.05, 0.01, 0.01, 0.02, 0.05, 0.80, 0.03, 0.02, 0.01]
    assert from_emotion2vec(labels, scores).label == "neutral"


def test_manual_emotion_validates():
    assert from_manual("fear").source == "manual"
    with pytest.raises(ValueError):
        from_manual("bored")
