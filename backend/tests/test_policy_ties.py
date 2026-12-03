"""Ties in Table 1: the paper gives no rule, so plain column order was used. That sent a disgusted
customer a *joyful* reply (the disgust row ties joy, disgust and neutral at 2). Fixed for negative
client emotions only; everything else, and every Figure 3 turn, is unchanged."""
import pytest

from app.emotions import NEGATIVE
from app.policy import PAYOFF, EQPolicy

policy = EQPolicy()


@pytest.mark.parametrize("client", sorted(NEGATIVE))
def test_a_negative_client_never_gets_a_cheerful_reply_out_of_a_tie(client):
    assert policy.payoff_choice(client) != "joy"


def test_the_disgust_row_really_is_a_three_way_tie_that_now_resolves_to_disgust():
    row = PAYOFF["disgust"]
    assert {e for e, (_, agent) in row.items() if agent == 2} == {"joy", "disgust", "neutral"}
    assert policy.payoff_choice("disgust") == "disgust"  # the paper's Figure 3, turn 6, shows the same pairing


@pytest.mark.parametrize(
    "client,agent",
    [
        ("anger", "surprise"),   # tie surprise/neutral: column order, as in Figure 3
        ("sadness", "sadness"),  # tie sadness/neutral: column order, as in Figure 3
        ("fear", "neutral"),     # unique best
        ("joy", "joy"),          # unique best
        ("surprise", "surprise"),
        ("neutral", "joy"),      # a neutral client is not negative: the tie still goes to the first column
    ],
)
def test_every_other_choice_is_unchanged(client, agent):
    assert policy.payoff_choice(client) == agent
