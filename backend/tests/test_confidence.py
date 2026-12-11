"""Timeline confidence: never above 95%, never above 80% when a document contradicts the data."""
import pytest

from app.agents.fact_checker import CONFIDENCE_CAP, CONFIDENCE_CAP_WITH_DISCREPANCY, compute_confidence

S, P, U = {"verdict": "supported"}, {"verdict": "partial"}, {"verdict": "unsupported"}


def test_caps_are_95_and_80_percent():
    assert CONFIDENCE_CAP == 0.95 and CONFIDENCE_CAP_WITH_DISCREPANCY == 0.8


@pytest.mark.parametrize("model", [0.95, 0.99, 1.0, 1.5])
def test_never_above_95_percent(model):
    assert compute_confidence(model, [S] * 10, False) == 0.95


@pytest.mark.parametrize("model", [0.81, 0.95, 1.0])
def test_never_above_80_percent_with_a_discrepancy(model):
    assert compute_confidence(model, [S] * 10, True) == 0.8


def test_lower_values_are_not_raised():
    assert compute_confidence(0.6, [S] * 10, False) == 0.6
    assert compute_confidence(0.6, [S] * 10, True) == 0.6


@pytest.mark.parametrize(
    "claims, expected",
    [([S, S, P, U], 0.625), ([S, U], 0.5), ([P, P], 0.5), ([U], 0.0)],
)
def test_claim_score_lowers_an_optimistic_model(claims, expected):
    assert compute_confidence(0.95, claims, False) == pytest.approx(expected)


def test_no_claims_uses_the_model_value_within_the_cap():
    assert compute_confidence(0.7, [], False) == 0.7
    assert compute_confidence(0.99, [], True) == 0.8


@pytest.mark.parametrize("bad", [None, "high", -0.3])
def test_bad_model_values_give_zero_not_an_error(bad):
    assert compute_confidence(bad, [S], False) == 0.0


def test_unknown_verdict_counts_as_unsupported():
    assert compute_confidence(1.0, [S, {"verdict": "maybe"}], False) == 0.5
