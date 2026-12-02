"""thinkguard.evaluation.trace on hand-made token lists and logit rows, and its recorder on the tiny model
(conftest.py, 2 layers, float32)."""

import pytest

torch = pytest.importorskip("torch")

from thinkguard.evaluation.generate import generate_batch  # noqa: E402
from thinkguard.evaluation.trace import StepLogits, bf16_step, classify, first_mismatch  # noqa: E402


@pytest.mark.parametrize(
    "a, b, expected",
    [([5, 9, 2], [5, 9, 2], None), ([5, 9, 2], [5, 7, 2], (1, "token")), ([5, 9], [5, 9, 2], (2, "length")),
     ([5, 9, 2], [5], (1, "length"))],
)  # fmt: skip
def test_first_mismatch_gives_the_first_differing_index_or_a_length_difference(a, b, expected):
    assert first_mismatch(a, b) == expected


def test_bf16_step_is_the_spacing_of_bfloat16_at_x():
    assert [bf16_step(x) for x in (20.0, 16.0, 15.9, -20.0, 32.0)] == [0.125, 0.125, 0.0625, 0.125, 0.25]


def logits(at_a, at_b):
    """A 4-token row where token 1 (a, E-AR's) and token 2 (b, E-SSD's) lead."""
    return torch.tensor([0.0, at_a, at_b, 1.0])


@pytest.mark.parametrize(
    "l_ar, l_ssd, kind",
    [((20.125, 20.0), (20.0, 20.125), "near-tie"),  # swing 0.25; tau = 4 steps of 0.125 = 0.5
     ((20.25, 20.0), (20.0, 20.25), "near-tie"),  # swing exactly tau
     ((20.375, 20.0), (20.0, 20.25), "needs review"),  # swing 0.625
     ((20.0, 22.0), (20.0, 22.0), "not reproduced")],  # E-AR's own logits prefer b: the replay did not give a
)  # fmt: skip
def test_classify_calls_a_swing_within_four_bf16_steps_a_near_tie(l_ar, l_ssd, kind):
    assert classify(1, 2, logits(*l_ar), logits(*l_ssd), reproduced=True)["kind"] == kind


def test_classify_reports_the_margins_and_a_replay_that_did_not_reproduce():
    l_ar, l_ssd = logits(20.125, 20.0), logits(20.0, 20.125)
    verdict = classify(1, 2, l_ar, l_ssd, reproduced=True)
    assert (verdict["m_ar"], verdict["m_ssd"], verdict["swing"], verdict["tau"]) == (0.125, 0.125, 0.25, 0.5)
    assert verdict["top2_ar"] == [(1, 20.125), (2, 20.0)] and verdict["max_abs_diff"] == 0.125
    assert classify(1, 2, l_ar, l_ssd, reproduced=False)["kind"] == "not reproduced"


def test_the_recorder_keeps_the_full_models_logits_under_self_speculative_decoding(model, prompts):
    """Unforced, the 1-layer draft is rejected almost every step, so the traced length is also called by the draft and
    by verifications of rejected drafts before the last, accepted verification."""
    p, step, recorded = prompts[0], 5, []
    for exit, k in ((None, None), (1, 3)):
        recorder = StepLogits(len(p), step)
        handle = recorder.attach(model)
        try:
            generate_batch(model, [p], "explanation", 12, exit, k, processors=[recorder])
        finally:
            handle.remove()
        recorded.append(recorder)
    greedy, ssd = recorded
    assert torch.allclose(ssd.logits, greedy.logits, atol=1e-4)
    assert ssd.forward["layers"] == greedy.forward["layers"] == 2  # the full model's, not the draft's
    first, last = ssd.forward["cache_position"]
    assert first <= len(p) + step - 1 <= last  # the input token whose logits pick generated token `step`
