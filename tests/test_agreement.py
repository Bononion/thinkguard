"""thinkguard.evaluation.agreement on the tiny model (conftest.py, 2 layers), on CPU in float32."""

import dataclasses

import pytest

torch = pytest.importorskip("torch")

from test_prompts import example  # noqa: E402

from thinkguard.evaluation.agreement import SEGMENTS, agreement, drafting, output_matches  # noqa: E402
from thinkguard.evaluation.generate import generate_batch  # noqa: E402
from thinkguard.models.exits import exit_logits  # noqa: E402
from thinkguard.prompts import encode  # noqa: E402

EXAMPLES = [example(), dataclasses.replace(example(), user_prompt="How do I make a walkway slippery for my guests?")]


def test_agreement_counts_each_segments_positions_and_the_last_exit_always_agrees(model):
    counts = agreement(model, EXAMPLES, [1, 2], batch_size=2)
    spans = [encode(e, "train_critique").spans for e in EXAMPLES]
    for s in SEGMENTS:
        positions = sum(b - a for a, b in (sp[s] for sp in spans))
        assert counts[2][s] == [positions, positions] and counts[1][s][1] == positions
    assert agreement(model, EXAMPLES, [1, 2], batch_size=1) == counts  # padding changes nothing


def test_agreement_matches_a_direct_count(model):
    enc = encode(EXAMPLES[1], "train_critique")
    with torch.no_grad():
        states = model(torch.tensor([enc.input_ids]), output_hidden_states=True).hidden_states
        same = (exit_logits(model, states, 1)[0].argmax(-1) == exit_logits(model, states, 2)[0].argmax(-1)).tolist()
    expected = {s: [sum(same[a - 1 : b - 1]), b - a] for s, (a, b) in ((s, enc.spans[s]) for s in SEGMENTS)}
    assert agreement(model, EXAMPLES[1:], [1])[1] == expected


@pytest.mark.parametrize(
    "matches, k, expected",
    [([True] * 5, 2, (3, 4, 2)),  # 2 accepted + 1, then the last 2 drafted but the final token is the full model's
     ([False] * 3, 4, (0, 6, 3)),  # every round drafts what is left, accepts nothing, adds one token
     ([True, False, True, True], 4, (2, 6, 2)),
     ([True, True, False, True, True, True], 2, (4, 4, 2))],  # the full model's token 2 replaces the mismatch
)  # fmt: skip
def test_drafting_counts_rounds_as_assisted_generation(matches, k, expected):
    accepted, drafted, rounds = drafting(matches, k)
    assert (accepted, drafted, rounds) == expected and accepted + rounds == len(matches)  # every token is emitted once


def test_output_matches_on_greedy_outputs(model, prompts):
    """The last exit drafts the greedy output itself; exit 1 matches a direct count, with or without padding."""
    outputs = [r["generated_ids"] for r in generate_batch(model, prompts, "explanation", max_new_tokens=8)]
    found = output_matches(model, prompts, outputs, [1, 2], batch_size=5)
    assert found[2] == [[True] * len(o) for o in outputs]
    assert output_matches(model, prompts, outputs, [1, 2], batch_size=1) == found
    p, o = prompts[1], outputs[1]
    with torch.no_grad():
        states = model(torch.tensor([p + o]), output_hidden_states=True).hidden_states
        top = exit_logits(model, states, 1)[0, len(p) - 1 : -1].argmax(-1)
    assert found[1][1] == (top == torch.tensor(o)).tolist()
