"""Teacher-forced exit agreement (#70): how often an exit's top-1 token equals the full model's, per segment of the
critique, with the example's own critique as input. A diagnostic of draft quality, not of speedup.
"""

import torch

from thinkguard.models.exits import exit_logits
from thinkguard.prompts import encode
from thinkguard.training.data import collate

SEGMENTS = ("decision", "explanation", "eos")  # the supervised spans of prompts.serialize in train_critique


def agreement(model, examples, exits, batch_size=8):
    """{exit: {segment: [agreeing, positions]}} over examples in train_critique: at each position that predicts a
    token of a segment, whether exit h's top-1 token equals the last exit's. exit_logits raises for an exit outside
    1..num_hidden_layers.
    """
    last = model.config.num_hidden_layers
    counts = {h: {s: [0, 0] for s in SEGMENTS} for h in exits}
    for i in range(0, len(examples), batch_size):
        encoded = [encode(e, "train_critique") for e in examples[i : i + batch_size]]
        batch = collate([{"input_ids": x.input_ids, "labels": x.input_ids} for x in encoded])
        segment = torch.full_like(batch["input_ids"], -1)
        for row, x in enumerate(encoded):
            for k, s in enumerate(SEGMENTS):
                a, b = x.spans[s]
                segment[row, a - 1 : b - 1] = k  # position t predicts token t + 1
        segment = segment.to(model.device)
        supervised = segment >= 0
        with torch.no_grad():
            inputs = {k: batch[k].to(model.device) for k in ("input_ids", "attention_mask")}
            states = model(**inputs, output_hidden_states=True, logits_to_keep=1).hidden_states
            final = exit_logits(model, states, last, supervised).argmax(-1)
            for h in exits:
                agree = exit_logits(model, states, h, supervised).argmax(-1) == final
                for k, s in enumerate(SEGMENTS):
                    in_s = segment[supervised] == k
                    counts[h][s][0] += int(agree[in_s].sum())
                    counts[h][s][1] += int(in_s.sum())
    return counts


def drafting(matches, k):
    """(accepted, drafted, rounds) of k-token self-speculative drafts on one greedy output, as transformers' assisted
    generation checks them (4.57.1, _assisted_decoding): matches[i] is whether the draft's top-1 for output token i,
    given the output before it, is that token. Each round drafts min(k, tokens left), accepts its first run of
    matches, and the full model adds one token; a draft accepted to the output's end gives its last token to the full
    model. A draft that stops early at a predicted <|eot_id|> is counted as full.
    """
    n, p, accepted, drafted, rounds = len(matches), 0, 0, 0, 0
    while p < n:
        d, a = min(k, n - p), 0
        while a < d and matches[p + a]:
            a += 1
        a -= a == n - p
        accepted, drafted, rounds, p = accepted + a, drafted + d, rounds + 1, p + a + 1
    return accepted, drafted, rounds


def output_matches(model, prompts, outputs, exits, batch_size=8):
    """{exit: [matches per output]}, drafting's input: matches[i] is whether exit h's top-1 token, fed the prompt and
    the output before token i, is output token i. outputs are the model's own greedy outputs (predict's generated_ids);
    in bf16 a batch's padding can flip a near-tie, as between generation and verification.
    """
    found = {h: [] for h in exits}
    for i in range(0, len(prompts), batch_size):
        pairs = list(zip(prompts[i : i + batch_size], outputs[i : i + batch_size], strict=True))
        batch = collate([{"input_ids": [*p, *o], "labels": [*p, *o]} for p, o in pairs])
        positions = torch.zeros_like(batch["input_ids"], dtype=torch.bool)
        for row, (p, o) in enumerate(pairs):
            positions[row, len(p) - 1 : len(p) + len(o) - 1] = True  # position t predicts token t + 1
        positions = positions.to(model.device)
        targets = torch.tensor([t for _, o in pairs for t in o], device=model.device)  # row-major, as positions
        with torch.no_grad():
            inputs = {k: batch[k].to(model.device) for k in ("input_ids", "attention_mask")}
            states = model(**inputs, output_hidden_states=True, logits_to_keep=1).hidden_states
            for h in exits:
                same = exit_logits(model, states, h, positions).argmax(-1) == targets
                found[h] += [m.tolist() for m in same.split([len(o) for _, o in pairs])]
    return found
