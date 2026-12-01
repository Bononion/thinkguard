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
