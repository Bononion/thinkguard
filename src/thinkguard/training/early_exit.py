"""The early-exit loss (protocol.md, Extension): C's loss plus weighted losses at intermediate exits, LayerSkip's
objective without its layer dropout.
"""

import torch
import torch.nn.functional as F

from thinkguard.models.exits import exit_logits
from thinkguard.training.data import IGNORE


def early_exit_loss(model, inputs, exit_weights, num_items_in_batch=None):
    """(loss, parts): loss is (L_final + sum of w_h * L_h) / (1 + sum of w_h) over exit_weights {h: w_h}, from one
    forward, so adding exits never scales the loss and all-zero weights give L_final exactly. Each L sums the
    cross-entropy over the supervised tokens (labels not IGNORE) and divides by num_items_in_batch, their number in the
    optimizer step, or else their number in inputs. L_final is Hugging Face's causal-LM loss, C's loss; exit logits
    are computed only where a supervised token is predicted. parts is {loss_final, loss_exit_<h>: L_h}, detached, for
    logging.
    """
    out = model(**inputs, output_hidden_states=True, num_items_in_batch=num_items_in_batch)
    targets = inputs["labels"][:, 1:]
    supervised = targets != IGNORE
    positions = torch.zeros_like(inputs["labels"], dtype=torch.bool)
    positions[:, :-1] = supervised  # position t predicts token t + 1
    n = supervised.sum() if num_items_in_batch is None else num_items_in_batch
    total, parts = out.loss, {"loss_final": out.loss.detach()}
    for h, w in exit_weights.items():
        logits = exit_logits(model, out.hidden_states, h, positions).float()
        loss = F.cross_entropy(logits, targets[supervised], reduction="sum") / n
        total, parts[f"loss_exit_{h}"] = total + w * loss, loss.detach()
    return total / (1 + sum(exit_weights.values())), parts
