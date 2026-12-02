"""E-SSD vs E-AR token-ID correctness (#80): where two outputs of one row first differ, and the verdict on that
mismatch from each decoding path's logits there (protocol.md, Selection rules, Extension: Decoder correctness).
"""

import math

TAU_STEPS = 4  # a near-tie's largest swing, in bf16 steps (protocol.md, Decoder correctness)


def first_mismatch(a, b):
    """(p, kind) of two token-id lists of one row: p the first index where they differ and kind "token", or if one is
    the start of the other, p the shorter one's length and kind "length". None if they are equal.
    """
    p = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), None)
    if p is not None:
        return p, "token"
    return None if len(a) == len(b) else (min(len(a), len(b)), "length")


def bf16_step(x):
    """The spacing of bfloat16 values at x (8 significant bits): 2^(floor(log2|x|) - 7), 0.125 for |x| in [16, 32)."""
    return math.ldexp(1.0, math.frexp(x)[1] - 8)


def classify(a, b, l_ar, l_ssd, reproduced):
    """The verdict on a first mismatch where E-AR chose token a and E-SSD token b, from each path's float32 logits
    there (l_ar, l_ssd, 1-D tensors over the vocabulary): {kind, a, b, m_ar, m_ssd, swing, tau, max_abs_diff, top2_ar,
    top2_ssd}. m_ar = l_ar[a] - l_ar[b] and m_ssd = l_ssd[b] - l_ssd[a] are each path's margin for its own token;
    swing = m_ar + m_ssd is how much l[a] - l[b] changes from E-AR's logits to E-SSD's. kind is "not reproduced" if
    reproduced is false or a path's argmax is not its own token, else "near-tie" if swing is at most tau, TAU_STEPS
    bf16 steps of the largest of the four logits, else "needs review".
    """
    four = [float(row[t]) for row in (l_ar, l_ssd) for t in (a, b)]
    m_ar, m_ssd = four[0] - four[1], four[3] - four[2]
    swing, tau = m_ar + m_ssd, TAU_STEPS * bf16_step(max(four, key=abs))
    own = int(l_ar.argmax()) == a and int(l_ssd.argmax()) == b
    kind = "not reproduced" if not (reproduced and own) else "near-tie" if swing <= tau else "needs review"
    top2 = [[(int(i), float(v)) for v, i in zip(*row.topk(2), strict=True)] for row in (l_ar, l_ssd)]
    return {
        "kind": kind, "a": a, "b": b, "m_ar": m_ar, "m_ssd": m_ssd, "swing": swing, "tau": tau,
        "max_abs_diff": float((l_ar - l_ssd).abs().max()), "top2_ar": top2[0], "top2_ssd": top2[1],
    }  # fmt: skip
