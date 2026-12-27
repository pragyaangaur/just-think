"""Sensitivity of aligned expectations to omitting each batch of histories."""

import contextlib, io
import numpy as np

with contextlib.redirect_stdout(io.StringIO()):
    from controls import read


def aligned(q):
    ordinary, _ = read(q, "rate")
    reversed_rating, _ = read(q, "reverse")
    return (ordinary - reversed_rating) / 2


for ref in [None, "random"]:
    for q in ["pain", "pleasant", "random"]:
        if q == ref:
            continue
        values = (aligned(q) - aligned(ref)).reshape(32, 4).mean(1)
        remaining = (values.sum() - values) / 31
        print(
            q,
            "vs",
            ref or "off",
            "mean, omit one batch range",
            np.round([values.mean(), remaining.min(), remaining.max()], 6),
            "negative zero positive batches",
            sum(values < 0),
            sum(values == 0),
            sum(values > 0),
        )
