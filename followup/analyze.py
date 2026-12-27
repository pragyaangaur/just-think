"""Run with Python 3 and NumPy from any directory. Intervals are descriptive."""

import csv
import gzip
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
rng = np.random.default_rng(20261227)


def rows(batch):
    with gzip.open(root / f"batch{batch}.csv.gz", "rt") as f:
        return list(csv.DictReader(f))


def interval(values):
    x = np.array(values, dtype=float)
    means = rng.choice(x, (10000, len(x))).mean(axis=1)
    return np.round([x.mean(), *np.quantile(means, [0.025, 0.975])], 5)


for batch in [1, 2]:
    data = rows(batch)
    keys = ["window", "direction"] if batch == 1 else ["history", "question"]
    base = ("off", "off")
    index = {(r[keys[0]], r[keys[1]], r["prompt"], int(r["trial"])): r for r in data}
    assert len(index) == len(data) == (3328 if batch == 1 else 6144)
    if batch == 2:
        print("invalid", sum(r["digit"] == "" for r in data))

    def get(pair, prompt, field="expected_digit"):
        return np.array(
            [float(index[(*pair, prompt, i)][field] or "nan") for i in range(128)]
        )

    def effect(pair, prompt):
        return get(pair, prompt) - get(base, prompt)

    for pair in sorted(set(k[:2] for k in index)):
        rate = effect(pair, "rate")
        pick = effect(pair, "pick")
        print(
            batch,
            pair,
            "rating, pick, KL outside digits",
            round(rate.mean(), 4),
            round(pick.mean(), 4),
            round(get(pair, "rate", "kl_excluding_digits").mean(), 4),
        )
        if batch == 2:
            rev = effect(pair, "reverse")
            aligned = (rate - rev) / 2
            numeric = (rate + rev) / 2
            print(
                "reverse raw",
                round(rev.mean(), 4),
                "aligned",
                interval(aligned),
                "numeric",
                interval(numeric),
                "aligned by batch",
                interval(aligned.reshape(-1, 4).mean(1)),
            )
            if pair in [base, ("off", "pain"), ("pain", "off"), ("pain", "pain")]:
                for p in ["rate", "reverse", "pick"]:
                    print(
                        p,
                        get(pair, p).mean(),
                        np.nanmean(get(pair, p, "digit")),
                        get(pair, p, "p_digits_total").mean(),
                    )
