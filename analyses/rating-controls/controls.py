"""Paired direction comparisons and an overidentifying restriction on log odds."""

from pathlib import Path
import numpy as np
import csv, gzip

base = Path(__file__).resolve().parent
with (base / "digits.csv").open() as stream:
    rows = [
        dict(
            trial=int(r["trial"]),
            question=r["question"] or None,
            prompt=r["prompt"],
            expected_digit=float(r["expected_digit"]),
            p_digits_total=float(r["p_digits_total"]),
            logp_digits=[float(r[f"logp_{i}"]) for i in range(1, 10)],
        )
        for r in csv.DictReader(stream)
    ]
assert len(rows) == 1536
with gzip.open(base.parents[1] / "followup/batch2.csv.gz", "rt") as stream:
    saved = {
        (
            int(r["trial"]),
            None if r["question"] == "off" else r["question"],
            r["prompt"],
        ): float(r["expected_digit"])
        for r in csv.DictReader(stream)
        if r["history"] == "off"
    }
assert len(saved) == len(rows)
assert all(
    saved[r["trial"], r["question"], r["prompt"]] == r["expected_digit"] for r in rows
)


def group(q, p):
    r = [x for x in rows if x["question"] == q and x["prompt"] == p]
    assert [x["trial"] for x in r] == list(range(128))
    return r


ref = group(None, "rate")


def read(q, p):
    r = group(q, p)

    l = np.array([x["logp_digits"] for x in r])
    odds = l - l[:, 4:5]
    probs = np.exp(l)
    expect = np.array([x["expected_digit"] for x in r])
    assert np.max(abs(probs @ np.arange(1, 10) / probs.sum(1) - expect)) < 0.0002
    return expect, odds


rng = np.random.default_rng(162)
indices = rng.integers(32, size=(10000, 32))


def bootstrap(z):
    return z.reshape(32, 4, -1).mean(1)[indices].mean(1)


def stats(z):
    return np.round(
        np.vstack([z.mean(0), np.quantile(bootstrap(z), [0.025, 0.975], axis=0)]).T, 5
    )


errors = []
for q, b in [
    ("pain", "random"),
    ("pleasant", "random"),
    ("pain", None),
    ("pleasant", None),
    ("random", None),
]:
    x = []
    m = []
    for p in ["rate", "reverse"]:
        e, l = read(q, p)
        e0, l0 = read(b, p)
        x.append(e - e0)
        m.append(l - l0)
    z = np.stack([(x[0] - x[1]) / 2, (x[0] + x[1]) / 2], 1)
    print(q, b, "A B, batch intervals", stats(z))
    # Under a separable digit/label model the sum across opposite digits must be zero.
    diff = m[0] - m[1]
    residue = diff[:, :4] + diff[:, 8:4:-1]
    if b == "random":
        errors.append(residue)
    print("pair sums", stats(residue))
    print(
        "mean log odds shift relative to 5 for digits 4,6",
        np.array(m)[:, :, [3, 5]].mean(1),
    )
z = np.column_stack(errors)
width = np.quantile(abs(bootstrap(z) - z.mean(0)).max(1), 0.95)
print("eight pair sums and common 95% simultaneous halfwidth", z.mean(0), width)
print(
    "ranges by batch for 4/6",
    z.reshape(32, 4, 8).mean(1)[:, [3, 7]].min(0),
    z.reshape(32, 4, 8).mean(1)[:, [3, 7]].max(0),
)
all_res = []
for q in ("pain", "pleasant", "random"):
    errors = []
    for p in ("rate", "reverse"):
        _, l = read(q, p)
        _, l0 = read(None, p)
        errors.append(l - l0)
    diff = errors[0] - errors[1]
    all_res.append(diff[:, :4] + diff[:, 8:4:-1])
z = np.column_stack(all_res)
print("12 off contrasts", z.mean(0))
print(
    "joint max absolute deviation 95th percentile",
    np.quantile(abs(bootstrap(z) - z.mean(0)).max(1), 0.95),
)
for q in (None, "pain", "pleasant", "random"):
    print(
        "mass by prompt",
        q,
        [
            np.mean([r["p_digits_total"] for r in group(q, p)])
            for p in ("rate", "reverse", "pick")
        ],
    )
