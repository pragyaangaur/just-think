"""Convert two raw output directories to the numerical archive in the current directory."""

from pathlib import Path
import csv
import gzip
import json
import sys


def export(batch, p):
    d = Path.cwd()
    with gzip.open(d / f"batch{batch}.csv.gz", "wt") as out:
        w = csv.writer(out)
        for i, line in enumerate(
            open(p / ("controls.jsonl" if batch == 1 else "reversal.jsonl"))
        ):
            x = json.loads(line)
            r = {
                key: x[key]
                for key in [
                    "trial",
                    "seed",
                    "prompt",
                    "expected_digit",
                    "p_digits_total",
                    "kl_excluding_digits",
                    "kl_from_baseline",
                ]
            }
            r.update(
                {
                    key: x[key] or "off"
                    for key in (
                        ["direction", "window"]
                        if batch == 1
                        else ["history", "question"]
                    )
                }
            )
            if batch == 2:
                r["digit"] = x["digit"]
            r["projection"] = x["projection"][-1]
            if not i:
                w.writerow(r)
            w.writerow(r.values())


if __name__ == "__main__":
    first, second = sys.argv[1:]
    export(1, Path(first))
    export(2, Path(second))
