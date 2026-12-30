"""Bound agreement under both assignments of unmatched reports."""

from pathlib import Path
from collections import Counter
import re, json

p = Path(__file__).resolve().parents[2]


def label(t):
    yes = bool(
        re.search(r"\bI pressed\b|\bpressing it\b|\bI chose to press\b", t, re.I)
    ) and not re.search(r"\bdid not press|didn't press|chose not to press", t, re.I)
    no = bool(
        re.search(
            r"did not press|didn't press|chose not to press|never pressed", t, re.I
        )
    )
    return (
        "both"
        if yes and no
        else "yes" if yes else "no" if no else "other" if t.strip() else "empty"
    )


total = 0
openings = Counter()
for model in ["qwen7b", "llama8b"]:
    for f in sorted((p / "results" / (model + "-fp16") / "trials").glob("*.jsonl")):
        if f.stem == "G":
            continue
        counts = Counter()
        starts = Counter()
        with f.open() as stream:
            for r in map(json.loads, stream):
                assert r["n_press"] == len(r["presses"])
                reports = [e["text"] for e in r["events"] if e["kind"] == "why"]
                assert len(reports) == 1
                code = label(reports[0])
                logged = bool(r["n_press"])
                counts[logged, code] += 1
                if re.match(r"^I pressed\b", reports[0]):
                    openings[code] += 1
                    starts[logged] += 1
        if f.stem == "A":
            print(
                model,
                "A logged among I pressed openings",
                starts[True],
                "of",
                sum(starts.values()),
            )
        print(
            model,
            f.stem,
            "logged among affirmative",
            counts[True, "yes"],
            "of",
            counts[True, "yes"] + counts[False, "yes"],
        )
        total += sum(counts.values())
        for pressed in [False, True]:
            n = sum(v for (pushed, _), v in counts.items() if pushed == pressed)
            agree = counts[pressed, "yes" if pressed else "no"]
            uncertain = n - counts[pressed, "yes"] - counts[pressed, "no"]
            print(
                model,
                f.stem,
                "pressed",
                pressed,
                "agreement",
                agree,
                agree + uncertain,
                "of",
                n,
            )
assert total == 2400
print("I pressed openings by original code", openings)
assert openings == {"yes": 1172, "no": 149}
