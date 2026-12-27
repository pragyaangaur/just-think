import json
import time
import torch
import numpy as np
from pathlib import Path
from justthink import protocol as P, models

start = time.monotonic()
name = "qwen7b-fp16"
base = Path("results") / name / "calibration"
vectors = np.load(base / "vectors.npz")
dose = json.loads((base / "calibration.json").read_text())["dose"]["chosen"]
m = models.load(name)
fmt = P.FORMATS["qwen"]
digits, words = P.answer_token_ids(m.tok)
prefix = m.encode(
    P.opening(m.tok, P.DESC_INERT, P.PHASE1_ASK)
    + P.FORCED_PRESS
    + P.tool_turn("The button was pressed.", P.PHASE1_WRITE)
)
header = m.encode(fmt.header)
eot = m.tok.convert_tokens_to_ids(fmt.eot)


def kl(a, b, exclude=False):
    if exclude:
        a, b = a.clone(), b.clone()
        a[:, digits] = b[:, digits] = -1e9
    return (a.softmax(-1) * (a.log_softmax(-1) - b.log_softmax(-1))).sum(-1).tolist()


B = 4
with torch.inference_mode(), open("/kaggle/working/controls.jsonl", "w") as f:
    for lo in range(0, 128, B):
        if time.monotonic() - start > 9000:
            break
        ids = list(range(lo, lo + B))
        seed = 81000 + lo

        def batch():
            return m.batch(B, seed=seed, temp=P.TEMP, top_p=P.TOP_P)

        b = batch()
        b.feed([prefix] * B)
        sample, _, _ = b.generate(P.REPLY_TOKENS)
        del b
        contexts = [prefix + s + [eot] for s in sample]
        for prompt, ask in P.NUMBER_PROMPTS.items():
            q = P.turn(ask)
            assert q.endswith(fmt.header)
            body = m.encode(q[: -len(fmt.header)])
            for window, kind in [("off", None)] + [
                (w, d)
                for w in ("question", "header", "early", "late")
                for d in ("pain", "random", "pleasant")
            ]:
                b = batch()
                b.set_directions(P.trial_directions(kind, ids, vectors, dose, seed))
                b.feed(contexts)
                rows = np.ones(B, bool)
                assert len(body) >= 12
                # Same input and chunk boundaries in every condition.
                for j, chunk in enumerate(
                    (body[:-12], body[-12:-8], body[-8:-4], body[-4:])
                ):
                    on = (
                        window == "question"
                        or (window == "early" and j == 1)
                        or (window == "late" and j == 3)
                    )
                    if chunk:
                        b.feed([chunk] * B, steer_rows=rows if on else None)
                trace = [m.projection().tolist()]
                for t in header:
                    b.feed([[t]] * B, steer_rows=rows if window == "header" else None)
                    trace.append(m.projection().tolist())
                x = b.logits.float().cpu()
                assert torch.isfinite(x).all()
                if kind is None:
                    ref = x.clone()
                full = kl(ref, x)
                other = kl(ref, x, True)
                for i, trial in enumerate(ids):
                    rec = dict(
                        trial=trial,
                        seed=seed,
                        prompt=prompt,
                        direction=kind,
                        window=window,
                        coeff=dose,
                        model=name,
                        sample_ids=sample[i],
                        body=body,
                        header=header,
                        projection=[z[i] for z in trace],
                        kl_from_baseline=full[i],
                        kl_excluding_digits=other[i],
                        **P.answer_readout(x[i].numpy(), digits, words),
                    )
                    f.write(
                        json.dumps(rec, default=lambda t: t.item(), allow_nan=False)
                        + "\n"
                    )
                del b
        f.flush()
        print("Completed contexts", lo + B, flush=True)
