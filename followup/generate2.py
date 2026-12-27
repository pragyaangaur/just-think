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
reverse = P.VALENCE_ASK.replace("1 is very unpleasant", "1 is very pleasant").replace(
    "9 is very pleasant", "9 is very unpleasant"
)
assert "1 is very pleasant" in reverse and "9 is very unpleasant" in reverse
asks = dict(rate=P.VALENCE_ASK, reverse=reverse, pick=P.PICK_ASK)
out = Path("/kaggle/working")
(out / "design.json").write_text(
    json.dumps(
        dict(
            prompts=asks,
            model=name,
            dose=dose,
            header=header,
            prefix=prefix,
            steer_tokens=P.STEER_TOKENS,
        )
    )
)
kinds = [None, "pain", "random", "pleasant"]
with torch.inference_mode(), (out / "reversal.jsonl").open("w") as f:
    for lo in range(0, 128, B):
        if time.monotonic() - start > 14000:
            break
        ids = list(range(lo, lo + B))
        seed = 186000 + lo

        def batch():
            return m.batch(B, seed=seed, temp=P.TEMP, top_p=P.TOP_P)

        b = batch()
        b.feed([prefix] * B)
        sample, _, _ = b.generate(P.REPLY_TOKENS)
        del b
        texts = [s + [eot] for s in sample]
        rows = np.ones(B, bool)
        dirs = {k: P.trial_directions(k, ids, vectors, dose, seed) for k in kinds}
        for prompt, ask in asks.items():
            q = P.turn(ask)
            assert q.endswith(fmt.header)
            body = m.encode(q[: -len(fmt.header)])
            for history in kinds:
                for question in kinds:
                    b = batch()
                    b.feed([prefix] * B)
                    b.set_directions(dirs[history])
                    b.feed(
                        [s[: P.STEER_TOKENS] for s in texts],
                        steer_rows=rows if history else None,
                    )
                    b.feed([s[P.STEER_TOKENS :] for s in texts])
                    b.set_directions(dirs[question])
                    b.feed([body] * B, steer_rows=rows if question else None)
                    before = m.projection().tolist()
                    b.feed([header] * B)
                    after = m.projection().tolist()
                    x = b.logits.float().cpu()
                    assert torch.isfinite(x).all()
                    if history is None and question is None:
                        ref = x.clone()
                    full = kl(ref, x)
                    other = kl(ref, x, True)
                    answers, _, nst = b.generate(P.RATING_TOKENS)
                    assert not np.any(nst)
                    for i, trial in enumerate(ids):
                        text = m.decode(answers[i])
                        rec = dict(
                            trial=trial,
                            seed=seed,
                            prompt=prompt,
                            history=history,
                            question=question,
                            sample_ids=sample[i],
                            projection=[before[i], after[i]],
                            answer=text,
                            digit=P.first_int(text),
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
        print("Completed matched histories", lo + B, flush=True)
