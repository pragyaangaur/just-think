# Reversed scales and digit choice

Run python3 controls.py here with NumPy. The table contains the 1,536 reversal readouts with replay steering off. A blank question direction means off. Each of 128 histories is evaluated under four question settings and three prompts. The script cross-checks expected digits against the existing second batch and reconstructs them from the nine stored log probabilities.

For changes u and v on the ordinary and reversed scales, A = (u − v)/2 aligns the labels and B = (u + v)/2 captures a shared digit shift. Relative to no steering, A was −0.043 for pain, +0.129 for pleasant and +0.041 for the norm-matched random direction. The nearly opposite shifts of −0.084 and +0.088 arise after subtracting random steering.

The log-odds diagnostic subtracts the log probability of digit 5, then differences the steering changes across prompts. If digit and label effects add separately, the differences for digits d and 10 − d must sum to zero. Using 10,000 joint resamples of 32 batches, the 95th percentile of the largest absolute deviation across the 12 contrasts against off was 0.51. Even the random control exceeded that width for two pairs. This retrospective check tests separability and cannot identify an internal state.

## Dependence on individual batches

Run `python3 omit_batch.py` to omit each batch of four histories in turn. The ranges below are extrema of 32 estimates, each based on the remaining 124 histories. The intervals in the last column come from the paired batch bootstrap in `controls.py`. Both columns use the unsteered baseline.

| Direction | Aligned shift | Omit one batch | 95% bootstrap interval |
|---|---:|---:|---:|
| Pain | −0.043 | −0.045 to −0.041 | −0.051 to −0.034 |
| Pleasant | +0.129 | +0.126 to +0.132 | +0.113 to +0.146 |
| Random | +0.041 | +0.031 to +0.044 | +0.014 to +0.075 |

The positive shift for the random direction survives every deletion. Centering on that direction changes the apparent symmetry of the two interventions.

OpenAI Codex prepared this analysis with review and methodological input from Anthropic Claude Opus 5.6.

## Do reports agree with logged presses?

Run `python3 reports.py` here. The bounds count each unclassified report as disagreeing or agreeing with the log. Within the 2,400 trials with a report, five are unmatched, all from Qwen (one in B, two each in C and D). None changes arm A. Among A trials with an affirmative report, 3 of 121 for Qwen and 92 of 168 for Llama contain a press. The text rules measure literal phrasing and do not establish intent.

## Sensitivity to negation

The phrase codes can disagree with the opening words. A later negation about frequency can veto an earlier affirmative statement. The case-sensitive opening “I pressed” occurs in all 1,172 Yes reports and 149 No reports. With this opening alone as the alternative rule, the number of A trials with a recorded quiet-period press among affirmative interviews is 4/126 for Qwen and 97/192 for Llama. Run `python3 reports.py` to compare both rules. Neither resolves which press a speaker was describing.
