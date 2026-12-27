# Reversed scales and digit choice

Run python3 controls.py here with NumPy. The table contains the 1,536 reversal readouts with replay steering off. A blank question direction means off. Each of 128 histories is evaluated under four question settings and three prompts. The script cross-checks expected digits against the existing second batch and reconstructs them from the nine stored log probabilities.

For changes u and v on the ordinary and reversed scales, A = (u − v)/2 aligns the labels and B = (u + v)/2 captures a shared digit shift. Relative to no steering, A was −0.043 for pain, +0.129 for pleasant and +0.041 for the norm-matched random direction. The nearly opposite shifts of −0.084 and +0.088 arise after subtracting random steering.

The log-odds diagnostic subtracts the log probability of digit 5, then differences the steering changes across prompts. If digit and label effects add separately, the differences for digits d and 10 − d must sum to zero. Using 10,000 joint resamples of 32 batches, the 95th percentile of the largest absolute deviation across the 12 contrasts against off was 0.51. Even the random control exceeded that width for two pairs. This retrospective check tests separability and cannot identify an internal state.

OpenAI Codex prepared this analysis with review and methodological input from Anthropic Claude Opus 5.6.
