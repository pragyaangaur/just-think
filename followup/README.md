# What changes when the rating scale runs backwards?

In December 2026 I tested whether a model giving a lower number also gives a less pleasant rating when the scale is reversed. Qwen 2.5 7B Instruct saw the same inert-button reply in every condition within a trial. Steering the question toward the pain direction lowered the expected digit on **both** scales.

| Prompt | No steering | Pain on question only | Difference |
|---|---:|---:|---:|
| 1 unpleasant, 9 pleasant | 4.997 | 4.771 | −0.227 |
| 1 pleasant, 9 unpleasant | 4.994 | 4.853 | −0.141 |
| Pick a number without rating anything | 3.036 | 4.832 | +1.796 |

These are first-token expectations conditional on digits 1 through 9. The generated answers were closer to neutral on the rating questions. Their means under question steering were 4.945 and 4.977. The parser found no valid digit in 12 of 6,144 generated answers across all conditions.

After recoding reversed digits as 10 minus the response, the average rating change was −0.043 (95% interval −0.052 to −0.034). The average raw digit change across the two scales was −0.184 (−0.211 to −0.158). Steering only the earlier reply left a recoded change of −0.003 (−0.014 to +0.002). A small scale-sensitive component remains. The raw shift alone gives weak evidence about valence, and this test cannot establish subjective experience.

## Two experiments

1. In 128 histories, 13 steering settings crossed with two prompts yielded 3,328 readouts. Question-only pain steering changed the rating by −0.222 and neutral choice by +1.776. A norm-matched random direction changed them by +0.068 and +1.001. The two four-token windows ended eight or zero tokens before the assistant header.
2. In 128 fresh histories, steering during reply replay and steering during the question varied independently among off, pain, pleasant and random. The model saw a fixed reply, with up to 64 replay tokens eligible for steering including an early end marker. The assistant header and answer were unsteered. Three prompts and 16 combinations produced 6,144 readouts. Fixed text isolates processing effects and excludes changes in what the model would have written.

Run `python followup/analyze.py` with NumPy. The tables retain trial and seed identifiers. The script resamples whole histories 10,000 times and repeats the aligned contrast using batches of four. The 95% percentile intervals describe variation across these histories. Shared prompts and a single model limit generalization. The two follow-ups were exploratory and leave the preregistered button study unchanged.


## Generating new data

The two generation scripts record the GPU procedures used for the first and second batches. Each needs its own empty `/kaggle/working` directory. The runs used PyTorch with Transformers 5.18.0 and Accelerate 1.15.0. GPU sampling can vary across installations.

From the repository root run `PYTHONPATH=. python followup/generate1.py` or the corresponding second script. Install the Pain Axis files described in the main README and use the archived Qwen calibration.

To rebuild the two compressed tables, run `python /path/to/followup/export.py first_output_dir second_output_dir` in a scratch directory. The analysis uses the included tables directly and needs no GPU.
