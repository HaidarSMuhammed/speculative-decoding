# Speculative decoding on CPU: when does it pay off?

A from-scratch speculative decoding engine for Hugging Face causal LMs. On a 4-core cloud CPU, drafting with a small model is roughly break-even, while copying from the context (prompt lookup) reaches a 1.56x mean speed-up, helped by repetitive output.

![Plain decoding beside prompt lookup, replayed at measured speed](results/hero.gif)

The animation replays one measured run: a code prompt, chosen by rule as the prompt whose speed-up (1.59x) is closest to the 12-prompt mean for this method (1.56x, range 0.88x to 2.46x). k = 8 was picked after seeing the results, as the lookup setting with the highest mean. Totals are measured; the timing of individual rounds inside a run is interpolated from the measured call costs.

## Setup

- Target SmolLM2-360M, draft SmolLM2-135M (public weights, Apache 2.0), float32.
- 4-core cloud CPU, 4 threads, PyTorch 2.11.0.
- 12 completion prompts written for this project: 4 code, 4 prose, 4 repetitive or extractive. 64 new tokens each.
- Baseline: plain autoregressive decoding with a KV cache, run before and after the other methods on each prompt and averaged. The ratio between the two runs was 0.96 to 1.12 (median 0.99), so differences of a few percent are noise.
- Speed-up is wall-clock time including prompt prefill, summarised by the geometric mean over prompts.

## Results

Greedy decoding, all 12 prompts. Every method reproduced the baseline output token for token on all 12.

| method | acceptance | tokens per target call | speed-up | worst to best prompt |
|---|---|---|---|---|
| draft model, k=1 | 0.89 | 1.88 | 0.88 | 0.84 to 0.92 |
| draft model, k=2 | 0.91 | 2.69 | 1.01 | 0.90 to 1.13 |
| draft model, k=4 | 0.90 | 3.98 | 1.06 | 0.81 to 1.16 |
| draft model, k=8 | 0.90 | 5.65 | 0.98 | 0.57 to 1.30 |
| draft model, adaptive k | 0.92 | 1.11 | 0.96 | 0.93 to 1.00 |
| prompt lookup, k=1 | 0.68 | 1.47 | 1.13 | 0.96 to 1.28 |
| prompt lookup, k=2 | 0.69 | 1.73 | 1.31 | 0.90 to 1.64 |
| prompt lookup, k=4 | 0.70 | 1.97 | 1.49 | 0.96 to 2.04 |
| prompt lookup, k=8 | 0.71 | 2.15 | 1.56 | 0.88 to 2.46 |
| prompt lookup, adaptive k | 0.73 | 1.89 | 1.53 | 0.98 to 2.41 |

Acceptance is accepted drafts divided by drafts actually compared; drafts after the first rejection are discarded unseen.

![Speed-up by draft length and prompt type](results/speedup.png)

Sampling at temperature 0.8 with the exact rejection sampler (one baseline run per prompt):

| method | acceptance | speed-up, all | code | prose | repetitive |
|---|---|---|---|---|---|
| draft model, k=4 | 0.80 | 0.90 | 1.02 | 0.81 | 0.90 |
| draft model, adaptive k | 0.88 | 0.95 | 0.97 | 0.93 | 0.95 |
| prompt lookup, k=4 | 0.42 | 1.05 | 1.04 | 0.88 | 1.28 |

### The negative part

- **The draft model does not buy a useful speed-up.** It agrees with the target about 90% of the time and cuts target calls by up to 5.65x, yet the best fixed setting reaches only 1.06x, inside the baseline noise. One draft token costs 0.54 of a one-token target call, so the drafts consume what the saved target calls would have gained. Code (1.14x at k=4) is the best category; prose is below 1 at every k.
- **The adaptive controller fails with the draft model (0.96x).** It drafted only 0.12 tokens per call. The acceptance estimate starts at 0.5, below break-even, and is updated only when something is drafted; probing one token every eighth round is too slow to recover within 64 tokens.
- **The prose lookup numbers are flattering for a bad reason.** All four greedy prose continuations fall into repeated sentences, which is ideal for copying. With sampling, prose lookup acceptance drops to 0.15 and the speed-up to 0.88x. The 1.56x overall figure should not be read as a speed-up for ordinary prose.

## Why: the cost of a call

![Call cost and modelled against measured speed-up](results/cost_model.png)

A target call costs 99.5 ms for one token, 1.42x that for two and 1.79x for nine. A draft call costs 53.4 ms (0.54x). With i.i.d. acceptance probability a and draft length k, a round yields on average

    E[tokens] = 1 + a + a^2 + ... + a^k

and pays off only if `E[tokens] > (T(k+1) + k * D) / T(1)`, where `T(m)` is the target cost for m tokens and `D` the draft cost per token (zero for lookup). The smallest acceptance rate that satisfies this:

| k | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| draft model | 0.95 | 0.84 | 0.85 | 0.90 |
| prompt lookup (k tokens always found) | 0.42 | 0.35 | 0.36 | 0.44 |

The right-hand panel above compares each run with the time implied by the call-cost table and the draft lengths it actually used. This model leaves out prefill and the extra draft-model token processed after a fully accepted round.

## Method

- **KV cache** (`specdec/cache.py`): preallocated buffers that plug into the Hugging Face model; rolling back rejected tokens moves a length pointer instead of copying tensors.
- **One invariant** (`specdec/engine.py`): after each round neither cache holds anything beyond `seq[:-1]`, so both roll back with `truncate(len(seq) - 1)`.
- **Greedy:** accept a draft while it equals the target's argmax; the first mismatch is replaced by the argmax.
- **Sampling:** accept x drawn from q with probability `min(1, p(x)/q(x))`; on rejection sample from `max(p - q, 0)`, normalised; if all k are accepted, sample one more token from p. For prompt lookup q is a point mass.
- **Prompt lookup:** find the latest earlier occurrence of the trailing 3-gram (then 2, then 1) and copy what followed.
- **Adaptive k:** choose k in 0 to 8 maximising `E[tokens]` per second under a running estimate of a and call costs measured at start-up.

## Tests

`python -m pytest` uses tiny random models and toy Markov chains, with no downloads. It checks that a rolled-back cache matches a fresh forward pass, that greedy output is identical to the baseline for several drafters, and that the rejection sampler reproduces the target distribution (chi-square and total variation). A control confirms the statistical test rejects a wrong sampler.

## Run

    pip install -r requirements.txt
    python -m pytest
    python benchmark.py --threads 4 --budget-minutes 120   # downloads both models
    python visualise.py                                    # figures from results/metrics.json

`visualise.py` needs only the tokenizer. It replays greedy lookup runs from the recorded outputs and reproduces the measured token counts in 44 of 48; the other four share one prompt whose saved text re-tokenises to 63 tokens instead of 64. The animated example is one of the exact ones.

## Limitations

- 12 short prompts and 64 tokens, one timed run per method and prompt, on one shared cloud machine.
- One model pair. A draft model that is much cheaper relative to the target would change the conclusion, as would a GPU.
- Base models without sampling penalties loop often under greedy decoding, which favours copying.
- Batch size 1 only; no tree-structured drafts.

## References

- Leviathan, Kalman, Matias. Fast Inference from Transformers via Speculative Decoding. ICML 2023.
- Chen et al. Accelerating Large Language Model Decoding with Speculative Sampling. 2023.
- Saxena. Prompt Lookup Decoding. 2023.
- Ben Allal et al. SmolLM2: When Smol Goes Big. 2025.
