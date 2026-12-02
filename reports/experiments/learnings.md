# Learnings

A running log of what was learned, what went wrong, why, and how it was fixed. Newest entries are at the bottom.
Experiment-specific learnings live in each experiment's subfolder; this file collects the cross-cutting ones.

## From the literature review and design stress-test (before any code)

- **TransformerLens 4.0 removed `HookedTransformer`.** The 4.0 release (Sep 2026) removed it, and the replacement
  `TransformerBridge` native model has no way to turn off biases or use shortformer positions
  ([migration guide](https://TransformerLensOrg.github.io/TransformerLens/content/migrating_to_v4.html)).
  - **Fix:** pin `transformer-lens==3.9.0`, the last 3.x release. It runs on torch 2.14.1+cu130 with Python 3.12.
- **The first grammar draft wasn't a bigram chain.** Reusing "the" and nouns in both subject and object phrases makes
  the true state hidden, so the "bigram oracle" would not be exact.
  - **Fix:** every word class has exactly one grammatical role: subject determiners {the, a}, object determiners
    {my, your}, animals as subjects, places as objects.
- **The first draft of the primary metric could be gamed.** "Positions inside a repeated sentence" selects positions
  using a hidden label, so a predictor that always copies would beat the Bayes-optimal predictor on that subset.
  - **Fix:** the masks use only the visible prefix (the posterior copy belief π_t, the grammar entropy H_t and the
    sentence count K_t). By Gibbs' inequality nothing beats Bayes on a prefix-measurable subset, and over-copying
    is measured on mask F.
- **The draft hand-crafted model's MLP had nothing to do.** If the embedding carried a one-hot word class, the
  "grammar" MLP would be linear and redundant.
  - **Fix:** embed words as 6-bit even-parity barcodes and let MLP0 recognise each word with a ReLU threshold
    (pre-activation 2 for the word itself, ≤ −2 for every other word). That is a genuinely nonlinear lookup.

## Implementation

- **Future leakage in the 1-token-induction oracle (caught before any result was used).**
  - *Symptom:* the vectorised IH oracle beat the Bayes-optimal predictor on the first-sentence mask S1
    (0.806 vs 1.342 nats). That is impossible, because no word can repeat inside a first sentence.
  - *Cause:* `np.tril_indices` returns (row, col) with row > col, and the code unpacked it as (s, t), so it
    counted *future* occurrences.
  - *Fix:* unpack as (t, s).
  - *New tests:* a loop-based reference implementation, and an exact-equality check of IH vs bigram on S1.
  - *After the fix:* L_E(IH) = 0.258 and G_IH = 0.871, which agree with the independent Monte Carlo estimate
    made during design (≈0.27 and ≈0.86).
- **The classic induction score underestimates induction with a small vocabulary.**
  - *Observation:* on repeated random words the hand-crafted induction head scored only 0.68 on the classic
    single-diagonal metric (ARENA ch. 1.2), yet it put 0.995 of its attention on valid induction targets.
  - *Cause:* with 24 words and 11-word spans, 93% of spans contain a repeated word, so each second-half token has
    several valid targets and the attention splits between them. The classic score counts only one target.
    ARENA's vocabulary has ~50k tokens, where this almost never happens.
  - *Fix:* the OOD random-repeat probe draws words *without replacement* within a span. This was done before the
    preregistration, so the registered hash is the fixed one.
- **Hand-crafted dials.**
  - With the default dials (chosen by hand from the Bayes mixture identity at π ≈ 0.85), the hand-crafted model
    reached G = 0.946 on val but over-copied (F loss 1.76 vs 1.40 for the bigram oracle).
  - Tuning the 10 dials by maximum likelihood on all val positions (Nelder–Mead, 2,000 val sequences) traded some
    E gain for less false-positive copying: A = 0.992, E = 0.279, G = 0.853, F = 1.563.
  - That is close to the 1-token-induction oracle (A 0.976, E 0.258, G 0.871, F 1.564), which is the mechanism
    the hand-crafted model implements. *(Numbers are from a development run on the val split; the final
    numbers come from `results/`.)*
- **Out-of-memory crash in the first pilot launch (no results affected).**
  - *Symptom:* four GPU training processes each committed about 3.6 GB of virtual memory (CUDA context plus
    torch DLLs). Together with the parent process and other applications on the machine, the Windows commit limit
    was reached. One worker died with `ArrayMemoryError`, and the process pool then aborted the other three
    workers, which were at step 15,750 of 20,000.
  - *Fix:*
    - `runner.train_many` now isolates failures: a failed run is logged and retried once, sequentially, after the
      pool finishes, so one crash no longer kills the other runs.
    - The pilot was relaunched with 2 workers.
    - No other torch process (bundle export, evaluation) runs while training is running.
  - *Speed:* steady-state cost is about 9 ms/step for a single process. With 4 processes sharing the GPU it was
    about 34 ms/step per process, i.e. about 8.5 ms/step overall, so the extra workers mainly add memory
    pressure rather than throughput.

## After the main results

- **"Falsified" needs precise wording.** The preregistered H1 was a conjunction: a previous-token head *and* an
  induction head. The induction half holds in most seeds; the previous-token half fails. Reporting "induction heads
  falsified" would overstate the result. The README, paper and page now say "induction-style attention emerges, but
  mostly not through the textbook wiring".
- **The literature check explains plausible causes of the alternative wiring.**
  - Canonical induction-head setups keep positions out of the residual stream (shortformer; Olsson et al. 2022,
    ARENA). Absolute positions in the stream open a pointer-arithmetic route.
  - They use long contexts; ≤ 16 tokens suppressed induction heads in 2-layer LM pretraining.
  - They avoid data shortcuts, and they use wide heads.
  - Previous-token information is often split across heads, so single-head cuts can miss it.
  - We registered a 2×2 control *before* running it (preregistration addendum 1, tag `prereg-addendum-1`) instead of
    explaining the result after the fact.
- **Preregistered thresholds can be miscalibrated even when the protocol is sound.**
  - H6b assumed a position-blind context-free ceiling of 0. A position-aware count reaches G ≈ 0.07, which is exactly
    the MLP-only model's score.
  - H6a assumed one layer cannot copy; with a rigid grammar, one layer gets most of the gain.
  - Both stay as decided (inconclusive and falsified), with the explanation reported next to them.
