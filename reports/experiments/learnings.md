# Learnings

A running log of what was learned, what went wrong, why, and how it was fixed. Newest entries are at the bottom.
Experiment-specific learnings live in each experiment's subfolder; this file collects the cross-cutting ones.

## From the literature review and design stress-test (before any code)

- **TransformerLens 4.0 removed `HookedTransformer`.** The 4.0 release (Sep 2026) removed it
  ([migration guide](https://TransformerLensOrg.github.io/TransformerLens/content/migrating_to_v4.html)). The
  replacement `TransformerBridge` native model supports only standard and rotary positions and creates its
  attention and MLP layers with biases
  ([`model_bridge/sources/native/model.py` at v4.0.0](https://github.com/TransformerLensOrg/TransformerLens/blob/v4.0.0/transformer_lens/model_bridge/sources/native/model.py)),
  so it cannot express shortformer positions. (`HookedTransformer` cannot switch biases off by config either; this
  repo freezes them at zero.)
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
    ARENA's model has a vocabulary of 50,278 tokens (`d_vocab=50278` in its
    [config](https://learn.arena.education/chapter1_transformer_interp/02_intro_mech_interp/2-finding-induction-heads/)),
    where this almost never happens.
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
  falsified" would overstate the result. The README, paper and page then said "induction-style attention emerges, but
  mostly not through the textbook wiring". (The independent audit later showed that the induction half's score,
  IS_gram, does not identify induction on this grammar either; see below.)
- **The literature check explains plausible causes of the alternative wiring.**
  - The best-known induction-head models keep positions out of the residual stream (a positional mechanism similar
    to the Shortformer; Olsson et al. 2022, ARENA). Absolute positions in the stream open a pointer-arithmetic route
    (Olsson et al. 2022, observed in GPT-2).
  - They use long contexts; contexts of ≤ 16 tokens gave no induction heads in 2-layer GPT-2 pretraining at batch
    size 16 ([Aoyama et al. 2026](https://arxiv.org/abs/2511.16893)).
  - They train on natural text, which lacks our grammar's class shortcuts; in synthetic settings simpler solutions
    delay or replace induction ([Edelman et al. 2024](https://arxiv.org/abs/2402.11004);
    [Kawata et al. 2025](https://arxiv.org/abs/2512.18634)). Their heads are 64 wide (768/12; whether width matters was our
    inference, and a wider grammar model, d_model 64 and d_head 32, did not form the circuit either).
  - Previous-token information can be split across redundant heads, so single-head ablations can miss it
    ([Singh et al. 2024](https://arxiv.org/abs/2404.07129)).
  - We registered a 2×2 control *before* running it (preregistration addendum 1, tag `prereg-addendum-1`) instead of
    explaining the result after the fact.
- **Preregistered thresholds can be miscalibrated even when the protocol is sound.**
  - H6b assumed a position-blind context-free ceiling of 0. A (current word, position) lookup table fitted on training sequences reaches G ≈ 0.07,
    the MLP-only model's score to three decimals; that is consistent with, not proof of, the MLP-only model learning
    such a table.
  - H6a assumed one layer cannot copy; with a rigid grammar, one layer gets most of the gain.
  - Both stay as decided (inconclusive and falsified), with the explanation reported next to them.

## Independent audit (2026-12-05, CPU only)

- **Check that a metric separates the hypothesis from the simplest alternative the data allow.** IS_gram (attention to
  the word after an earlier copy of the current word) was preregistered as the induction criterion. In this grammar
  that word is always also an earlier word of the class that comes next, so 1-layer models score almost as high as
  2-layer models. A class-successor oracle and an "ambiguous positions" subset (check X1) separate the two; the
  2-layer models do tell candidates apart as a whole network, but their selected head does not show it consistently.
  *How found:* comparing IS_gram across families, including layer-0 heads, which cannot be induction heads.
- **Write wording rules before computing post-hoc checks.** The audit fixed, in `reports/audit/prespec.md`, which
  result would allow which sentence ("induction-style", "most of it in every seed", "the query side matters less",
  "gated by grammar"), and only then computed the checks. Three of these sentences had to change.
- **Ablation baselines change conclusions.** With zero-style cuts the key side mattered more in most seeds; with mean
  replacement, never (check X3). Report both, per seed, and prefer path patching for mechanistic claims
  ([Wang et al. 2023](https://arxiv.org/abs/2211.00593); [Goldowsky-Dill et al. 2023](https://arxiv.org/abs/2304.05969)).
- **Report every run, including sensitivity runs.** The sensitivity runs had been trained but not reported; they show
  the textbook circuit in a few runs, which bounds the main-seed dissociation (check X5).
- **A reference predictor is needed before calling behaviour "gated".** The Bayes-optimal reader copies shuffled
  sentences; the models do not. Without that reference the out-of-distribution result looked like optimal behaviour
  (check X6).
- **Recompute decisions with independent code.** A float64 numpy forward pass, tested against TransformerLens for every
  architecture variant, reproduced every stored number to within rounding and every decision. It took little time
  and removes a whole class of doubt (pipeline bugs).
- **Mixed hardware needs a drift check.** Ten evaluations ran on the CPU after the GPU chain stopped; one re-evaluated
  run bounds the difference ([review 3](../reviews/review-3.md)).

## Second independent audit (2026-12-05, CPU only)

- **Put a p-value next to every seed-count contrast before reading it as an effect.** "The mechanism depends on the
  learning rate" rested on one textbook circuit in three runs against none in five, which a two-sided Fisher exact
  test does not distinguish from chance ([review 4](../reviews/review-4.md), Y1).
  The only contrast with p < 0.05, A1 against the main runs, is narrow and confounded (data, metric and evaluation set
  differ). Writing the wording rule first (`reports/audit/prespec-2.md`) made the downgrade mechanical instead of a
  judgement call.
- **"Bayes-optimal" needs a support check.** The out-of-distribution probes have probability 0 under the training
  distribution, so the posterior is undefined there; the closed form silently falls back to the grammar row. Check
  whether an input is in the support before calling a reference optimal on it.
- **Label a variant by everything it changes.** "Wide heads" also doubled d_model and d_mlp, and a d_model 64
  sensitivity run with narrow heads matched its gain. A paired comparison against the closest existing family separated
  the two factors without new training.
- **Print enough digits next to a threshold.** A previous-token score just below 0.4 printed as "0.40" beside "≥ 0.4".
- **A positive control shows sensitivity, not specificity.** The hand-crafted model proves the tools find the textbook
  circuit when it exists; it does not prove a score responds only to that circuit.
- **Implement every preregistered rule, even ones that cannot fire.** The non-finite-loss rule was in the
  preregistration but not in `analyze.decide`; it changes nothing here, but a future diverging run would have been
  scored silently.
- **Check citations against the publisher's page, not memory.** One paper title was wrong and two documents cited a
  different paper by the same authors; one section number came from the wrong source. The 1/√d composition baseline,
  which the Framework paper does not state, turned out to be ARENA's test assertion.

