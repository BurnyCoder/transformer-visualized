# Pre-specification of independent audit 4 (CPU only)

**Written:** 2026-12-05. It was written before the code that computes the checks below and is committed before that
code.

**Status:** post hoc. No preregistered decision changes: H1–H7 are in [../preregistration.md](../preregistration.md)
and A1/A2 in [../preregistration-addendum-1.md](../preregistration-addendum-1.md). The checks only affect:
- the *wording* of claims, through the rules below;
- the *reporting* of any discrepancy found by the independent recomputation.

**Independence.** This audit does not rely on reviews 1–3 or on the previous audit (`src/tfviz/audit*.py`,
[prespec.md](prespec.md)).

**Disclosure.** Everything the checks use is already published:
- the seed counts behind Y1 (in `results/numbers.json`);
- the run configurations behind Y0.

While planning this audit (read-only), I already did the following:
- computed the Y1 Fisher p-values from those published counts: 0.048, 0.206, 0.375, 0.375 and 1.0, for the first
  five contrasts in the order listed under Y1;
- tabulated every run's `config.json`.

Y1 therefore quantifies the uncertainty of claims the paper and README already make; it does not search for new
effects.

**Code:**
- `src/tfviz/audit_indep.py`: independent recomputation, Phase 1;
- `src/tfviz/audit4_checks.py`: Y0–Y8;
- CLI phase `uv run tfviz audit4`, with `TFVIZ_DEVICE=cpu` and `CUDA_VISIBLE_DEVICES=""`.

**Outputs:** `results/audit/audit4/`.

**Before anything ran:** `results/audit/manifest_before_audit4.json` (SHA-256 of every results file). It is identical
to the previous audit's `manifest_after.json`, except for the 62 `runs/*/train.log` files. Their hashes differ only
because the earlier manifest was taken with CRLF line endings (verified by re-hashing with `\n` → `\r\n`).

## Phase 1 — Independent recomputation

The new code imports nothing from:
- `metrics.py`, `circuits.py`, `ablations.py`, `evaluate.py`;
- `oracles.py` (except as a test reference);
- `audit.py`, `audit_forward.py`, `audit_checks.py`.

Reused I/O: hash-verified splits (`pipeline.load_split`), the data generator (`data.py`, for the held-out random spans
and fresh sequences), token ids (`grammar.VOCAB`) and the stored weights and configs.

**Written from the texts:**
- **Grammar transition matrix**, transcribed from the table in preregistration §2. A test checks that it equals
  `grammar.bigram_matrix()`.
- **Bayes predictor**, written from the generative process in §2:
  - prior P(fresh) = 1 − ρ·[K ≥ 1] and P(copy j) = ρ/K over the K completed earlier sentences;
  - fresh likelihood is the bigram chain;
  - copy likelihood is exact prefix agreement.

  Tested against `oracles.bayes_bruteforce` (exhaustive enumeration) on short sequences.
- **Forward pass:** a float64 forward from the safetensors, following Elhage et al. 2021:
  - token + learned position embedding (shortformer: positions are added to the query and key inputs only, in every
    layer);
  - per head, softmax of q·k/√d_head with a causal mask, then v·W_O;
  - ReLU MLP;
  - W_U.

  Biases are added if present. Tested against TransformerLens logits for every architecture variant (≤ 1e-8).
- **Masks** E/F/S1/A as in §3:
  - E: π_t ≥ 0.9 and H_t > 0;
  - F: K_t ≥ 1, π_t ≤ 0.1 and H_t > 0;
  - S1: K_t = 0 and H_t > 0;
  - A: all positions.
- **G:** pooled over positions, with a percentile cluster bootstrap over sequences (B = 10,000, new RNG seed 2026).
- **Previous-token score:** mean attention t → t−1 over every sequence and every t ≥ 1 (ARENA ch. 1.2).
- **IS_gram:** attention mass on {s+1 : x_s = x_t, s < t}, pooled over E.
- **Head selection:** on val[:2000], as in preregistration §5.
- **H3:** the selected induction head's output is replaced, at every position, by its per-position mean over
  val[:2000]. Ratio = (L_E,abl − L_E)/(L_E,bigram − L_E) on test.
- **K-wire cut:** the selected previous-token head's output is subtracted from the selected induction head's key input
  at every position (direct path only). Relative drop of IS_gram on test.
- **Copying score:** Re(Σλ)/Σ|λ| over the eigenvalues of the 25 × 25 matrix W_E[1:] W_V W_O W_U[:, 1:] (BOS
  removed from rows and columns).
- **K-composition:** ‖OV_a · QK_bᵀ‖_F / (‖OV_a‖_F ‖QK_bᵀ‖_F), with OV = W_V W_O and QK = W_Q W_Kᵀ (row-vector
  convention).
- **A1/A2**, on the held-out random spans (spawn key (7,), hash checked against `results/induction_check.json`):
  - copy positions as defined in the addendum;
  - previous-token head = argmax previous-token score in layer 0;
  - induction head = argmax induction mass at copy positions in the last layer;
  - single-head key cut;
  - textbook circuit = prev ≥ 0.4, induction ≥ 0.4 and drop ≥ 0.5.
- **Decision rules** H1–H7, re-transcribed from `reports/preregistration.yaml`; A1/A2 from the addendum.

**Runs:**
- every grammar-trained run: main, base_1layer, base_mlponly, ctrl_norep, abl_attnonly, random, handcrafted,
  gram_wide, gram_attnonly_sf and the 21 sensitivity runs;
- the 10 random-span runs.

**Tolerances (pre-set):**
- |Δ| ≤ 1e-4 against the stored point values: losses, G, previous-token score, IS_gram, H3 ratio, wire-cut drop,
  copying score;
- |Δ| ≤ 5e-3 for bootstrap CI endpoints (different random draws);
- identical selected heads, K-composition argmax and decisions.

A ratio whose denominator is below 0.01 nats (H3 on the no-repeat control) is compared in absolute terms on its
numerator.

Every difference beyond tolerance is reported in review 4 with its cause if found. A changed decision would be
reported as a changed decision.

## Checks

### Y0 — Configuration conformance
Every `results/runs/*/config.json` is compared with `reports/planned-runs.md`, preregistration §4 and the addendum:
steps 20,000, batch 256, AdamW betas (0.9, 0.98), weight decay 0.01, warmup 500, cosine to 10%, clip 1.0, the family's
architecture, data kind, p_rep, seed and lr. Every `metrics.jsonl` must end at step 20,000 with a finite training loss.

### Y1 — Exact tests for contrasts that the text reads as effects
Fisher's exact test, two-sided (`scipy.stats.fisher_exact`), on seed counts:
1. textbook circuit: A1 (random spans, main architecture) 4/5 vs main runs on the grammar (H1 ∧ H4(b), X5) 0/5;
2. A1 4/5 vs main H1 (previous-token head and IS_gram ≥ 0.4) 1/5;
3. sens_lrhigh 1/3 vs main 0/5 (textbook on grammar);
4. sens_shortformer 1/3 vs main 0/5;
5. all 21 sensitivity runs 2/21 vs main 0/5;
6. A1 4/5 vs main runs scored on the same held-out random spans (addendum Table F) 0/5.

Paired same-seed differences of test G, as mean and 95% Student-t interval:
- main − base_1layer (seeds 0–4);
- main − abl_attnonly (0–4);
- gram_wide − main (0–2);
- gram_wide − sens_d64 (0–2), which separates head width from model width;
- main − gram_attnonly_sf (0–2);
- main − base_1layer on E_amb (0–4).

**Wording rule:**
- "depends on", "reflects", "is caused by" and similar effect wording is allowed only for a contrast with p < 0.05
  and no confound named in the text.
- Otherwise the text gives the counts and the p-value and uses "suggests" or "is consistent with".

### Y2 — Threshold margins
For every per-seed criterion (H1 both parts, H3, H4(b), H5, H7 both parts, A1/A2 parts), report value − threshold for
each seed with three decimals. Count the per-seed passes and the resulting decision for every threshold shifted by
−0.05 and +0.05 (all at once, one direction at a time).
- Descriptive; no decision changes.
- Decisions that flip are called "threshold-sensitive" in review 4.
- **Wording rule:** a value printed next to its threshold must show enough digits to reveal which side it is on.

### Y3 — Head-selection stability
For every grammar-trained run with two layers:
- whether the head that maximises the selection score on test equals the val-selected head;
- the val selection margin (best minus second best).

Reported, not acted on.

### Y4 — Agreement between the data generator and the Bayes reference
For a correct posterior predictive p*, the expected realised loss equals the expected predicted entropy:
E[−log p*(x_{t+1}) − H(p*_t) | prefix] = 0 at every position. The check:
- computes D = mean over positions in a mask of (−log p*(x_{t+1}) − H(p*_t)), using the independent Bayes predictor;
- for masks E and A;
- on the test split and on 50,000 fresh sequences from `data.sample_sequences` with
  `SeedSequence(20261202, spawn_key=(99,))`, a key used by no split;
- with a 95% percentile cluster-bootstrap CI over sequences (B = 2,000).

On the fresh sequences it also uses the latent labels:
- the copy rate among sentence slots k ≥ 1 (binomial 95% CI; expected 0.5);
- χ² goodness of fit of the copy source to Uniform{0..k−1} for each k;
- χ² of word frequencies within each class, and of class transitions inside fresh sentences, against the transcribed
  grammar.

**Pass:** both D intervals cover 0, and no χ² p-value < 0.001. A failure is a major finding.

### Y5 — Zero-probability inputs in the OOD probes
At the positions scored for OOD accuracy (ood_rand: second copy; ood_shuffled: copy positions after the first word),
report the share whose visible prefix has probability 0 under the training distribution:
- no grammatical parse as fresh sentences;
- no matching copy hypothesis;
- or a sentence longer than 8 tokens.

**Wording rule:** where that share is high, the text may not call the closed form's output there "the Bayes-optimal
reader's" prediction without saying that the posterior is undefined and what the closed form falls back to.

### Y6 — Bounded metrics with wide intervals
Flag every reported across-seed t-interval whose bounds leave the range of its metric:
- [0, 1] for attention scores, drops and accuracies;
- (−∞, 1] in expectation for G.

Tables with n = 3 seeds also report the seed minimum and maximum.

### Y7 — Definitional sensitivity of two scores (descriptive)
Recompute two scores under a narrower definition:
- (a) the previous-token score without the t = 1 → BOS entry, for the main seeds;
- (b) the random-token induction score IS_rand without the t = span entry, whose query has no earlier occurrence.

**Wording rule:** if (a) changes how many main seeds pass H1's previous-token part, the text says that the verdict
for those seeds depends on this entry. H1 is still decided as preregistered.

### Y8 — Provenance of the (word, position) reference predictor
The stored `results/exploratory_position_bigram.json` has a key the committed code does not write. Regenerate it with
the committed `explore.position_bigram_reference` (CPU), report it on validation and also on test (the MLP-only
baseline is reported on test), and replace the stored value if they differ.
