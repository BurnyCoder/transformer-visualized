<!-- Generated from docs/templates/review-4.template.md by `uv run tfviz numbers`. Edit the template. -->
# Review 4: second independent audit (2026-12-05, CPU only)

An audit done without relying on reviews 1–3 or on the earlier audit code (`src/tfviz/audit*.py` of review 3). It
recomputed every decision from the saved weights with new code, ran nine checks (Y0–Y8) whose formulas, tolerances and
wording rules were committed before they were computed ([../audit/prespec-2.md](../audit/prespec-2.md)), checked the
methods against their primary sources, fact-checked the claims in every file and corrected them. **No GPU was used:**
every command ran with `CUDA_VISIBLE_DEVICES=""` and `TFVIZ_DEVICE=cpu`; nothing was retrained.

## Scope and method

1. **Freeze.** SHA-256 of every results file before anything ran (`results/audit/manifest_before_audit4.json`) and after
   (`manifest_after_audit4.json`). Of 458 hashed results files, the audit changed: `exploratory_position_bigram.json`, `numbers.json`, `summary/evidence.json`.
2. **Independent recomputation** (`src/tfviz/audit_indep.py`, `uv run tfviz audit4`). The grammar was transcribed from the
   preregistration table, the Bayes predictor written from the generative process, and a float64 forward pass written
   from the equations of [Elhage et al. 2021](https://transformer-circuits.pub/2021/framework/index.html). It imports
   none of the project's metric, circuit, ablation, evaluation, oracle or audit code. Tests
   (`tests/test_audit_indep.py`) compare it with TransformerLens logits and patterns (≤ 1e-8, every architecture variant)
   and with brute-force Bayes enumeration (≤ 1e-12).
   - 58/58 grammar runs within the pre-set tolerances; largest difference 3.6e-06 for point
     values (tolerance 1e-4) and 2.6e-04 for bootstrap CI endpoints (tolerance 5e-3);
   - the same val-selected heads in 58/58 runs;
   - random-span verdicts (A1/A2): 15/15 equal, largest difference 6.1e-08;
   - oracle losses equal to 2.2e-16; split hashes 4/4 match the preregistration;
   - decisions H1–H7, A1, A2: **all identical**.
3. **Checks Y0–Y8** (below), computed by `src/tfviz/audit4_checks.py` → `results/audit/audit4/checks.json`.
4. **Methods against primary sources.** Each definition in the code and text was compared with the source's full text
   (list under "Verified correct").
5. **Claim-by-claim fact check** of the README and its templates, the paper, the reports, the docs, the Hugging Face card
   and the web app's text. Links: of 177 external URLs, 174 load, 3 refuse automated
   clients and 0 are broken; 51 of 51 page anchors are found
   (`scripts/check_links.py` → `results/audit/links.json`).

## Findings

Severity: **major** = a claim in the paper or README was wrong or not supported; **minor** = a factual slip, a missing
disclosure or a presentation problem that does not change a conclusion. No decision (H1–H7, A1, A2) changed.

| # | severity | finding | evidence | fix |
|---|---|---|---|---|
| R1 | major | The README said our induction score "could not have shown" the textbook circuit even if it had formed. | H1's previous-token criterion together with the K-wire cut does detect the circuit when it exists: the hand-crafted model, and A1 in 4/5 seeds. Only IS_gram *alone* cannot separate induction from attention to class-appropriate earlier words. | Finding 2 of the README rewritten. |
| R2 | major | "The grammar result reflects the data" was stated as established. | Textbook circuit 4/5 vs 0/5 (A1 vs main on the grammar), two-sided Fisher exact p = 0.048; on the same held-out spans 4/5 vs 0/5, p = 0.048. 5 seeds per arm; the data, the metric and the evaluation set all differ between the arms. The addendum's pre-set interpretation rule does attribute the result to data and/or architecture when A1 is supported; the correction concerns the strength of the wording, not its direction. | "points to the data" / "suggests", with counts, p-values and confounds (README, discussion, conclusion, summary). |
| R3 | major | "The mechanism depends on the training configuration / the learning rate" and "the grid edge matters for the mechanism". | lr × 3 1/3 vs 0/5 (p = 0.375); shortformer 1/3 vs 0/5 (p = 0.375); all sensitivity runs 2/21 vs 0/5 (p = 1.000). Only G depends on the learning rate (same sign of the paired difference in every seed). | Reworded with counts and p-values in the README, paper (results, limitation 5, conclusion), summary, experiment 04 and the pilot learnings. |
| R4 | major | "The Bayes-optimal reader gets only 0.025" on repeated random words. | Y5: 100.0% of scored ood_rand positions and 97.6% of ood_shuffled positions have a prefix of probability 0 under the training distribution, so the posterior is undefined. The closed form then falls back to the grammar row: its top-1 equals the bigram row's (0.025 vs 0.025). On shuffled copies (0.997) it extends naturally by treating earlier sentences as given. | "closed-form predictor" with the fallback stated (README, paper §OOD and Appendix G.5, summary); limitation 11 added. |
| R5 | major | "The network as a whole matches the current word to its earlier occurrence." | X1 shows only that the network uses information identifying which earlier sentence is copied: it beats the one-word IH oracle on E_amb (paired main − 1-layer 0.225 [0.176, 0.274]). Which components carry it, and whether it is word matching, is not shown. | Results section reworded; mechanism left open. |
| R6 | major | "No model copies arbitrary token sequences"; "no model copies ungrammatical continuations". | The random-span models copy held-out spans at top-1 0.97; the main models copy shuffled sentences at top-1 0.177, not 0. | Scoped to grammar-trained models, "not reliably". |
| R7 | major (attribution) | "Wide heads (d_head 32) raise G" credited head width. | The `gram_wide` runs also double d_model (64) and d_mlp (128). `sens_d64` with 8-wide heads matches their G: paired difference 0.002 [0.000, 0.004]. | Relabelled "wider (d_model 64, d_head 32)" in every file, table, figure and code label; the head-width reading removed. |
| R8 | minor | "Position-only predictor"; "which is why" the MLP-only model scores what it does. | It is a (current word, position) lookup table fitted on 500,000 training sequences; equal G (val 0.070, test 0.070) is consistent with, not proof of, the MLP-only model learning it. The stored value was regenerated with the committed code (Y8). | Renamed; "consistent with"; test value reported. |
| R9 | minor | The README's MLP-ablation result lacked the paper's caveat. | Mean-ablating MLP0 also removes the grammar lookup, so a rise of the copy-position loss is not specific to copying. | Caveat added. |
| R10 | minor | "Barely changes" next to a relative drop of about 0.3 in one seed. | H4(b) margins: -0.525, -0.205, -0.401, -0.439, -0.402 (value − 0.5). | "changes little in most seeds" (README, experiment 02 and its learnings). |
| R11 | minor | A value that fails a threshold printed as if it met it: main seed 4's previous-token score rounds to "0.40" next to "≥ 0.4". | Y2 margins for H1's previous-token part: -0.269, +0.159, -0.093, -0.210, -0.004. | Three decimals wherever a score is compared with a threshold (paper keys, web app). |
| R12 | minor | "The masks cannot be gamed." | Precise statement: the masks depend only on the prefix, so on each mask no predictor beats the Bayes-optimal one in expected loss (Gibbs' inequality; [Cover & Thomas 2006](https://doi.org/10.1002/047174882X), Thm 2.6.3). | Reworded in the README, paper, model-math and glossary. |
| R13 | minor | Training-curve alt text "the gain and the head scores rise together". | G's rise coincides with IS_gram; the previous-token score rises later and only in some seeds. | Alt text corrected. |
| R14 | minor | With 3 seeds, 17 across-seed t-intervals leave the range of their metric (Y6), and the figure axes could clip them. Panel (b) of `gain_by_group` showed no n per family. | `results/audit/audit4/checks.json`, Y6. | Seed min–max reported next to n = 3 intervals; axis limits follow the widest interval; n labels added. |
| R15 | minor | The preregistered rule "a run with non-finite loss counts as not passing" was not implemented in `analyze.decide`. | Code inspection; Y0 shows every run is finite, so no decision is affected. | Implemented (`analyze.loss_finite`) with tests (`tests/test_analyze.py`). |
| R16 | minor | "A training run takes about 6 minutes." | `train.log` of 62 runs: median 4.7 min, range 3.2–5.5. | Generated from the logs. |
| R17 | minor | Citations: the Balestriero & Baraniuk ICML 2018 title was wrong ("…Deep Networks"; PMLR: "A Spline Theory of Deep Learning"), and docs/glossary pointed to a different paper (arXiv 1805.06576, "Mad Max"); the Fisher exact test, path patching ([Goldowsky-Dill et al. 2023](https://arxiv.org/abs/2304.05969)) and the TransformerLens 4.0 removal ([PR #1759](https://github.com/TransformerLensOrg/TransformerLens/pull/1759)) had no source. | Source pages. | Fixed in `refs.bib`, docs and glossary; [Fisher 1935](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.fisher_exact.html) and the others added. |
| R18 | minor | Web app and docs: the metro map drew a K-composition line for every model (H4 falsified for the trained models); the trained-model note printed the previous-token score with two decimals and read IS_gram as induction; the direct path was called "bigram" although with standard positions it also sees the position; "26 words" (26 tokens: 24 words, the full stop, `<bos>`); "25 words"; "~40 checkpoints" (38 distinct steps); the glossary's IH oracle used the "last occurrence" (it is uniform over all earlier occurrences), masks F and S1 lacked H_t > 0, a batch was "256 sentences" (sequences) and Wang et al. was dated 2022. | Code and `results/runs/*/checkpoints`. | Corrected in the Svelte components, `steps.ts`, `glossary.py`, `hf.py`, `handcrafted_meta.py`, docs. |
| R19 | minor | "The A2 models read layer-0 output mainly through their queries." | Holds for the single selected head in every seed (query cut 0.64, 0.77, 0.70, 0.70, 0.68 vs key cut 0.03, 0.05, 0.41, 0.05, 0.01); with all layer-0 writes removed it is mixed (0.63, 0.76, 0.42, 0.20, 0.70 vs 0.05, 0.06, 0.64, 0.72, 0.02). | Scoped to the single-head cut (experiment 05, learnings). |
| R20 | minor | Experiment 01 said the hand-crafted model shows the tools "can be trusted on the trained model". | It is a positive control: it shows the tools detect the mechanism when present, not that a score is specific to it (IS_gram, review 3 F1). | Reworded. |
| R21 | minor | Stale statements in the literature and state-of-the-art reviews ("planned target, not yet built", "71 URLs", an arXiv ID missing from the checked list, the old ARENA repository URL). | Repository state. | Dated or corrected. |

## Checks (pre-specified in [prespec-2.md](../audit/prespec-2.md))

- **Y0, configuration conformance.** 71 trained runs checked against the planned configurations: 0
  problems; every training log ends at step 20,000 with finite losses.
- **Y1, exact tests and paired differences.** Fisher exact (two-sided): textbook circuit A1 vs main on the grammar
  4/5 vs 0/5, p = 0.048; on the same held-out spans 4/5 vs 0/5, p = 0.048; A1 vs main H1
  4/5 vs 1/5, p = 0.206; lr × 3 1/3 vs 0/5, p = 0.375; shortformer 1/3 vs 0/5, p =
  0.375; all sensitivity runs 2/21 vs 0/5, p = 1.000. Paired same-seed ΔG on test (mean [95%
  t-interval]): main − 1-layer 0.124 [0.096, 0.152]; on E_amb (0.30 of E)
  0.225 [0.176, 0.274]; main − attention-only 0.082 [0.052, 0.112]; main − attention-only
  + shortformer 0.105 [0.052, 0.157]; wider − main 0.014 [0.009, 0.020]; wider − d_model 64
  0.002 [0.000, 0.004].
- **Y2, threshold margins** (value − threshold per seed, seeds 0–4). H1 previous-token -0.269, +0.159, -0.093, -0.210, -0.004; H1 IS_gram
  +0.078, +0.529, +0.230, -0.135, +0.375; H3 +0.141, +0.486, +0.312, -0.180, +0.180; H4(b) -0.525, -0.205, -0.401, -0.439, -0.402; H5 -0.145, +0.015, -0.170, -0.185, +0.097; H7
  (≤ criteria) IS_gram -0.083, -0.131, -0.107, -0.082, -0.115, G -0.101, -0.100, -0.100, -0.101, -0.100; A1 previous-token +0.532, -0.399, +0.401, +0.528, +0.540, induction
  +0.367, +0.559, +0.238, +0.408, +0.399, drop +0.490, -0.495, +0.149, +0.493, +0.496; A2 -0.353, -0.357, -0.363, -0.358, -0.357, +0.161, +0.292, +0.203, +0.227, +0.111,
  -0.468, -0.452, -0.088, -0.451, -0.489. Passing seeds at threshold −0.05 / 0 / +0.05: H1 2/1/1,
  H3 4/4/4, H4 0/0/0, H5
  2/2/1, H7 5/5/5, A1
  4/4/4, A2 0/0/0. Threshold-sensitive
  decisions: **none**.
- **Y3, head-selection stability.** The val-selected heads are the test argmax in 53/53 two-layer
  grammar runs; the smallest val selection margin among the main seeds is 0.049.
- **Y4, data generator vs Bayes reference.** Mean of −log p*(x_{t+1}) − H(p*_t) (zero in expectation for a correct
  posterior predictive): test E 0.0004 [-0.0052, 0.0062], A -0.0015 [-0.0037, 0.0006]; 50,000 fresh sequences E 0.0020 [-0.0007, 0.0045], A
  -0.0001 [-0.0011, 0.0008]. Copy rate 0.5003 [0.4978, 0.5027] over 161,445 sentence slots (expected 0.5); smallest of
  13 χ² p-values 0.011 (pass threshold 0.001). **passed**.
- **Y5, zero-probability OOD inputs.** See R4.
- **Y6, bounded metrics.** Intervals out of range: gram_attnonly_sf isgram; gram_attnonly_sf prev; gram_wide G; gram_wide isgram; gram_wide isrand; sens_d16 isrand; sens_d64 G; sens_d64 isgram; sens_lrhigh G; sens_lrhigh isgram; sens_lrhigh prev; sens_lrlow isgram; sens_lrlow prev; sens_prep025 prev; sens_prep075 prev; sens_shortformer G; sens_shortformer prev. See R14.
- **Y7, definitional sensitivity.** Previous-token score without the t = 1 → `<bos>` entry, main seeds:
  0.118, 0.543, 0.290, 0.185, 0.378; 1 seed passes 0.4 (with the entry: 1), so H1's verdict
  does not depend on it. IS_rand without the t = span entry: main 0.062, 0.083, 0.063, 0.034, 0.054 (with it
  0.064, 0.087, 0.063, 0.036, 0.054), hand-crafted 0.604 (0.557).
- **Y8, provenance of the (word, position) predictor.** Regenerated with the committed code: val 0.070 (same as
  stored), test 0.070.

## Verified correct

- Every stored number behind a decision (Phase 1 above) and every run configuration (Y0).
- The OV copying statistic Σλ/Σ|λ| ([Framework, "Detecting Copying Behavior"](https://transformer-circuits.pub/2021/framework/index.html#copying-matrix);
  the paper calls it a summary statistic, not proof of copying) and the Q/K/V composition score (Framework, figure caption
  in "Analyzing a Two-Layer Model"; TransformerLens 3.9.0 `HookedTransformer.all_composition_scores`).
- The random composition baseline ≈ 1/√d_model: ARENA 1.2's `tests.py` asserts `expected_mean = 1 / np.sqrt(d_model)`
  ([ARENA_materials](https://github.com/ARENA-education/ARENA_materials)), and our simulation gives 0.176 at d_model 32
  (1/√32 = 0.177). Elhage et al. subtract an empirical random mean; the 1/√d form is ARENA's.
- ARENA's model (2 layers, d_model 768, 12 heads of 64, attention-only, no LayerNorm, shortformer positions, pretrained
  and only probed with repeated random tokens) and its previous-token and induction-score diagonals.
- Olsson et al.'s definition of induction heads (prefix matching and copying on repeated random tokens), its small
  models (positions "similar to Press et al.", no positional information in the residual stream), and pointer
  arithmetic as a GPT-2 observation
  ([Argument 5](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html#argument-induction-head-mechanism)).
- Shortformer: positions added to queries and keys in every layer, not to values
  ([Press et al. 2021, §5.1](https://aclanthology.org/2021.acl-long.427)).
- Wang et al.'s copy score (top-5 after the first MLP layer, §3.1), path patching (§3, App. B), the effective embedding
  MLP0(W_E) of [McDougall et al. 2023](https://arxiv.org/abs/2310.04625) (§3), the cluster bootstrap
  ([Field & Welsh 2007](https://doi.org/10.1111/j.1467-9868.2007.00593.x)), attention sinks
  ([Xiao et al. 2024](https://arxiv.org/abs/2309.17453)), the logit lens
  ([nostalgebraist 2020](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens)), and the
  TransformerLens 4.0 removal of `HookedTransformer` (PR #1759, release v4.0.0).
- Related-work claims about Edelman et al. 2024, Singh et al. 2024, Zucchet et al. 2025, Aoyama et al. 2026 and Bietti et
  al. 2023; the descriptions of Reddy 2023, Musat et al. 2025, Sanford et al. 2024 and Kawata et al. 2025 were narrowed to
  what those papers show.
- The data generator agrees with the Bayes reference (Y4); head selection is stable (Y3); no decision is
  threshold-sensitive at ±0.05 (Y2).

## Remaining weaknesses

1. **Small samples.** The effects the text discusses rest on 3–5 seeds per arm; only the A1-vs-main contrast reaches
   p < 0.05, and it compares arms that differ in data, metric and evaluation set.
2. **No discriminating induction metric on the grammar** (review 3, F1) and **no path patching** of the MLP0 route.
3. **Confounds in exploratory contrasts:** attention-only × shortformer in A2, model width × head width in `gram_wide`.
4. **Thresholds close to values:** main seed 4 misses H1's previous-token part by -0.269, +0.159, -0.093, -0.210, -0.004 (last value).
5. **OOD probes lie outside the training support**, so they measure generalisation, not optimality.
6. **Composition scores near their random baseline** at d_model 32; **mixed CPU/GPU evaluation** of ten sensitivity runs.
7. **No user study** of the visualization.

## Decision (as a reviewer)

Accept as a tool paper with a bounded empirical study. Independent code reproduces every stored number and decision,
and the data generator matches its Bayes reference. The behavioural results (H2, H3, H7) and A1 are robust. The text
overstated four things, now corrected: how firmly the addendum attributes the grammar result to the data, that the
mechanism depends on the training configuration, that the closed form is "Bayes-optimal" on zero-probability inputs, and
that head width explains the wider model's gain.
