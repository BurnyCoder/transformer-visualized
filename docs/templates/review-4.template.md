<!-- Generated from docs/templates/review-4.template.md by `uv run tfviz numbers`. Edit the template. -->
# Review 4: second independent audit (2026-12-05, CPU only)

An audit done without relying on reviews 1–3 or on the earlier audit code (`src/tfviz/audit*.py` of review 3). It
recomputed every decision from the saved weights with new code, ran nine checks (Y0–Y8) whose formulas, tolerances and
wording rules were committed before they were computed ([../audit/prespec-2.md](../audit/prespec-2.md)), checked the
methods against their primary sources, fact-checked the claims in every file and corrected them. **No GPU was used:**
every command ran with `CUDA_VISIBLE_DEVICES=""` and `TFVIZ_DEVICE=cpu`; nothing was retrained.

## Scope and method

1. **Freeze.** SHA-256 of every results file before anything ran (`results/audit/manifest_before_audit4.json`) and after
   (`manifest_after_audit4.json`). Of {{a4_manifest_n}} hashed results files, the audit changed: {{a4_manifest_changed}}.
2. **Independent recomputation** (`src/tfviz/audit_indep.py`, `uv run tfviz audit4`). The grammar was transcribed from the
   preregistration table, the Bayes predictor written from the generative process, and a float64 forward pass written
   from the equations of [Elhage et al. 2021](https://transformer-circuits.pub/2021/framework/index.html). It imports
   none of the project's metric, circuit, ablation, evaluation, oracle or audit code. Tests
   (`tests/test_audit_indep.py`) compare it with TransformerLens logits and patterns (≤ 1e-8, every architecture variant)
   and with brute-force Bayes enumeration (≤ 1e-12).
   - {{a4_runs_ok}}/{{a4_n_runs}} grammar runs within the pre-set tolerances; largest difference {{a4_max_point}} for point
     values (tolerance 1e-4) and {{a4_max_ci}} for bootstrap CI endpoints (tolerance 5e-3);
   - the same val-selected heads in {{a4_heads_equal}}/{{a4_n_runs}} runs;
   - random-span verdicts (A1/A2): {{a4_span_equal}}/{{a4_span_runs}} equal, largest difference {{a4_span_max}};
   - oracle losses equal to {{a4_oracle_max}}; split hashes {{a4_hashes}} match the preregistration;
   - decisions H1–H7, A1, A2: **{{a4_decisions}}**.
3. **Checks Y0–Y8** (below), computed by `src/tfviz/audit4_checks.py` → `results/audit/audit4/checks.json`.
4. **Methods against primary sources.** Each definition in the code and text was compared with the source's full text
   (list under "Verified correct").
5. **Claim-by-claim fact check** of the README and its templates, the paper, the reports, the docs, the Hugging Face card
   and the web app's text. Links: of {{links_n}} external URLs, {{links_ok}} load, {{links_refused}} refuse automated
   clients and {{links_broken}} are broken; {{anchors_ok}} of {{anchors_n}} page anchors are found
   (`scripts/check_links.py` → `results/audit/links.json`).

## Findings

Severity: **major** = a claim in the paper or README was wrong or not supported; **minor** = a factual slip, a missing
disclosure or a presentation problem that does not change a conclusion. No decision (H1–H7, A1, A2) changed.

| # | severity | finding | evidence | fix |
|---|---|---|---|---|
| R1 | major | The README said our induction score "could not have shown" the textbook circuit even if it had formed. | H1's previous-token criterion together with the K-wire cut does detect the circuit when it exists: the hand-crafted model, and A1 in {{a1_textbook_k}}/5 seeds. Only IS_gram *alone* cannot separate induction from attention to class-appropriate earlier words. | Finding 2 of the README rewritten. |
| R2 | major | "The grammar result reflects the data" was stated as established. | Textbook circuit {{a4_count_tb}} (A1 vs main on the grammar), two-sided Fisher exact p = {{a4_p_tb}}; on the same held-out spans {{a4_count_spans}}, p = {{a4_p_spans}}. 5 seeds per arm; the data, the metric and the evaluation set all differ between the arms. The addendum's pre-set interpretation rule does attribute the result to data and/or architecture when A1 is supported; the correction concerns the strength of the wording, not its direction. | "points to the data" / "suggests", with counts, p-values and confounds (README, discussion, conclusion, summary). |
| R3 | major | "The mechanism depends on the training configuration / the learning rate" and "the grid edge matters for the mechanism". | lr × 3 {{a4_count_lrhigh}} (p = {{a4_p_lrhigh}}); shortformer {{a4_count_sf}} (p = {{a4_p_sf}}); all sensitivity runs {{a4_count_sens}} (p = {{a4_p_sens}}). Only G depends on the learning rate (same sign of the paired difference in every seed). | Reworded with counts and p-values in the README, paper (results, limitation 5, conclusion), summary, experiment 04 and the pilot learnings. |
| R4 | major | "The Bayes-optimal reader gets only {{x6_bayes_rand}}" on repeated random words. | Y5: {{a4_zero_rand}} of scored ood_rand positions and {{a4_zero_shuf}} of ood_shuffled positions have a prefix of probability 0 under the training distribution, so the posterior is undefined. The closed form then falls back to the grammar row: its top-1 equals the bigram row's ({{a4_cf_top1_rand}} vs {{a4_bigram_top1_rand}}). On shuffled copies ({{a4_cf_top1_shuf}}) it extends naturally by treating earlier sentences as given. | "closed-form predictor" with the fallback stated (README, paper §OOD and Appendix G.5, summary); limitation 11 added. |
| R5 | major | "The network as a whole matches the current word to its earlier occurrence." | X1 shows only that the network uses information identifying which earlier sentence is copied: it beats the one-word IH oracle on E_amb (paired main − 1-layer {{a4_dG_main_minus_base_1layer_on_E_amb}}). Which components carry it, and whether it is word matching, is not shown. | Results section reworded; mechanism left open. |
| R6 | major | "No model copies arbitrary token sequences"; "no model copies ungrammatical continuations". | The random-span models copy held-out spans at top-1 {{a1_copy_top1}}; the main models copy shuffled sentences at top-1 {{main_ood_shuffled_top1}}, not 0. | Scoped to grammar-trained models, "not reliably". |
| R7 | major (attribution) | "Wide heads (d_head 32) raise G" credited head width. | The `gram_wide` runs also double d_model (64) and d_mlp (128). `sens_d64` with 8-wide heads matches their G: paired difference {{a4_dG_gram_wide_minus_sens_d64}}. | Relabelled "wider (d_model 64, d_head 32)" in every file, table, figure and code label; the head-width reading removed. |
| R8 | minor | "Position-only predictor"; "which is why" the MLP-only model scores what it does. | It is a (current word, position) lookup table fitted on 500,000 training sequences; equal G (val {{posbigram_G}}, test {{posbigram_G_test}}) is consistent with, not proof of, the MLP-only model learning it. The stored value was regenerated with the committed code (Y8). | Renamed; "consistent with"; test value reported. |
| R9 | minor | The README's MLP-ablation result lacked the paper's caveat. | Mean-ablating MLP0 also removes the grammar lookup, so a rise of the copy-position loss is not specific to copying. | Caveat added. |
| R10 | minor | "Barely changes" next to a relative drop of about 0.3 in one seed. | H4(b) margins: {{a4_margin_H4b_drop}} (value − 0.5). | "changes little in most seeds" (README, experiment 02 and its learnings). |
| R11 | minor | A value that fails a threshold printed as if it met it: main seed 4's previous-token score rounds to "0.40" next to "≥ 0.4". | Y2 margins for H1's previous-token part: {{a4_margin_H1_prev}}. | Three decimals wherever a score is compared with a threshold (paper keys, web app). |
| R12 | minor | "The masks cannot be gamed." | Precise statement: the masks depend only on the prefix, so on each mask no predictor beats the Bayes-optimal one in expected loss (Gibbs' inequality; [Cover & Thomas 2006](https://doi.org/10.1002/047174882X), Thm 2.6.3). | Reworded in the README, paper, model-math and glossary. |
| R13 | minor | Training-curve alt text "the gain and the head scores rise together". | G's rise coincides with IS_gram; the previous-token score rises later and only in some seeds. | Alt text corrected. |
| R14 | minor | With 3 seeds, {{a4_y6_n}} across-seed t-intervals leave the range of their metric (Y6), and the figure axes could clip them. Panel (b) of `gain_by_group` showed no n per family. | `results/audit/audit4/checks.json`, Y6. | Seed min–max reported next to n = 3 intervals; axis limits follow the widest interval; n labels added. |
| R15 | minor | The preregistered rule "a run with non-finite loss counts as not passing" was not implemented in `analyze.decide`. | Code inspection; Y0 shows every run is finite, so no decision is affected. | Implemented (`analyze.loss_finite`) with tests (`tests/test_analyze.py`). |
| R16 | minor | "A training run takes about 6 minutes." | `train.log` of {{train_n_logs}} runs: median {{train_minutes_median}} min, range {{train_minutes_range}}. | Generated from the logs. |
| R17 | minor | Citations: the Balestriero & Baraniuk ICML 2018 title was wrong ("…Deep Networks"; PMLR: "A Spline Theory of Deep Learning"), and docs/glossary pointed to a different paper (arXiv 1805.06576, "Mad Max"); the Fisher exact test, path patching ([Goldowsky-Dill et al. 2023](https://arxiv.org/abs/2304.05969)) and the TransformerLens 4.0 removal ([PR #1759](https://github.com/TransformerLensOrg/TransformerLens/pull/1759)) had no source. | Source pages. | Fixed in `refs.bib`, docs and glossary; [Fisher 1935](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.fisher_exact.html) and the others added. |
| R18 | minor | Web app and docs: the metro map drew a K-composition line for every model (H4 falsified for the trained models); the trained-model note printed the previous-token score with two decimals and read IS_gram as induction; the direct path was called "bigram" although with standard positions it also sees the position; "26 words" (26 tokens: 24 words, the full stop, `<bos>`); "25 words"; "~40 checkpoints" (38 distinct steps); the glossary's IH oracle used the "last occurrence" (it is uniform over all earlier occurrences), masks F and S1 lacked H_t > 0, a batch was "256 sentences" (sequences) and Wang et al. was dated 2022. | Code and `results/runs/*/checkpoints`. | Corrected in the Svelte components, `steps.ts`, `glossary.py`, `hf.py`, `handcrafted_meta.py`, docs. |
| R19 | minor | "The A2 models read layer-0 output mainly through their queries." | Holds for the single selected head in every seed (query cut {{a2_single_head_q_cut_drop_seeds}} vs key cut {{a2_single_head_k_cut_drop_seeds}}); with all layer-0 writes removed it is mixed ({{a2_all_layer0_q_cut_drop_seeds}} vs {{a2_all_layer0_k_cut_drop_seeds}}). | Scoped to the single-head cut (experiment 05, learnings). |
| R20 | minor | Experiment 01 said the hand-crafted model shows the tools "can be trusted on the trained model". | It is a positive control: it shows the tools detect the mechanism when present, not that a score is specific to it (IS_gram, review 3 F1). | Reworded. |
| R21 | minor | Stale statements in the literature and state-of-the-art reviews ("planned target, not yet built", "71 URLs", an arXiv ID missing from the checked list, the old ARENA repository URL). | Repository state. | Dated or corrected. |

## Checks (pre-specified in [prespec-2.md](../audit/prespec-2.md))

- **Y0, configuration conformance.** {{a4_y0_n}} trained runs checked against the planned configurations: {{a4_y0_problems}}
  problems; every training log ends at step 20,000 with finite losses.
- **Y1, exact tests and paired differences.** Fisher exact (two-sided): textbook circuit A1 vs main on the grammar
  {{a4_count_tb}}, p = {{a4_p_tb}}; on the same held-out spans {{a4_count_spans}}, p = {{a4_p_spans}}; A1 vs main H1
  {{a4_count_h1}}, p = {{a4_p_h1}}; lr × 3 {{a4_count_lrhigh}}, p = {{a4_p_lrhigh}}; shortformer {{a4_count_sf}}, p =
  {{a4_p_sf}}; all sensitivity runs {{a4_count_sens}}, p = {{a4_p_sens}}. Paired same-seed ΔG on test (mean [95%
  t-interval]): main − 1-layer {{a4_dG_main_minus_base_1layer}}; on E_amb ({{a4_frac_E_amb}} of E)
  {{a4_dG_main_minus_base_1layer_on_E_amb}}; main − attention-only {{a4_dG_main_minus_abl_attnonly}}; main − attention-only
  + shortformer {{a4_dG_main_minus_gram_attnonly_sf}}; wider − main {{a4_dG_gram_wide_minus_main}}; wider − d_model 64
  {{a4_dG_gram_wide_minus_sens_d64}}.
- **Y2, threshold margins** (value − threshold per seed, seeds 0–4). H1 previous-token {{a4_margin_H1_prev}}; H1 IS_gram
  {{a4_margin_H1_isgram}}; H3 {{a4_margin_H3_ratio}}; H4(b) {{a4_margin_H4b_drop}}; H5 {{a4_margin_H5_copying}}; H7
  (≤ criteria) IS_gram {{a4_margin_H7_isgram}}, G {{a4_margin_H7_G}}; A1 previous-token {{a4_margin_A1_prev}}, induction
  {{a4_margin_A1_induction}}, drop {{a4_margin_A1_drop}}; A2 {{a4_margin_A2_prev}}, {{a4_margin_A2_induction}},
  {{a4_margin_A2_drop}}. Passing seeds at threshold −0.05 / 0 / +0.05: H1 {{a4_y2_H1_m}}/{{a4_y2_H1_0}}/{{a4_y2_H1_p}},
  H3 {{a4_y2_H3_m}}/{{a4_y2_H3_0}}/{{a4_y2_H3_p}}, H4 {{a4_y2_H4_m}}/{{a4_y2_H4_0}}/{{a4_y2_H4_p}}, H5
  {{a4_y2_H5_m}}/{{a4_y2_H5_0}}/{{a4_y2_H5_p}}, H7 {{a4_y2_H7_m}}/{{a4_y2_H7_0}}/{{a4_y2_H7_p}}, A1
  {{a4_y2_A1_m}}/{{a4_y2_A1_0}}/{{a4_y2_A1_p}}, A2 {{a4_y2_A2_m}}/{{a4_y2_A2_0}}/{{a4_y2_A2_p}}. Threshold-sensitive
  decisions: **{{a4_y2_flips}}**.
- **Y3, head-selection stability.** The val-selected heads are the test argmax in {{a4_y3_same}}/{{a4_y3_n}} two-layer
  grammar runs; the smallest val selection margin among the main seeds is {{a4_y3_main_margin}}.
- **Y4, data generator vs Bayes reference.** Mean of −log p*(x_{t+1}) − H(p*_t) (zero in expectation for a correct
  posterior predictive): test E {{a4_D_test_E}}, A {{a4_D_test_A}}; 50,000 fresh sequences E {{a4_D_fresh_E}}, A
  {{a4_D_fresh_A}}. Copy rate {{a4_copy_rate}} over {{a4_n_slots}} sentence slots (expected 0.5); smallest of
  {{a4_n_chi2}} χ² p-values {{a4_min_chi2_p}} (pass threshold 0.001). **{{a4_y4}}**.
- **Y5, zero-probability OOD inputs.** See R4.
- **Y6, bounded metrics.** Intervals out of range: {{a4_y6_list}}. See R14.
- **Y7, definitional sensitivity.** Previous-token score without the t = 1 → `<bos>` entry, main seeds:
  {{a4_prev_nobos_seeds}}; {{a4_prev_nobos_pass}} seed passes 0.4 (with the entry: {{a4_prev_bos_pass}}), so H1's verdict
  does not depend on it. IS_rand without the t = span entry: main {{a4_isrand_main_narrow}} (with it
  {{a4_isrand_main_broad}}), hand-crafted {{a4_isrand_hc_narrow}} ({{a4_isrand_hc_broad}}).
- **Y8, provenance of the (word, position) predictor.** Regenerated with the committed code: val {{posbigram_G}} (same as
  stored), test {{posbigram_G_test}}.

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
4. **Thresholds close to values:** main seed 4 misses H1's previous-token part by {{a4_margin_H1_prev}} (last value).
5. **OOD probes lie outside the training support**, so they measure generalisation, not optimality.
6. **Composition scores near their random baseline** at d_model 32; **mixed CPU/GPU evaluation** of ten sensitivity runs.
7. **No user study** of the visualization.

## Decision (as a reviewer)

Accept as a tool paper with a bounded empirical study. Independent code reproduces every stored number and decision,
and the data generator matches its Bayes reference. The behavioural results (H2, H3, H7) and A1 are robust. The text
overstated four things, now corrected: how firmly the addendum attributes the grammar result to the data, that the
mechanism depends on the training configuration, that the closed form is "Bayes-optimal" on zero-probability inputs, and
that head width explains the wider model's gain.
