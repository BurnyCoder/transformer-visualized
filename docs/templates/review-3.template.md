<!-- Generated from docs/templates/review-3.template.md by `uv run tfviz numbers`. Edit the template. -->
# Review 3: independent audit (2026-12-05)

An audit done without relying on reviews 1 and 2. It re-derived every decision from the saved weights, ran six
post-hoc checks whose definitions and wording rules were committed before they were computed
([../audit/prespec.md](../audit/prespec.md)), checked every cited source, and corrected the paper, README, reports,
figures and web text. **No GPU was used:** all model work is CPU inference on the trained weights, and nothing was
retrained.

*Erratum pointer (added 2026-12-05):* a later independent audit, [review 4](review-4.md), revised some of the
wording this review introduced (the sensitivity and out-of-distribution statements, the label of `gram_wide`). The
findings below are left as written.

## Scope and method

1. **Freeze.** SHA-256 of every results file before the audit (`results/audit/manifest_before.json`); raw results of the
   addendum, attention-only and sensitivity runs committed as produced.
2. **Finish the stopped pipeline.** Ten sensitivity runs had no test evaluation (the GPU chain had stopped); they were
   evaluated on the CPU. A CPU re-evaluation of `main_s0` differs from its GPU evaluation by at most
   {{au_cpu_drift_max}} (pre-set tolerance 1e-4): **{{au_cpu_drift_pass}}**.
3. **Independent recomputation** (`uv run tfviz audit` → `results/audit/recompute.json`). A float64 numpy forward pass
   written from the equations, not from the project's metric code, recomputes G, previous-token score, IS_gram,
   induction mass, the H3 ablation ratio, the K-wire-cut drop and the copying score for {{au_n_runs}} decision runs
   (main, 1-layer, MLP-only, no-repeat, A1, A2). It is tested against TransformerLens logits for every architecture
   variant.
   - largest absolute difference from the stored values: {{au_max_point_diff}};
   - the same val-selected heads: {{au_heads_equal}};
   - H1–H7, A1 and A2 re-decided from rules transcribed again from the preregistration: {{au_hyp_agree}};
   - split hashes: {{au_splits_ok}} match the preregistration;
   - frozen validation references: bigram {{au_val_L_E_bigram}}, IH {{au_val_L_E_ih}}, Bayes {{au_val_L_E_bayes}},
     G_IH {{au_val_G_ih}};
   - closed-form Bayes vs brute-force enumeration: max difference {{au_bruteforce_diff}};
   - bootstrap CI endpoints recomputed: max difference {{au_boot_diff}}.
4. **Post-hoc checks X1–X6** (below).
5. **Citation audit.** Every cited source was opened and checked against the claim it supports; links were checked by
   `scripts/check_links.py`: of {{r3_links_n}} external URLs, {{r3_links_ok}} load, {{r3_links_refused}} refuse automated
   clients (DOI landing pages, both resolvable in Crossref) and {{r3_links_broken}} are broken; {{r3_links_anchors_ok}} of
   {{r3_links_anchors_n}} page anchors are found after fixing one (`results/audit/links_review3.json`, the run reported
   here; later runs are in `links.json`).

## Findings

Severity: **major** = a claim in the paper or README was wrong or not supported; **minor** = a factual slip, a missing
disclosure or a presentation problem that does not change a conclusion. Every decision (H1–H7, A1, A2) is unchanged.

| # | severity | finding | evidence | fix |
|---|---|---|---|---|
| F1 | major | IS_gram, the preregistered induction score on the grammar, cannot separate induction from attention to class-appropriate earlier words. In this grammar every induction target is also such a word. | 1-layer models (no layer-to-layer composition) reach max IS_gram {{base_1layer_isgram}} vs main {{main_isgram}}; layer-0 heads reach {{l0_isgram_range}}. X1(c): main − 1-layer statistic {{x1_stat_diff_seeds}}, ≥ 0.10 in only {{x1_stat_diff_k}}/5 seeds. | Wording rule applied: "*{{x1_wording}}*" instead of "induction-style attention". H1 and H4 stay decided as preregistered; limitation 2 in the paper. |
| F2 | major | The discussion said removing layer-0 attention and MLP0 from the keys "removes most of it in every seed; the query side matters less". | X3: drops {{x3_k_all0_zero_seeds}} (zero-style) and {{x3_k_all0_mean_seeds}} (mean replacement); key side larger in {{x3_key_side_larger_zero_n}}/5 seeds with zero cuts, {{x3_key_side_larger_mean_n}}/5 with mean cuts. | Replaced by the per-seed numbers and the statement that the comparison depends on the ablation baseline. Total-effect cut added. |
| F3 | major (reporting) | Addendum 1 was decided (A1 supported, A2 falsified) but reported nowhere; every Appendix F value and the attention-only row of the paper rendered "pending". | `results/induction_check.json`. | Reported in the paper (Section "Addendum 1", Appendix F), README, [outcome file](../preregistration-addendum-1-outcome.md) and [experiment 05](../experiments/05-addendum1/experiment.md); erratum for "standard synthetic task". |
| F4 | major | "Gradient descent does not form the textbook circuit" was stated without the sensitivity runs, which were never reported. | Textbook circuit in {{x5_all_sensitivity_textbook_on_grammar}}/{{x5_all_sensitivity_n}} sensitivity runs ({{x5_textbook_runs}}); the pilot's lr is the largest in its grid. | Section "Sensitivity", [experiment 04](../experiments/04-sensitivity/experiment.md), limitation 5. |
| F5 | major (one claim) | "Copying is gated by grammar" implied the models behave as the data reward. | X6: the Bayes-optimal reader copies shuffled sentences (top-1 {{x6_bayes_shuffled}}); the main models reach {{main_ood_shuffled_top1}}. On random words Bayes gets {{x6_bayes_rand}}. | Reworded: the models copy only grammatical continuations, more strictly than optimal. |
| F6 | minor | The H5 copying score uses the raw token embedding, although the layer-1 head reads tokens after MLP0. | X2 with the effective embedding: {{x2_eig_effective_seeds}} ({{x2_eff_k}}/5 ≥ 0.7); IOI-style top-5 copy fraction {{x2_top5_effective_seeds}}. | Reported as robustness; H5 stays falsified under both. |
| F7 | minor | Term importance was shown for seed 0 only and computed on the first 2,000 test sequences without saying so; truncating the path expansion is not monotone in path order for three seeds. | `run_main_s*_ti*_E` keys. | All seeds shown with integer ticks; both facts disclosed. |
| F8 | minor | Theorem applied where it does not bind: H6a's rationale cites Sanford et al.'s h·m·p = Ω(n) bound. | It is a worst-case bound for exact solution with an unspecified constant; our 1-layer models have h·m·p = 2·32·32 bits at n = 24. | Rationale corrected in the discussion. |
| F9 | minor | Splits mixed in the main table (validation oracles next to test models); IH oracle described as "last occurrence" (it is uniform over all earlier occurrences); a "best L1 IS_gram" column that held a layer-0 value; the 4/5 seed-rule caption applied to the mean-based H2/H6a/H6b; tolerance stated as 1e-8 while logits were tested at 1e-7; the K-composition line drawn as if it held for every model; empty deviations section in the preregistration; incomplete run counts; "`tfviz all` regenerates everything" (the paper phase was missing). | Code and file inspection. | Test oracle rows added (validation values kept as the frozen yardstick); descriptions, captions and counts generated from results; logits test tightened to 1e-8 (passes); deviations appended; `paper` added to `tfviz all`. |
| F10 | minor | Citation problems: ARENA described as *training* on repeated random tokens (it only evaluates on them); Kawata et al.'s shortcut is positional; Aoyama et al. study 2-layer GPT-2 pretraining on natural text; Bietti et al.'s data only inspired ours; Edelman et al.'s author order; the Framework paper's own trained models used LayerNorm; a misquote in `circuits.py`; a broken anchor in `ablations.py`; missing sources for AdamW, cosine decay, clipping, √d scaling, attention sinks, Nelder–Mead, Gibbs' inequality, the bootstrap and the 1/√d composition baseline. | Full-text checks of each source. | Fixed in the paper, `refs.bib`, README, reports and code comments; the missing references added. |
| F11 | minor | `induction_score_rand` follows ARENA's recipe, whose diagonal includes one entry (the query right after BOS) that is not an induction target. | ARENA `solutions.py`. | Disclosed in the paper. |

## Post-hoc checks (pre-specified in [prespec.md](../audit/prespec.md))

- **X1, class lookup vs induction.** Class-successor oracle G = {{x1_class_G_E}} on E and {{x1_class_G_amb}} on the
  ambiguous subset E_amb ({{x1_frac_amb}} of E). On E_amb: main {{x1_main_G_amb}}, 1-layer {{x1_base_1layer_G_amb}},
  attention-only {{x1_abl_attnonly_G_amb}}, hand-crafted {{x1_hc_G_amb}}, IH oracle {{x1_ih_G_amb}}. The 2-layer models
  tell the candidates apart; their selected head's attention statistic does not show it consistently (main
  {{x1_main_stat_seeds}}, 1-layer {{x1_base_1layer_stat_seeds}}, hand-crafted {{x1_hc_stat}}).
- **X2, H5 robustness.** See F6. Hand-crafted model: eigenvalue score {{x2_hc_eig_effective}}, top-5
  {{x2_hc_top5_effective}}.
- **X3, cut controls.** See F2. Total-effect single-head key cut {{x3_k_single_total_seeds}} vs direct single-head cut
  {{x3_k_single_zero_seeds}}: larger in every seed, consistent with a K-composition routed through MLP0 that the direct
  tests cannot see. Path patching is the confirming test and was not run.
- **X4, A2.** No previous-token head (best score {{a2_prev_score_seeds}}); the query-side single-head cut removes
  {{a2_single_head_q_cut_drop_seeds}} of the induction attention, the key-side cut {{a2_single_head_k_cut_drop_seeds}}.
  Partial Spearman ρ(mass, distance | position) is small in every seed ({{x4_a2_rho_seeds}}), but two seeds attend only
  within a band of distances (mass {{x4_a2_mass_mid_seeds}} at 3–9 vs {{x4_a2_mass_far_seeds}} at ≥ 12). Split-half:
  A1 {{a1_split_half_k}}/5, A2 {{a2_split_half_k}}/5, same verdicts.
- **X5, sensitivity.** See F4 and [experiment 04](../experiments/04-sensitivity/experiment.md).
- **X6, OOD reference.** See F5.

## Verified correct

- G, the evaluation masks, the paired cluster bootstrap and the alignment of per-token losses with masks.
- The closed-form Bayes predictor and the derivations in [docs/model-math.md](../../docs/model-math.md).
- Composition scores (equal to TransformerLens `all_composition_scores`), the previous-token score, the H3 mean ablation
  (means from validation), head selection on validation, and the IH oracle's λ fitted on validation.
- TransformerLens' shortformer handling, the decision rules in `analyze.py`, the OOD position masks and the labels of
  `sample_random_spans`.
- No leakage between data splits (disjoint spawn keys) and frozen validation references.

## Remaining weaknesses

1. **No discriminating induction metric on the grammar.** X1 shows IS_gram is not one; a metric that conditions on the
   preceding word (e.g. attention to induction targets vs. same-class non-targets with matched position) is needed
   before any claim about whether trained heads are induction heads.
2. **The MLP0 route is a hypothesis.** Path patching (layer-0 attention → MLP0 → layer-1 keys) is the test.
3. **The addendum's attention-only × shortformer confound.** Separate the two factors with two more families.
4. **Small samples in the sensitivity grid** (3 seeds per family) and composition scores near their random baseline at
   d_model 32.
5. **Mixed CPU/GPU evaluation** of the sensitivity runs; the drift check bounds the effect for one run only.
6. **No user study** of the visualization.

## Decision (as a reviewer)

Accept as a tool paper with a carefully bounded empirical study. The behavioural results (H2, H3, H7) and the addendum
(A1) are robust under recomputation. The mechanistic negative results (H1, H4, H5) stand as preregistered, but they are
weaker than the original text claimed, because the induction criterion cannot separate induction from class lookup and
because the textbook circuit does appear at other learning rates and with shortformer positions.
