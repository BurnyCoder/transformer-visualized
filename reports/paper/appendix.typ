// Appendix (included from main.typ). Numbers from results/numbers.json.
#let n = json("../../results/numbers.json")
#let num(key) = if key in n { n.at(key) } else { "pending" }
#let hdr = (x, y) => if y == 0 { (bottom: 0.6pt) } else { none }
#set heading(numbering: none)  // appendix sections are lettered in their titles

== A. Pilot (preregistered rule, validation split)
Full-validation $G$ per pilot seed (100 / 101 / 102), standard positions:
- lr 3e-4: #num("pilot_standard_0.0003")
- lr 1e-3: #num("pilot_standard_0.001")
- lr 3e-3: #num("pilot_standard_0.003")

The rule chose lr = #num("pilot_lr"), with #num("pilot_pos") positions. This lr is the largest value in the grid. The preregistered sensitivity runs at lr × 3 and lr ÷ 3 (@fig:sens) check this edge: lr × 3 gives test $G =$ #num("sens_lrhigh_G_ci") and lr ÷ 3 gives #num("sens_lrlow_G_ci"), and one lr × 3 run forms the textbook circuit (@sec:sens).

== B. Hand-crafted dials (tuned on val[:2000] with Nelder–Mead)
- Match strength $lambda =$ #num("hc_lam").
- BOS-sink score $sigma =$ #num("hc_sink").
- Copy strengths $alpha_c$ per target class: #num("hc_alpha").

The construction and its tests are in `src/tfviz/handcrafted.py` and `tests/test_handcrafted.py`.

== C. Exploratory mechanism analyses (not preregistered as hypotheses)

*Attention offsets* (validation split). For each main seed, the mean attention of each layer-0 head on the current token (offset 0) and on the previous token (offset 1):
- seed 0: L0H0 #num("ex_main_s0_L0H0_off0") / #num("ex_main_s0_L0H0_off1"), L0H1 #num("ex_main_s0_L0H1_off0") / #num("ex_main_s0_L0H1_off1")
- seed 1: L0H0 #num("ex_main_s1_L0H0_off0") / #num("ex_main_s1_L0H0_off1"), L0H1 #num("ex_main_s1_L0H1_off0") / #num("ex_main_s1_L0H1_off1")
- seed 2: L0H0 #num("ex_main_s2_L0H0_off0") / #num("ex_main_s2_L0H0_off1"), L0H1 #num("ex_main_s2_L0H1_off0") / #num("ex_main_s2_L0H1_off1")
- seed 3: L0H0 #num("ex_main_s3_L0H0_off0") / #num("ex_main_s3_L0H0_off1"), L0H1 #num("ex_main_s3_L0H1_off0") / #num("ex_main_s3_L0H1_off1")
- seed 4: L0H0 #num("ex_main_s4_L0H0_off0") / #num("ex_main_s4_L0H0_off1"), L0H1 #num("ex_main_s4_L0H1_off0") / #num("ex_main_s4_L0H1_off1")

For comparison, the hand-crafted L0H0 scores #num("ex_handcrafted_L0H0_off0") / #num("ex_handcrafted_L0H0_off1"). Mean attention of the layer-0 heads on sentence-initial determiners (H0 / H1): seed 0 #num("ex_main_s0_L0H0_detS") / #num("ex_main_s0_L0H1_detS"), seed 1 #num("ex_main_s1_L0H0_detS") / #num("ex_main_s1_L0H1_detS"), seed 2 #num("ex_main_s2_L0H0_detS") / #num("ex_main_s2_L0H1_detS"), seed 3 #num("ex_main_s3_L0H0_detS") / #num("ex_main_s3_L0H1_detS"), seed 4 #num("ex_main_s4_L0H0_detS") / #num("ex_main_s4_L0H1_detS").

*Composition through queries or keys* (validation split, first 2,000 sequences). @tab:cuts gives $"IS"_"gram"$ of every layer-1 head when layer-0 writes are subtracted from its key input (K) or its query input (Q). "attn0" removes the direct writes of both layer-0 heads; "+MLP0" also removes MLP0's output, which can relay layer-0 attention output to later layers. Subtraction ("zero-style") removes the whole write, including its average; @tab:cutsx3 adds mean-replacement and total-effect controls for the selected heads (audit check X3).

#figure(
  table(
    columns: 7,
    align: (center, center, right, right, right, right, right),
    stroke: hdr,
    table.header[seed][head][base][K: attn0][K: +MLP0][Q: attn0][Q: +MLP0],
    [0], [L1H0], [#num("ex_main_s0_L1H0_isgram_base")], [#num("ex_main_s0_L1H0_k_cut_attn0")], [#num("ex_main_s0_L1H0_k_cut_attn0+mlp0")], [#num("ex_main_s0_L1H0_q_cut_attn0")], [#num("ex_main_s0_L1H0_q_cut_attn0+mlp0")],
    [0], [L1H1], [#num("ex_main_s0_L1H1_isgram_base")], [#num("ex_main_s0_L1H1_k_cut_attn0")], [#num("ex_main_s0_L1H1_k_cut_attn0+mlp0")], [#num("ex_main_s0_L1H1_q_cut_attn0")], [#num("ex_main_s0_L1H1_q_cut_attn0+mlp0")],
    [1], [L1H0], [#num("ex_main_s1_L1H0_isgram_base")], [#num("ex_main_s1_L1H0_k_cut_attn0")], [#num("ex_main_s1_L1H0_k_cut_attn0+mlp0")], [#num("ex_main_s1_L1H0_q_cut_attn0")], [#num("ex_main_s1_L1H0_q_cut_attn0+mlp0")],
    [1], [L1H1], [#num("ex_main_s1_L1H1_isgram_base")], [#num("ex_main_s1_L1H1_k_cut_attn0")], [#num("ex_main_s1_L1H1_k_cut_attn0+mlp0")], [#num("ex_main_s1_L1H1_q_cut_attn0")], [#num("ex_main_s1_L1H1_q_cut_attn0+mlp0")],
    [2], [L1H0], [#num("ex_main_s2_L1H0_isgram_base")], [#num("ex_main_s2_L1H0_k_cut_attn0")], [#num("ex_main_s2_L1H0_k_cut_attn0+mlp0")], [#num("ex_main_s2_L1H0_q_cut_attn0")], [#num("ex_main_s2_L1H0_q_cut_attn0+mlp0")],
    [2], [L1H1], [#num("ex_main_s2_L1H1_isgram_base")], [#num("ex_main_s2_L1H1_k_cut_attn0")], [#num("ex_main_s2_L1H1_k_cut_attn0+mlp0")], [#num("ex_main_s2_L1H1_q_cut_attn0")], [#num("ex_main_s2_L1H1_q_cut_attn0+mlp0")],
    [3], [L1H0], [#num("ex_main_s3_L1H0_isgram_base")], [#num("ex_main_s3_L1H0_k_cut_attn0")], [#num("ex_main_s3_L1H0_k_cut_attn0+mlp0")], [#num("ex_main_s3_L1H0_q_cut_attn0")], [#num("ex_main_s3_L1H0_q_cut_attn0+mlp0")],
    [3], [L1H1], [#num("ex_main_s3_L1H1_isgram_base")], [#num("ex_main_s3_L1H1_k_cut_attn0")], [#num("ex_main_s3_L1H1_k_cut_attn0+mlp0")], [#num("ex_main_s3_L1H1_q_cut_attn0")], [#num("ex_main_s3_L1H1_q_cut_attn0+mlp0")],
    [4], [L1H0], [#num("ex_main_s4_L1H0_isgram_base")], [#num("ex_main_s4_L1H0_k_cut_attn0")], [#num("ex_main_s4_L1H0_k_cut_attn0+mlp0")], [#num("ex_main_s4_L1H0_q_cut_attn0")], [#num("ex_main_s4_L1H0_q_cut_attn0+mlp0")],
    [4], [L1H1], [#num("ex_main_s4_L1H1_isgram_base")], [#num("ex_main_s4_L1H1_k_cut_attn0")], [#num("ex_main_s4_L1H1_k_cut_attn0+mlp0")], [#num("ex_main_s4_L1H1_q_cut_attn0")], [#num("ex_main_s4_L1H1_q_cut_attn0+mlp0")],
    [hand-crafted], [L1H0], [#num("ex_handcrafted_L1H0_isgram_base")], [#num("ex_handcrafted_L1H0_k_cut_attn0")], [#num("ex_handcrafted_L1H0_k_cut_attn0+mlp0")], [#num("ex_handcrafted_L1H0_q_cut_attn0")], [#num("ex_handcrafted_L1H0_q_cut_attn0+mlp0")],
  ),
  caption: [Exploratory input cuts with zero-style subtraction ($"IS"_"gram"$ after the cut; validation split). The hand-crafted induction head loses all of its induction attention when layer-0 writes are cut from its keys, and none when they are cut from its query (pure K-composition). In the trained models, cutting layer-0 attention alone from the keys changes little. Also cutting MLP0 lowers $"IS"_"gram"$ more, by different amounts per seed; @tab:cutsx3 gives the relative drops for the selected heads and how they change under mean replacement.],
) <tab:cuts>

#figure(
  table(
    columns: (auto, 1fr, auto, auto),
    align: (left, left, right, center),
    stroke: hdr,
    table.header[cut (selected layer-1 head)][relative drop of $"IS"_"gram"$, seeds 0–4][min][all ≥ 0.5],
    [K: single head, subtract], [#num("x3_k_single_zero_seeds")], [#num("x3_k_single_zero_min")], [#num("x3_k_single_zero_every")],
    [K: single head, mean], [#num("x3_k_single_mean_seeds")], [#num("x3_k_single_mean_min")], [#num("x3_k_single_mean_every")],
    [K: single head, total effect], [#num("x3_k_single_total_seeds")], [#num("x3_k_single_total_min")], [#num("x3_k_single_total_every")],
    [K: attn0, subtract], [#num("x3_k_attn0_zero_seeds")], [#num("x3_k_attn0_zero_min")], [#num("x3_k_attn0_zero_every")],
    [K: attn0 + MLP0, subtract], [#num("x3_k_all0_zero_seeds")], [#num("x3_k_all0_zero_min")], [#num("x3_k_all0_zero_every")],
    [K: attn0 + MLP0, mean], [#num("x3_k_all0_mean_seeds")], [#num("x3_k_all0_mean_min")], [#num("x3_k_all0_mean_every")],
    [Q: attn0, subtract], [#num("x3_q_attn0_zero_seeds")], [#num("x3_q_attn0_zero_min")], [#num("x3_q_attn0_zero_every")],
    [Q: attn0 + MLP0, subtract], [#num("x3_q_all0_zero_seeds")], [#num("x3_q_all0_zero_min")], [#num("x3_q_all0_zero_every")],
    [Q: attn0 + MLP0, mean], [#num("x3_q_all0_mean_seeds")], [#num("x3_q_all0_mean_min")], [#num("x3_q_all0_mean_every")],
  ),
  caption: [Audit check X3: controls for the input cuts, on the val-selected previous-token and induction heads (validation split, first 2,000 sequences). "Mean" replaces the removed write by its per-position mean instead of subtracting it. "Total effect" also removes the change that the layer-0 head causes in MLP0's output, on the key side only. The pre-specified wording rules allow "removes most of it in every seed" only if every seed's drop is ≥ 0.5 (no cut passes), and "the query side matters less" only if the key-side drop is larger in ≥ 4/5 seeds: #num("x3_key_side_larger_zero_n")/5 with subtraction, #num("x3_key_side_larger_mean_n")/5 with mean replacement.],
) <tab:cutsx3>

#figure(
  table(
    columns: 6,
    align: (left, right, right, right, right, right),
    stroke: hdr,
    table.header[model][order 0][≤ 1][≤ 2][≤ 3][all (≤ 4)],
    [seed 0], [#num("run_main_s0_ti0_E")], [#num("run_main_s0_ti1_E")], [#num("run_main_s0_ti2_E")], [#num("run_main_s0_ti3_E")], [#num("run_main_s0_ti4_E")],
    [seed 1], [#num("run_main_s1_ti0_E")], [#num("run_main_s1_ti1_E")], [#num("run_main_s1_ti2_E")], [#num("run_main_s1_ti3_E")], [#num("run_main_s1_ti4_E")],
    [seed 2], [#num("run_main_s2_ti0_E")], [#num("run_main_s2_ti1_E")], [#num("run_main_s2_ti2_E")], [#num("run_main_s2_ti3_E")], [#num("run_main_s2_ti4_E")],
    [seed 3], [#num("run_main_s3_ti0_E")], [#num("run_main_s3_ti1_E")], [#num("run_main_s3_ti2_E")], [#num("run_main_s3_ti3_E")], [#num("run_main_s3_ti4_E")],
    [seed 4], [#num("run_main_s4_ti0_E")], [#num("run_main_s4_ti1_E")], [#num("run_main_s4_ti2_E")], [#num("run_main_s4_ti3_E")], [#num("run_main_s4_ti4_E")],
    [hand-crafted], [#num("run_handcrafted_ti0_E")], [#num("run_handcrafted_ti1_E")], [#num("run_handcrafted_ti2_E")], [#num("run_handcrafted_ti3_E")], [#num("run_handcrafted_ti4_E")],
  ),
  caption: [Term importance: copy-position loss $L_E$ (nats) when only paths up to a given order are kept (patterns and ReLU gates frozen; first 2,000 test sequences).],
) <tab:ti>

*Emergence order* (first validation step at which each criterion holds). Seed 0:
- first-sentence loss within 0.05 of the bigram oracle: step #num("ex_main_s0_order_S1_within_0.05_of_bigram")
- $G$ at half its final value: step #num("ex_main_s0_order_G_half_final")
- best L1 $"IS"_"gram"$ ≥ 0.4: step #num("ex_main_s0_order_isgram_L1_ge_0.4")
- best L0 previous-token score ≥ 0.4: #num("ex_main_s0_order_prev_L0_ge_0.4")

Seed 1, the only seed with a previous-token head:
- $"IS"_"gram"$ ≥ 0.4 at step #num("ex_main_s1_order_isgram_L1_ge_0.4")
- previous-token score ≥ 0.4 at step #num("ex_main_s1_order_prev_L0_ge_0.4")

*Prefix-match precision.* This analysis was uninformative. In this grammar most one-token induction targets are also Bayes-optimal targets, so precision cannot separate one-token matching from whole-prefix matching. Its output file was not kept, so we report it only qualitatively; the class-lookup check (@sec:x1) addresses the same question with saved results.

== D. Deviations from the preregistration
- No change to hypotheses, thresholds, data, metrics or the decision rule.
- The extended query/key input-cut analysis (§C) was added after the main results were seen, and is labelled exploratory.
- The first pilot launch crashed (out of memory) before any run finished. It was relaunched with the same specification and 2 parallel workers instead of 4.
- The bootstrap implementation was changed from multinomial draws to index draws with bincount, for speed. Both implement the same nonparametric cluster bootstrap (the same resampling distribution), but they use different random draws, so the intervals are not identical. On the IH oracle's validation $G$ the interval endpoints differ by at most #num("au_boot_diff") (`results/audit/bootstrap_check.json`). The frozen yardstick for H2 is the point value, which the change does not affect.
- Preregistration addendum 1 was written after the main results were seen and committed (tag `prereg-addendum-1`) before any of its runs was trained. Its outcome is reported in `reports/preregistration-addendum-1-outcome.md`.
- The background evaluation of the sensitivity runs stopped after training. Ten of them were evaluated later on the CPU (the other evaluations ran on the GPU); a CPU re-evaluation of `main_s0` differs from its GPU evaluation by at most #num("au_cpu_drift_max") (Appendix G).
- The audit checks X1–X6 (Appendix G) are post hoc. They were pre-specified in `reports/audit/prespec.md` before they were computed, and they change only the wording of claims, not any decision.

== E. Reproducibility
`uv run tfviz all` runs every phase in order: data, oracles, hand-crafted model, training, evaluation, random-span induction check, analysis, audit, exploratory analyses, figures, numbers, exports and paper. The pilot (whose stored result `results/pilot.json` fixes the configuration) and the Hugging Face upload run only when named. Splits are verified by SHA-256 on load, runs are cached by a hash of their spec, and figures and numbers are written by scripts.

Environment: Python 3.12, torch 2.14.1+cu130, TransformerLens 3.9.0, NVIDIA RTX 5070 Laptop GPU; a training run takes #num("train_minutes_median") minutes (median over #num("train_n_logs") runs, range #num("train_minutes_range")), with 1–4 runs sharing the GPU (2 for most batches, per `logs/`). Both audits run on the CPU.

Weights, checkpoints and per-run evaluations are on Hugging Face (`BurnyCoder/transformer-visualized-models`); splits are in `BurnyCoder/transformer-visualized-data`.

== F. Control experiment: when does the textbook circuit form? (preregistration addendum 1)
Measured on held-out repeated random-word spans (`src/tfviz/induction_check.py`). Each cell in @tab:control gives the number of seeds with the preregistered *textbook circuit* (a previous-token head scoring ≥ 0.4, induction attention ≥ 0.4, and a single-head key cut that removes ≥ 50% of it). It then gives the exploratory *distributed* verdict, which uses the summed previous-token attention of both layer-0 heads and a cut of all layer-0 writes, attention and MLP0, from the keys. A1 predicted the textbook circuit in ≥ 4/5 seeds of our architecture on random spans, and A2 the same for the attention-only shortformer architecture.

#figure(
  table(
    columns: 7,
    align: (left, right, right, right, right, right, right),
    stroke: hdr,
    table.header[family (data, architecture)][textbook][distributed][prev (max)][induction][single-head K cut][all-layer-0 K cut],
    [random spans, main], [#num("ic_ind_spans_textbook")/#num("ic_ind_spans_n")], [#num("ic_ind_spans_distributed")], [#num("ic_ind_spans_prev_score")], [#num("ic_ind_spans_induction")], [#num("ic_ind_spans_single_head_k_cut_drop")], [#num("ic_ind_spans_all_layer0_k_cut_drop")],
    [random spans, attn-only + shortformer], [#num("ic_ind_spans_attnonly_sf_textbook")/#num("ic_ind_spans_attnonly_sf_n")], [#num("ic_ind_spans_attnonly_sf_distributed")], [#num("ic_ind_spans_attnonly_sf_prev_score")], [#num("ic_ind_spans_attnonly_sf_induction")], [#num("ic_ind_spans_attnonly_sf_single_head_k_cut_drop")], [#num("ic_ind_spans_attnonly_sf_all_layer0_k_cut_drop")],
    [grammar, attn-only + shortformer], [#num("ic_gram_attnonly_sf_textbook")/#num("ic_gram_attnonly_sf_n")], [#num("ic_gram_attnonly_sf_distributed")], [#num("ic_gram_attnonly_sf_prev_score")], [#num("ic_gram_attnonly_sf_induction")], [#num("ic_gram_attnonly_sf_single_head_k_cut_drop")], [#num("ic_gram_attnonly_sf_all_layer0_k_cut_drop")],
    [grammar, wider (d_model 64, d_head 32)], [#num("ic_gram_wide_textbook")/#num("ic_gram_wide_n")], [#num("ic_gram_wide_distributed")], [#num("ic_gram_wide_prev_score")], [#num("ic_gram_wide_induction")], [#num("ic_gram_wide_single_head_k_cut_drop")], [#num("ic_gram_wide_all_layer0_k_cut_drop")],
    [grammar, main (main runs)], [#num("ic_main_textbook")/#num("ic_main_n")], [#num("ic_main_distributed")], [#num("ic_main_prev_score")], [#num("ic_main_induction")], [#num("ic_main_single_head_k_cut_drop")], [#num("ic_main_all_layer0_k_cut_drop")],
    [grammar, attn-only (ablation)], [#num("ic_abl_attnonly_textbook")/#num("ic_abl_attnonly_n")], [#num("ic_abl_attnonly_distributed")], [#num("ic_abl_attnonly_prev_score")], [#num("ic_abl_attnonly_induction")], [#num("ic_abl_attnonly_single_head_k_cut_drop")], [#num("ic_abl_attnonly_all_layer0_k_cut_drop")],
    [hand-crafted], [#num("ic_handcrafted_textbook")/#num("ic_handcrafted_n")], [#num("ic_handcrafted_distributed")], [#num("ic_handcrafted_prev_score")], [#num("ic_handcrafted_induction")], [#num("ic_handcrafted_single_head_k_cut_drop")], [#num("ic_handcrafted_all_layer0_k_cut_drop")],
  ),
  caption: [Circuit verdicts and mean measurements (over seeds) for every family on the same held-out random-span data. Grammar-trained families see random spans out of distribution, so their rows describe behaviour off their training distribution.],
) <tab:control>

#figure(
  table(
    columns: 11,
    align: (center,) + (right,) * 10,
    stroke: hdr,
    table.header(table.cell(rowspan: 2)[seed], table.cell(colspan: 5)[A1: main architecture], table.cell(colspan: 5)[A2: attention-only + shortformer],
      [prev], [ind.], [K cut], [top-1], [loss], [prev], [ind.], [K cut], [top-1], [loss]),
    ..range(5).map(s => (str(s),
      num("a1_s" + str(s) + "_prev_score"), num("a1_s" + str(s) + "_induction"), num("a1_s" + str(s) + "_single_head_k_cut_drop"), num("a1_s" + str(s) + "_copy_top1"), num("a1_s" + str(s) + "_copy_loss"),
      num("a2_s" + str(s) + "_prev_score"), num("a2_s" + str(s) + "_induction"), num("a2_s" + str(s) + "_single_head_k_cut_drop"), num("a2_s" + str(s) + "_copy_top1"), num("a2_s" + str(s) + "_copy_loss"))).flatten(),
  ),
  caption: [Addendum-1 runs per seed, recomputed by the audit with an independent forward pass (held-out random spans). prev: best layer-0 previous-token score; ind.: induction mass of the selected layer-1 head; K cut: relative drop of that mass when the selected layer-0 head's write is removed from its keys; top-1 and loss (nats): next-token prediction at copy positions. Textbook circuit: A1 #num("a1_textbook_k")/5, A2 #num("a2_textbook_k")/5; with heads selected on the first half of the spans and scored on the second: A1 #num("a1_split_half_k")/5, A2 #num("a2_split_half_k")/5.],
) <tab:addendum>

*A2 layer-0 heads* (audit check X4). The best duplicate-token scores of the A2 layer-0 heads are #num("x4_a2_dup_max_seeds") and their best previous-token (offset-1) scores #num("x4_a2_off1_max_seeds"), so no A2 seed has either a previous-token or a duplicate-token head; A1 seeds have #num("x4_a1_dup_max_seeds") and #num("x4_a1_off1_max_seeds").

*Query-side cuts* (exploratory, promised by the addendum and computed by the audit). Removing the selected layer-0 head's write from the induction head's query lowers its induction mass by #num("a1_single_head_q_cut_drop_seeds") in A1 and #num("a2_single_head_q_cut_drop_seeds") in A2. Removing all layer-0 writes (with MLP0 in A1) from the query lowers it by #num("a1_all_layer0_q_cut_drop_seeds") (A1) and #num("a2_all_layer0_q_cut_drop_seeds") (A2), and from the keys by #num("a1_all_layer0_k_cut_drop_seeds") (A1) and #num("a2_all_layer0_k_cut_drop_seeds") (A2). The A2 heads thus depend on layer-0 output mainly through their queries (Q-composition), unlike the textbook K-composition.

*Positional-shortcut test* (X4, pre-specified). The partial Spearman correlation between a query's induction mass and its distance to the nearest target, controlling for query position, is #num("x4_a1_rho_seeds") for A1 (95% cluster-bootstrap CIs #num("x4_a1_rho_ci_seeds")) and #num("x4_a2_rho_seeds") for A2 (#num("x4_a2_rho_ci_seeds")). These monotone correlations are small. The distance profile (@fig:spans) shows what they miss: two A2 seeds attend to the target only at intermediate distances. As a post-hoc summary chosen after seeing that figure, the unweighted mean induction mass over distances 3–9 is #num("x4_a2_mass_mid_seeds") for the A2 seeds and over distances ≥ 12 it is #num("x4_a2_mass_far_seeds"); for A1 the same numbers are #num("x4_a1_mass_mid_seeds") and #num("x4_a1_mass_far_seeds").

*Limits of this experiment.* Attention-only and shortformer are changed together, so A2's failure cannot be attributed to either alone. Our attention-only shortformer models are far smaller than ARENA's (`d_model` 768, 12 heads, trained on undocumented data). Random spans have unmarked boundaries, so no Bayes floor is computed for them. From these runs' training logs only the training loss is meaningful; their other logged metrics are grammar-validation metrics of a model trained on random spans.

== G. Independent audit (CPU, `uv run tfviz audit`)

The audit was planned and its checks were pre-specified (`reports/audit/prespec.md`) before any of them was computed. It re-derives the decisions with code that does not share the evaluation pipeline's metric, circuit or ablation modules: a float64 numpy forward pass from the saved weights (`src/tfviz/audit_forward.py`), tested to match TransformerLens on every architecture variant (`tests/test_audit.py`). Outputs are in `results/audit/`.

*G.1 Frozen validation references.* The oracle rows of the preregistration, computed on the validation split before training, as they were used for H2:

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    stroke: hdr,
    table.header[oracle (validation)][$G$][$L_E$][$L_F$][$L_"S1"$][$L_A$],
    [Bayes-optimal], [1], [#num("val_bayes_E")], [#num("val_bayes_F")], [#num("val_bayes_S1")], [#num("val_bayes_A")],
    [IH oracle], [#num("G_ih_val")], [#num("val_ih_E")], [#num("val_ih_F")], [#num("val_ih_S1")], [#num("val_ih_A")],
    [bigram oracle], [0], [#num("val_bigram_E")], [#num("val_bigram_F")], [#num("val_bigram_S1")], [#num("val_bigram_A")],
  ),
  caption: [Oracle losses on the validation split (frozen before training).],
) <tab:valoracles>

*G.2 Recomputation.*
- All #num("au_splits_ok") registered split hashes match.
- The frozen validation references are reproduced: $L_E$ = #num("au_val_L_E_bigram") (bigram), #num("au_val_L_E_bayes") (Bayes), #num("au_val_L_E_ih") (IH), $G_"IH"$ = #num("au_val_G_ih").
- The closed-form Bayes predictor agrees with brute-force enumeration to #num("au_bruteforce_diff").
- For the #num("au_n_runs") decision runs (main, 1-layer, MLP-only, no-repeat), $G$, head scores, the H3 ratio, the wire-cut drop and the copying score are recomputed. The largest difference from the stored point values is #num("au_max_point_diff"), from the H3 ratio of a no-repeat run, whose denominator is near 0. The val-selected heads are the same in #num("au_heads_equal") runs.
- The eight H1–H7 decisions re-derived with independently transcribed rules #num("au_hyp_agree") with the stored ones. A1 and A2 are re-derived as #num("au_A1_status") and #num("au_A2_status").
- CPU drift: re-evaluating `main_s0` on the CPU changes no value by more than #num("au_cpu_drift_max") (#num("au_cpu_drift_pass"); tolerance 1e-4) and selects the same heads.

*G.3 Robustness of H5's copying score (X2).* The preregistered score uses the raw token embedding, although a layer-1 head reads tokens after MLP0 has transformed them. With an effective embedding $W_E + "MLP"_0(W_E + overline(W_"pos"))$ (a variant of the effective embedding $"MLP"_0(W_E)$ of @mcdougall2023 that keeps the direct path), the eigenvalue copying score of the main seeds' selected heads is #num("x2_eig_effective_seeds") (raw: #num("x2_eig_raw_seeds")); #num("x2_eff_k")/5 reach 0.7. An IOI-style top-5 copy fraction @wang2023, computed over the vocabulary rather than over name tokens in prompts, is #num("x2_top5_effective_seeds") (raw: #num("x2_top5_raw_seeds")), against #num("x2_hc_top5_effective") for the hand-crafted head. H5 stays falsified under both variants.

*G.4 Sensitivity criteria by family (X5).* Counts of runs meeting each per-seed criterion (descriptive), and the paired same-seed difference of $G$ from the main runs.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto, 1fr),
    align: (left,) + (right,) * 6 + (left,),
    stroke: hdr,
    table.header[family][n][H1][H4a][H4b][H5][textbook][$G - G_"main"$ (paired seeds)],
    ..("main", "sens_lrlow", "sens_lrhigh", "sens_d16", "sens_d64", "sens_shortformer", "sens_prep025", "sens_prep075", "abl_attnonly", "gram_attnonly_sf", "gram_wide").map(f => (raw(f),
      num("x5_" + f + "_n"), num("x5_" + f + "_H1"), num("x5_" + f + "_H4a"), num("x5_" + f + "_H4b"), num("x5_" + f + "_H5"), num("x5_" + f + "_textbook_on_grammar"),
      if f == "main" { "—" } else { num("x5_" + f + "_dG_seeds") })).flatten(),
  ),
  caption: [H1: best previous-token and $"IS"_"gram"$ scores ≥ 0.4. H4a: the largest K-composition score joins the selected heads. H4b: the single-head key cut removes ≥ 50% of $"IS"_"gram"$. H5: copying score ≥ 0.7. textbook: H1 and H4b. Runs with `prep` change the training repeat probability but are scored on the standard test split.],
) <tab:x5>

*G.5 Other checks.*
- *OOD reference (X6).* The closed-form predictor's top-1 accuracy is #num("x6_bayes_rand") on repeated random words and #num("x6_bayes_shuffled") on copies of shuffled sentences (@sec:ood). These inputs have probability 0 under the training distribution (G.6, Y5), so the values describe the closed form's fallback and its natural extension, not a Bayes-optimal prediction.
- *Composition baseline.* Composition scores of random matrices of the trained shapes average ≈ $1\/sqrt(d_"model")$, as ARENA's baseline exercise checks @arena. TransformerLens's `all_composition_scores` subtracts no baseline, and @elhage2021 subtract the empirical random mean.

*G.6 Independent audit 4.* A second audit, done without relying on reviews 1–3 or on the code of G.2, with its checks pre-specified in `reports/audit/prespec-2.md` and committed before they were computed (review 4). It used no GPU.
- *Recomputation from the text.* The grammar was transcribed from the preregistration table, the Bayes predictor written from the generative process, and a float64 forward pass written from the Framework equations (tested against TransformerLens logits and patterns to $10^(-8)$ for every architecture variant, and against brute-force Bayes enumeration to $10^(-12)$). For all #num("a4_n_runs") evaluated grammar runs (every family, including the sensitivity and addendum runs), the largest difference from the stored point values is #num("a4_max_point") (tolerance $10^(-4)$) and from the bootstrap CI endpoints #num("a4_max_ci") (tolerance $5 dot 10^(-3)$); the same heads are selected in #num("a4_heads_equal") of #num("a4_n_runs"). The #num("a4_span_runs") random-span verdicts agree (#num("a4_span_equal")/#num("a4_span_runs"), largest difference #num("a4_span_max")). Oracle losses match to #num("a4_oracle_max"). Decisions H1–H7, A1 and A2: #num("a4_decisions").
- *Y0.* All #num("a4_y0_n") trained runs match their planned configuration; every training log ends at step 20,000 with finite losses.
- *Y1, exact tests (two-sided Fisher exact test @fisher1935, `scipy.stats.fisher_exact`).* Textbook circuit, A1 vs main on the grammar: #num("a4_count_tb"), $p =$ #num("a4_p_tb"); A1 vs main on the same held-out spans: #num("a4_count_spans"), $p =$ #num("a4_p_spans"); A1 vs main H1: #num("a4_count_h1"), $p =$ #num("a4_p_h1"); lr × 3 vs main: #num("a4_count_lrhigh"), $p =$ #num("a4_p_lrhigh"); shortformer vs main: #num("a4_count_sf"), $p =$ #num("a4_p_sf"); all sensitivity runs vs main: #num("a4_count_sens"), $p =$ #num("a4_p_sens"). Paired same-seed differences of test $G$ (mean [95% t-interval]): main − 1-layer #num("a4_dG_main_minus_base_1layer"); on E_amb #num("a4_dG_main_minus_base_1layer_on_E_amb"); main − attention-only #num("a4_dG_main_minus_abl_attnonly"); main − attention-only + shortformer #num("a4_dG_main_minus_gram_attnonly_sf"); wider − main #num("a4_dG_gram_wide_minus_main"); wider − `d_model` 64 #num("a4_dG_gram_wide_minus_sens_d64").
- *Y2, threshold margins.* Value minus threshold per seed (seeds 0–4; positive passes a "≥" criterion, negative passes a "≤" criterion). Main: H1 previous-token #num("a4_margin_H1_prev"); H1 $"IS"_"gram"$ #num("a4_margin_H1_isgram"); H3 #num("a4_margin_H3_ratio"); H4(b) #num("a4_margin_H4b_drop"); H5 #num("a4_margin_H5_copying"). No-repeat control (≤): H7 $"IS"_"gram"$ #num("a4_margin_H7_isgram"); H7 $G$ #num("a4_margin_H7_G"). Random spans, main architecture (A1): previous-token #num("a4_margin_A1_prev"), induction #num("a4_margin_A1_induction"), drop #num("a4_margin_A1_drop"); attention-only + shortformer (A2): #num("a4_margin_A2_prev"), #num("a4_margin_A2_induction"), #num("a4_margin_A2_drop"). Shifting every threshold by −0.05 or +0.05 changes the number of passing seeds for H1 (#num("a4_y2_H1_m"), #num("a4_y2_H1_0"), #num("a4_y2_H1_p") at −0.05, 0, +0.05) and H5 (#num("a4_y2_H5_m"), #num("a4_y2_H5_0"), #num("a4_y2_H5_p")) but no decision (threshold-sensitive decisions: #num("a4_y2_flips")). Main seed 4's previous-token score (last H1 value above) fails 0.4 but would round to "0.40" at two decimals, so every score compared with a threshold is printed with three decimals.
- *Y3.* In all #num("a4_y3_n") two-layer grammar runs the validation-selected heads are also the test argmax (#num("a4_y3_same")/#num("a4_y3_n")); the smallest validation margin among the main seeds is #num("a4_y3_main_margin").
- *Y4, generator vs Bayes reference.* For a correct posterior predictive $p^*$, $EE[-log p^*(x_(t+1)) - H(p^*_t)] = 0$ at every position. The mean of this gap is #num("a4_D_test_E") on E and #num("a4_D_test_A") on A (test), and #num("a4_D_fresh_E") and #num("a4_D_fresh_A") on 50,000 fresh sequences. The copy rate is #num("a4_copy_rate") over #num("a4_n_slots") sentence slots; the smallest of #num("a4_n_chi2") χ² p-values (copy sources, words within classes, class transitions) is #num("a4_min_chi2_p"). #num("a4_y4").
- *Y5.* All (#num("a4_zero_rand")) scored ood_rand positions and #num("a4_zero_shuf") of scored ood_shuffled positions have a prefix of probability 0 under the training distribution.
- *Y6.* #num("a4_y6_n") across-seed t-intervals leave the range of their metric, all with 3 seeds: #num("a4_y6_list").
- *Y7.* Without the $t = 1 arrow$ BOS entry the main seeds' best previous-token scores are #num("a4_prev_nobos_seeds"); #num("a4_prev_nobos_pass") seed passes 0.4, as with it. Without the $t = 11$ entry, the best $"IS"_"rand"$ of the main seeds is #num("a4_isrand_main_narrow") (with it #num("a4_isrand_main_broad")); for the hand-crafted model #num("a4_isrand_hc_narrow") (with it #num("a4_isrand_hc_broad")).
- *Y8.* The (word, position) reference predictor regenerated with the committed code gives $G =$ #num("posbigram_G") on validation (identical to the stored value) and #num("posbigram_G_test") on test.
