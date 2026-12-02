// Appendix (included from main.typ). Numbers from results/numbers.json.
#let n = json("../../results/numbers.json")
#let num(key) = if key in n { n.at(key) } else { "pending" }

== A. Pilot (preregistered rule, validation split)
Full-validation $G$ per pilot seed (100 / 101 / 102), standard positions:
- lr 3e-4: #num("pilot_standard_0.0003")
- lr 1e-3: #num("pilot_standard_0.001")
- lr 3e-3: #num("pilot_standard_0.003")

The rule chose lr = #num("pilot_lr"), with #num("pilot_pos") positions. This lr is the largest value in the grid. The preregistered sensitivity runs at lr × 3 and lr ÷ 3 (@fig:sens) check this edge.

== B. Hand-crafted dials (tuned on val[:2000])
- Match strength $lambda =$ #num("hc_lam").
- BOS-sink score $sigma =$ #num("hc_sink").
- Copy strengths $alpha_c$ per target class: #num("hc_alpha").

The construction and its tests are in `src/tfviz/handcrafted.py` and `tests/test_handcrafted.py`.

== C. Exploratory mechanism analyses (validation split; not preregistered as hypotheses)

*Attention offsets.* For each main seed, the mean attention of each layer-0 head on the current token (offset 0) and on the previous token (offset 1):
- seed 0: L0H0 #num("ex_main_s0_L0H0_off0") / #num("ex_main_s0_L0H0_off1"), L0H1 #num("ex_main_s0_L0H1_off0") / #num("ex_main_s0_L0H1_off1")
- seed 1: L0H0 #num("ex_main_s1_L0H0_off0") / #num("ex_main_s1_L0H0_off1"), L0H1 #num("ex_main_s1_L0H1_off0") / #num("ex_main_s1_L0H1_off1")
- seed 2: L0H0 #num("ex_main_s2_L0H0_off0") / #num("ex_main_s2_L0H0_off1"), L0H1 #num("ex_main_s2_L0H1_off0") / #num("ex_main_s2_L0H1_off1")
- seed 3: L0H0 #num("ex_main_s3_L0H0_off0") / #num("ex_main_s3_L0H0_off1"), L0H1 #num("ex_main_s3_L0H1_off0") / #num("ex_main_s3_L0H1_off1")
- seed 4: L0H0 #num("ex_main_s4_L0H0_off0") / #num("ex_main_s4_L0H0_off1"), L0H1 #num("ex_main_s4_L0H1_off0") / #num("ex_main_s4_L0H1_off1")

For comparison, the hand-crafted L0H0 scores #num("ex_handcrafted_L0H0_off0") / #num("ex_handcrafted_L0H0_off1"). Mean attention of the layer-0 heads on sentence-initial determiners (H0 / H1): seed 0 #num("ex_main_s0_L0H0_detS") / #num("ex_main_s0_L0H1_detS"), seed 1 #num("ex_main_s1_L0H0_detS") / #num("ex_main_s1_L0H1_detS"), seed 2 #num("ex_main_s2_L0H0_detS") / #num("ex_main_s2_L0H1_detS"), seed 3 #num("ex_main_s3_L0H0_detS") / #num("ex_main_s3_L0H1_detS"), seed 4 #num("ex_main_s4_L0H0_detS") / #num("ex_main_s4_L0H1_detS").

*Composition through queries or keys.* @tab:cuts gives $"IS"_"gram"$ of every layer-1 head when layer-0 writes are removed from its key input (K) or its query input (Q). "attn0" removes the direct writes of both layer-0 heads; "+MLP0" also removes MLP0's output, which can relay layer-0 attention output to later layers.

#figure(
  table(
    columns: 7,
    align: (center, center, right, right, right, right, right),
    stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { none },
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
  caption: [Exploratory input cuts (validation split). The hand-crafted induction head loses all induction attention when layer-0 writes are cut from its keys, and none when they are cut from its query (pure K-composition). In the trained models, cutting layer-0 attention alone from the keys changes little, while also cutting MLP0 removes most of it. This is consistent with K-composition routed through MLP0; the query side contributes less.],
) <tab:cuts>

*Emergence order* (first validation step at which each criterion holds). Seed 0:
- first-sentence loss within 0.05 of the bigram oracle: step #num("ex_main_s0_order_S1_within_0.05_of_bigram")
- $G$ at half its final value: step #num("ex_main_s0_order_G_half_final")
- best L1 $"IS"_"gram"$ ≥ 0.4: step #num("ex_main_s0_order_isgram_L1_ge_0.4")
- best L0 previous-token score ≥ 0.4: #num("ex_main_s0_order_prev_L0_ge_0.4")

Seed 1, the only seed with a previous-token head:
- $"IS"_"gram"$ ≥ 0.4 at step #num("ex_main_s1_order_isgram_L1_ge_0.4")
- previous-token score ≥ 0.4 at step #num("ex_main_s1_order_prev_L0_ge_0.4")

*Prefix-match precision.* This analysis was uninformative. In this grammar most one-token induction targets are also Bayes-optimal targets, so precision cannot separate one-token matching from whole-prefix matching (chance precision ≈ 0.97).

== D. Deviations from the preregistration
- No change to hypotheses, thresholds, data, metrics or the decision rule.
- The extended query/key input-cut analysis (§C) was added after the main results were seen, and is labelled exploratory.
- The first pilot launch crashed (out of memory) before any run finished. It was relaunched with the same specification and 2 parallel workers instead of 4.
- The bootstrap implementation was changed from multinomial draws to index draws with bincount, for speed. Both are the same nonparametric cluster bootstrap and give identical intervals for the same random seed.

== E. Reproducibility
`uv run tfviz all` regenerates every result. Splits are verified by SHA-256 on load, runs are cached by a hash of their spec, and figures and numbers are written by scripts.

Environment: Python 3.12, torch 2.14.1+cu130, TransformerLens 3.9.0, NVIDIA RTX 5070 Laptop GPU; a training run takes about 6 minutes.

Weights, checkpoints and per-run evaluations are on Hugging Face (`BurnyCoder/transformer-visualized-models`); splits are in `BurnyCoder/transformer-visualized-data`.

== F. Control experiment: when does the textbook circuit form? (preregistration addendum 1)
Measured on held-out repeated random-word spans (`src/tfviz/induction_check.py`). Each cell gives the number of seeds with the preregistered *textbook circuit* (a previous-token head scoring ≥ 0.4, induction attention ≥ 0.4, and a single-head key cut that removes ≥ 50% of it), then the exploratory *distributed* verdict (summed previous-token attention, and all layer-0 writes cut from the keys).

#figure(
  table(
    columns: 7,
    align: (left, right, right, right, right, right, right),
    stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { none },
    table.header[family (data, architecture)][textbook][distributed][prev (max)][induction][single-head K cut][all-layer-0 K cut],
    [random spans, main], [#num("ic_ind_spans_textbook")/#num("ic_ind_spans_n")], [#num("ic_ind_spans_distributed")], [#num("ic_ind_spans_prev_score")], [#num("ic_ind_spans_induction")], [#num("ic_ind_spans_single_head_k_cut_drop")], [#num("ic_ind_spans_all_layer0_k_cut_drop")],
    [random spans, attn-only + shortformer], [#num("ic_ind_spans_attnonly_sf_textbook")/#num("ic_ind_spans_attnonly_sf_n")], [#num("ic_ind_spans_attnonly_sf_distributed")], [#num("ic_ind_spans_attnonly_sf_prev_score")], [#num("ic_ind_spans_attnonly_sf_induction")], [#num("ic_ind_spans_attnonly_sf_single_head_k_cut_drop")], [#num("ic_ind_spans_attnonly_sf_all_layer0_k_cut_drop")],
    [grammar, attn-only + shortformer], [#num("ic_gram_attnonly_sf_textbook")/#num("ic_gram_attnonly_sf_n")], [#num("ic_gram_attnonly_sf_distributed")], [#num("ic_gram_attnonly_sf_prev_score")], [#num("ic_gram_attnonly_sf_induction")], [#num("ic_gram_attnonly_sf_single_head_k_cut_drop")], [#num("ic_gram_attnonly_sf_all_layer0_k_cut_drop")],
    [grammar, wide heads (d_head 32)], [#num("ic_gram_wide_textbook")/#num("ic_gram_wide_n")], [#num("ic_gram_wide_distributed")], [#num("ic_gram_wide_prev_score")], [#num("ic_gram_wide_induction")], [#num("ic_gram_wide_single_head_k_cut_drop")], [#num("ic_gram_wide_all_layer0_k_cut_drop")],
    [grammar, main (main runs)], [#num("ic_main_textbook")/#num("ic_main_n")], [#num("ic_main_distributed")], [#num("ic_main_prev_score")], [#num("ic_main_induction")], [#num("ic_main_single_head_k_cut_drop")], [#num("ic_main_all_layer0_k_cut_drop")],
    [grammar, attn-only (ablation)], [#num("ic_abl_attnonly_textbook")/#num("ic_abl_attnonly_n")], [#num("ic_abl_attnonly_distributed")], [#num("ic_abl_attnonly_prev_score")], [#num("ic_abl_attnonly_induction")], [#num("ic_abl_attnonly_single_head_k_cut_drop")], [#num("ic_abl_attnonly_all_layer0_k_cut_drop")],
    [hand-crafted], [#num("ic_handcrafted_textbook")/#num("ic_handcrafted_n")], [#num("ic_handcrafted_distributed")], [#num("ic_handcrafted_prev_score")], [#num("ic_handcrafted_induction")], [#num("ic_handcrafted_single_head_k_cut_drop")], [#num("ic_handcrafted_all_layer0_k_cut_drop")],
  ),
  caption: [Circuit verdicts and mean measurements (over seeds) for every family on the same held-out random-span data. Grammar-trained families see random spans out of distribution.],
) <tab:control>
