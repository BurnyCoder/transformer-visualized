// Results section (included from main.typ). All numbers: results/numbers.json via num(key).
#let n = json("../../results/numbers.json")
#let num(key) = if key in n { n.at(key) } else { "pending" }

== Main result: near-optimal in-context prediction

@tab:main lists every model family on the test split. The main two-layer model realises almost all of the achievable in-context gain: $G =$ #num("main_G_ci") over #num("main_n") seeds. This is above the one-word induction oracle on the same split ($G_"IH" =$ #num("test_G_ih"); #num("G_ih_val") on validation data) and close to the Bayes-optimal reader. Its loss on the first sentence, #num("main_loss_S1") nats, matches the bigram oracle (#num("test_bigram_S1") on the same split): the grammar is learned, and the gain on E comes from copying.

The hand-crafted model, which implements one-word induction by construction, reaches $G =$ #num("handcrafted_G"). Untrained models reach $G =$ #num("random_G_ci"): far worse than grammar alone, as expected for nearly uniform predictions.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { none },
    table.header[model][$G$ (95% CI)][$L_E$][$L_F$][$L_"S1"$][$L_A$],
    [Bayes-optimal], [1], [#num("test_bayes_E")], [#num("test_bayes_F")], [#num("test_bayes_S1")], [#num("test_bayes_A")],
    [IH oracle], [#num("test_G_ih")], [#num("test_ih_E")], [#num("test_ih_F")], [#num("test_ih_S1")], [#num("test_ih_A")],
    [*2-layer (main)*], [*#num("main_G_ci")*], [#num("main_loss_E")], [#num("main_loss_F")], [#num("main_loss_S1")], [#num("main_loss_A")],
    [wide heads ($d_"head" = 32$)], [#num("gram_wide_G_ci")], [#num("gram_wide_loss_E")], [#num("gram_wide_loss_F")], [#num("gram_wide_loss_S1")], [#num("gram_wide_loss_A")],
    [attention-only 2-layer], [#num("abl_attnonly_G_ci")], [#num("abl_attnonly_loss_E")], [#num("abl_attnonly_loss_F")], [#num("abl_attnonly_loss_S1")], [#num("abl_attnonly_loss_A")],
    [attention-only + shortformer], [#num("gram_attnonly_sf_G_ci")], [#num("gram_attnonly_sf_loss_E")], [#num("gram_attnonly_sf_loss_F")], [#num("gram_attnonly_sf_loss_S1")], [#num("gram_attnonly_sf_loss_A")],
    [1-layer], [#num("base_1layer_G_ci")], [#num("base_1layer_loss_E")], [#num("base_1layer_loss_F")], [#num("base_1layer_loss_S1")], [#num("base_1layer_loss_A")],
    [MLP-only ($W_O = 0$)], [#num("base_mlponly_G_ci")], [#num("base_mlponly_loss_E")], [#num("base_mlponly_loss_F")], [#num("base_mlponly_loss_S1")], [#num("base_mlponly_loss_A")],
    [no repeats in training], [#num("ctrl_norep_G_ci")], [#num("ctrl_norep_loss_E")], [#num("ctrl_norep_loss_F")], [#num("ctrl_norep_loss_S1")], [#num("ctrl_norep_loss_A")],
    [hand-crafted], [#num("handcrafted_G")], [#num("handcrafted_loss_E")], [#num("handcrafted_loss_F")], [#num("handcrafted_loss_S1")], [#num("handcrafted_loss_A")],
    [untrained], [#num("random_G_ci")], [#num("random_loss_E")], [#num("random_loss_F")], [#num("random_loss_S1")], [#num("random_loss_A")],
    [bigram oracle], [0], [#num("test_bigram_E")], [#num("test_bigram_F")], [#num("test_bigram_S1")], [#num("test_bigram_A")],
  ),
  caption: [Test-split results. Trained families: mean over seeds with 95% t-interval (5 seeds; 3 for wide heads and attention-only + shortformer, which come from addendum 1). Hand-crafted model: cluster-bootstrap CI over sequences. Losses in nats per prediction on the masks E (copying pays), F (copying would be wrong), S1 (first sentence) and A (all). The oracle rows are computed on the test split as descriptive references; H2 is decided against the IH oracle's frozen validation value (Appendix G.1 lists the validation oracle rows).],
) <tab:main>

#figure(image("figures/gain_by_group.png", width: 100%), caption: [Gain fraction $G$ on the test split by model family: seed dots, mean (large dot) and 95% t-interval. (a) Full range: untrained models are far below the bigram oracle. (b) Zoom on the families with $G >= 0.8$; the x-axis starts at 0.8.]) <fig:groups>

== Preregistered hypotheses

#figure(
  table(
    columns: (auto, 1fr, auto),
    align: (left, left, left),
    stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { none },
    table.header[][evidence][decision],
    [H1 emergence], [#num("H1_summary")], [#num("H1_status")],
    [H2 gain], [#num("H2_summary")], [#num("H2_status")],
    [H3 necessity], [#num("H3_summary")], [#num("H3_status")],
    [H4 K-composition], [#num("H4_summary")], [#num("H4_status")],
    [H5 copying], [#num("H5_summary")], [#num("H5_status")],
    [H6a two layers], [#num("H6a_summary")], [#num("H6a_status")],
    [H6b attention], [#num("H6b_summary")], [#num("H6b_status")],
    [H7 data control], [#num("H7_summary")], [#num("H7_status")],
  ),
  caption: [Preregistered hypotheses, decided mechanically by `src/tfviz/analyze.py` from the thresholds frozen at `prereg-v1`. H1, H3, H4, H5 and H7 are decided per seed: supported if ≥ 4/5 seeds pass, falsified if ≤ 2/5, otherwise inconclusive. H2, H6a and H6b compare seed means with preregistered thresholds (H2 also requires every seed's CI to exclude 0; H6a also requires separated t-intervals). The independent audit recomputes all eight decisions from the weights and finds the same statuses (Appendix G).],
) <tab:hyp>

The behavioural hypotheses (H2, H3) are supported, but the mechanistic hypotheses about the *textbook* circuit (H1, H4, H5) are falsified for the main configuration. A layer-1 head places at least 0.4 of its attention on "the token after an earlier copy of the current token" ($"IS"_"gram" >= 0.4$) in #num("main_n_isgram_ge") of #num("main_n_seeds") seeds, but this score does not establish an induction head here (@sec:x1). The textbook *wiring* is mostly missing. Only #num("main_n_prev_ge") of #num("main_n_seeds") seeds have a layer-0 previous-token head, and the selected layer-1 head's keys do not read a single layer-0 head directly. The best layer-0 previous-token scores (H0 / H1) per seed are #num("run_main_s0_prev"), #num("run_main_s1_prev"), #num("run_main_s2_prev"), #num("run_main_s3_prev") and #num("run_main_s4_prev"): only one seed passes the preregistered 0.4 threshold, and one more falls just short. Removing the selected layer-0 head's write from the selected layer-1 head's keys barely changes that head's $"IS"_"gram"$. The relative drops per seed are #num("run_main_s0_kwire"), #num("run_main_s1_kwire"), #num("run_main_s2_kwire"), #num("run_main_s3_kwire") and #num("run_main_s4_kwire"). The selected layer-1 head nevertheless matters causally (H3).

#figure(image("figures/training_curves.png", width: 100%), caption: [Training dynamics on validation data, all five main seeds (seed 0 bold): in-context gain $G$, best layer-0 previous-token score and best layer-1 $"IS"_"gram"$. Reference lines: the IH oracle's $G$; the previous-token score of uniform causal attention; the preregistered 0.4 threshold; and the mean best $"IS"_"gram"$ of untrained and of 1-layer models (which have no composition between layers).]) <fig:train>

== Audit check X1: induction, or attention to class-appropriate words? <sec:x1>

In this grammar every induction target is also an earlier word of the class that grammatically follows the current word. $"IS"_"gram"$ therefore cannot tell an induction head from a head that attends to class-appropriate earlier words. Indeed, 1-layer models, which have no composition between layers, reach a mean best $"IS"_"gram"$ of #num("base_1layer_isgram") (main: #num("main_isgram")). The best layer-0 head of each grammar-trained run reaches #num("l0_isgram_range"), although layer 0 cannot use an earlier head's output. This check (post hoc, pre-specified in `reports/audit/prespec.md` before it was computed) separates the two on E_amb, the #num("x1_frac_amb") of E positions where at least two distinct grammatical candidates occur in the context. There a class lookup cannot single out the copied word (@fig:x1).

- *Loss.* On E_amb the main models keep $G =$ #num("x1_main_G_amb") (seeds #num("x1_main_G_amb_seeds")). The 1-layer models fall to #num("x1_base_1layer_G_amb"), the attention-only models to #num("x1_abl_attnonly_G_amb"), the IH oracle to #num("x1_ih_G_amb") and the hand-crafted model to #num("x1_hc_G_amb"). A class-successor oracle, which copies uniformly among grammatical candidates, reaches #num("x1_class_G_amb") (#num("x1_class_G_E") on all of E). The two-layer models therefore do resolve which earlier word to copy, and do so better than the one-word induction oracle.
- *Attention.* The selected layer-1 head's preference for induction targets among the candidates, $A(T)\/A(C) - |T|\/|C|$, is #num("x1_main_stat") for the main models (seeds #num("x1_main_stat_seeds")), #num("x1_base_1layer_stat") for the 1-layer models and #num("x1_hc_stat") for the hand-crafted model. The main model beats its same-seed 1-layer model by the pre-specified margin of 0.10 in #num("x1_stat_diff_k") of 5 pairs (differences #num("x1_stat_diff_seeds")), short of the pre-specified 4/5.

Following the pre-specified wording rule, we describe the trained models' layer-1 heads as showing *#num("x1_wording")* ($"IS"_"gram" >= 0.4$), not as induction heads. Their copying advantage on E_amb shows that the network as a whole matches the current word to its earlier occurrence; which components do so is not established, since the single selected head's attention does not show it consistently.

#figure(image("figures/class_lookup_check.png", width: 100%), caption: [Audit check X1 (test split). (a) $G$ on all copy positions E and on the ambiguous subset E_amb, per seed, for trained families, the hand-crafted model and the oracles. (b) Preference of the selected head for induction targets among the grammatical candidates, 1-layer vs main model, lines joining same-seed pairs.]) <fig:x1>

== Where the computation happens (ablations and paths)

Mean-ablating MLP0 or MLP1 raises the copy-position loss more than ablating any single head, in every seed (@fig:abl). Ablating MLP0 also removes the grammar lookup, so this increase is not specific to copying. Term importance (@fig:ti, Appendix @tab:ti) gives $L_E$ when only paths up to a given order are kept, with patterns and ReLU gates frozen from the full forward pass. Keeping all orders recovers the full loss in every seed by construction. Keeping orders ≤ 2 leaves a much higher loss in every seed (for seed 0: #num("run_main_s0_ti2_E") at order ≤ 2, #num("run_main_s0_ti3_E") at order ≤ 3 and #num("run_main_s0_ti4_E") with all orders), so paths of order 3 or 4, which pass through several components such as MLP0 → layer-1 head → MLP1, carry much of the copying. The truncation is not monotone in order for three seeds (seed 4: #num("run_main_s4_ti1_E"), #num("run_main_s4_ti2_E"), #num("run_main_s4_ti3_E") at orders ≤ 1, ≤ 2, ≤ 3), so the loss at a partial order does not measure the importance of that order cleanly. In the hand-crafted model all of the copying lives in first-order terms (#num("run_handcrafted_ti1_E") at order 1).

#figure(image("figures/ablations.png", width: 75%), caption: [Increase in copy-position loss $L_E$ when one component is mean-ablated (main seeds; bars are means, dots are seeds).]) <fig:abl>
#figure(image("figures/term_importance.png", width: 60%), caption: [$L_E$ when only paths up to a given order are kept (attention patterns and ReLU gates frozen from the full forward pass; first 2,000 test sequences). All five main seeds (seed 0 bold) and the hand-crafted model.]) <fig:ti>

== Attention patterns and output examples

#figure(image("figures/attention_patterns.png", width: 100%), caption: [Attention patterns of all four heads on a sentence that is repeated: trained (seed 0), hand-crafted and untrained models.]) <fig:att>
#figure(image("figures/output_examples.png", width: 100%), caption: [Greedy continuations of three fixed prompts by one model per family (seed 0 of the trained families, the hand-crafted model and one untrained control). The third prompt is ungrammatical. Greedy decoding shows only the most likely token at each step, so these are illustrations; @tab:main measures copying.]) <fig:ex>

== Out-of-distribution copying <sec:ood>

On repeated random words, top-1 copy accuracy in the second copy is #num("main_ood_rand_top1") for the main model and #num("run_handcrafted_ood_rand") for the hand-crafted one. On copies of shuffled (ungrammatical) sentences it is #num("main_ood_shuffled_top1") and #num("run_handcrafted_ood_shuf"). Audit check X6 computes the Bayes-optimal predictor for the training distribution at the same positions. On repeated random words it reaches only #num("x6_bayes_rand"), so this probe lies outside what the training distribution rewards and says little about the models. On shuffled sentences it copies almost perfectly (#num("x6_bayes_shuffled")), because an earlier sentence is the only hypothesis that explains an ungrammatical prefix. The models copy far less than this Bayes-optimal reader: their copying is restricted to grammatical continuations, more strictly than the optimal predictor for the training data. In the hand-crafted model this follows from its unembedding, which adds the copy signal to the grammar log-probabilities. The trained models behave similarly, which suggests, but does not show, a similar gating.

== Sensitivity <sec:sens>

@fig:sens shows $G$ for the preregistered sensitivity variants (3 seeds each). Paired with the same-seed main runs, $G$ changes by #num("x5_sens_lrhigh_dG_seeds") at lr × 3, #num("x5_sens_lrlow_dG_seeds") at lr ÷ 3, #num("x5_sens_d64_dG_seeds") at `d_model` 64 and #num("x5_sens_d16_dG_seeds") at `d_model` 16. Audit check X5 applies the per-seed criteria of H1, H4 and H5 to each of the #num("x5_all_sensitivity_n") sensitivity runs (descriptive; no hypothesis is decided):
- H1-style (previous-token and $"IS"_"gram"$ heads ≥ 0.4): #num("x5_all_sensitivity_H1")/#num("x5_all_sensitivity_n") runs;
- H4(b)-style (single-head key cut removes ≥ 50%): #num("x5_all_sensitivity_H4b")/#num("x5_all_sensitivity_n");
- H5-style (copying score ≥ 0.7): #num("x5_all_sensitivity_H5")/#num("x5_all_sensitivity_n");
- both H1- and H4(b)-style ("textbook on the grammar"): #num("x5_all_sensitivity_textbook_on_grammar")/#num("x5_all_sensitivity_n") (#num("x5_textbook_runs")).

The absence of the textbook circuit is thus typical across the sensitivity grid, but not universal: it appears in one run at the higher learning rate (mean $G =$ #num("sens_lrhigh_G")) and in one run with shortformer positions. The pilot's learning rate was the largest in its grid (Appendix A), so the main configuration sits at an edge of the learning-rate range that matters for the mechanism; lowering the learning rate also lowers $G$. Per-family counts are in Appendix G.4.

#figure(image("figures/sensitivity.png", width: 80%), caption: [Gain fraction of the sensitivity variants (3 seeds each) next to the main configuration (5 seeds): seed dots, mean and 95% t-interval. The x-axis does not start at 0.]) <fig:sens>

== Follow-up control: the textbook circuit on random spans (addendum 1) <sec:addendum>

Preregistration addendum 1 (git tag `prereg-addendum-1`, registered before these runs) asked whether our architecture can form the textbook circuit at all. Trained on repeated random-word spans and measured on held-out spans, our architecture forms it in #num("a1_textbook_k") of 5 seeds (A1 #num("A1_status")): previous-token scores #num("a1_prev_score_seeds"), induction attention #num("a1_induction_seeds"), and single-head key cuts that remove #num("a1_single_head_k_cut_drop_seeds") of it. The attention-only shortformer architecture forms it in #num("a2_textbook_k") of 5 seeds (A2 #num("A2_status")). Its layer-0 heads attend to the previous token less than uniform causal attention would (#num("a2_prev_score_seeds"), against about #num("uniform_prev")), yet its layer-1 heads put #num("a2_induction_seeds") of their attention on the induction target, mainly through Q-composition (a query-side cut of one layer-0 head removes #num("a2_single_head_q_cut_drop_seeds") of it), and it copies less accurately (top-1 #num("a2_copy_top1_seeds") vs #num("a1_copy_top1_seeds") for A1). Two of its five seeds attend to the target only when it lies within a band of distances (@fig:spans), a pattern consistent with the positional shortcuts of @kawata2025. Selecting heads on one half of the held-out spans and scoring on the other gives the same verdicts (A1 #num("A1_split_half"), A2 #num("A2_split_half")). Details, the confounds of this design and further columns are in Appendix F.

This suggests that the main configuration's lack of a textbook circuit on the grammar reflects the grammar data, which can be fitted without it, rather than an inability of the architecture: the same architecture forms the circuit when the data offer no grammatical shortcut.

#figure(image("figures/spans_distance_check.png", width: 75%), caption: [Audit check X4 (post hoc). Induction mass of the selected layer-1 head vs distance from the query to its nearest induction target, on held-out random spans; one line per seed. Two attention-only shortformer seeds (A2) attend to the target only at intermediate distances.]) <fig:spans>
