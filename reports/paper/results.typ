// Results section (included from main.typ). All numbers: results/numbers.json via v(key).
#let n = json("../../results/numbers.json")
#let num(key) = if key in n { n.at(key) } else { "pending" }

== Main result: near-optimal in-context prediction

@tab:main lists every model family on the test split. The main two-layer model realises almost all of the achievable in-context gain: $G =$ #num("main_G_ci") over #num("main_n") seeds. This is above the one-word induction oracle ($G_"IH" =$ #num("G_ih_val") on validation data) and close to the Bayes-optimal reader. Its loss on the first sentence, #num("main_loss_S1") nats, matches the bigram oracle (#num("val_bigram_S1") on validation data). Grammar is learned exactly, and the gain comes only from copying.

The hand-crafted model, which implements one-word induction by construction, reaches $G =$ #num("handcrafted_G"). Untrained models reach $G =$ #num("random_G_ci"): far worse than grammar alone, as expected for nearly uniform predictions.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    stroke: (x, y) => if y == 0 { (bottom: 0.6pt) } else { none },
    table.header[model][$G$ (95% CI)][$L_E$][$L_F$][$L_"S1"$][$L_A$],
    [Bayes-optimal (val)], [1], [#num("val_bayes_E")], [#num("val_bayes_F")], [#num("val_bayes_S1")], [#num("val_bayes_A")],
    [IH oracle (val)], [#num("G_ih_val")], [#num("val_ih_E")], [#num("val_ih_F")], [#num("val_ih_S1")], [#num("val_ih_A")],
    [*2-layer (main)*], [*#num("main_G_ci")*], [#num("main_loss_E")], [#num("main_loss_F")], [#num("main_loss_S1")], [#num("main_loss_A")],
    [attention-only 2-layer], [#num("abl_attnonly_G_ci")], [#num("abl_attnonly_loss_E")], [#num("abl_attnonly_loss_F")], [#num("abl_attnonly_loss_S1")], [#num("abl_attnonly_loss_A")],
    [1-layer], [#num("base_1layer_G_ci")], [#num("base_1layer_loss_E")], [#num("base_1layer_loss_F")], [#num("base_1layer_loss_S1")], [#num("base_1layer_loss_A")],
    [MLP-only ($W_O = 0$)], [#num("base_mlponly_G_ci")], [#num("base_mlponly_loss_E")], [#num("base_mlponly_loss_F")], [#num("base_mlponly_loss_S1")], [#num("base_mlponly_loss_A")],
    [no repeats in training], [#num("ctrl_norep_G_ci")], [#num("ctrl_norep_loss_E")], [#num("ctrl_norep_loss_F")], [#num("ctrl_norep_loss_S1")], [#num("ctrl_norep_loss_A")],
    [hand-crafted], [#num("handcrafted_G")], [#num("handcrafted_loss_E")], [#num("handcrafted_loss_F")], [#num("handcrafted_loss_S1")], [#num("handcrafted_loss_A")],
    [untrained], [#num("random_G_ci")], [#num("random_loss_E")], [#num("random_loss_F")], [#num("random_loss_S1")], [#num("random_loss_A")],
    [bigram oracle (val)], [0], [#num("val_bigram_E")], [#num("val_bigram_F")], [#num("val_bigram_S1")], [#num("val_bigram_A")],
  ),
  caption: [Test-split results (mean over seeds with 95% t-interval for trained families; cluster-bootstrap CI over sequences for the hand-crafted model). Losses in nats per prediction on the masks E (copying pays), F (copying would be wrong), S1 (first sentence) and A (all). Oracle rows are computed on the validation split.],
) <tab:main>

#figure(image("figures/gain_by_group.png", width: 80%), caption: [Gain fraction by model family: seed dots, mean (large dot) and 95% t-interval.]) <fig:groups>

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
  caption: [Preregistered hypotheses, decided mechanically by `src/tfviz/analyze.py` from the thresholds frozen at `prereg-v1` (supported if ≥ 4/5 seeds pass, falsified if ≤ 2/5).],
) <tab:hyp>

The behavioural hypotheses (H2, H3) are supported, but the mechanistic hypotheses about the *textbook* circuit (H1, H4, H5) are falsified for the main model. Induction-style attention itself is common: a layer-1 head places at least 0.4 of its attention on "the token after an earlier copy of the current token" in #num("main_n_isgram_ge") of #num("main_n_seeds") seeds. What is mostly missing is the textbook *wiring*. Only #num("main_n_prev_ge") of #num("main_n_seeds") seeds have a layer-0 previous-token head, and the induction head's keys do not read a single layer-0 head directly. Previous-token attention in layer 0 is weak or partial. The best layer-0 previous-token scores (H0 / H1) per seed are #num("run_main_s0_prev"), #num("run_main_s1_prev"), #num("run_main_s2_prev"), #num("run_main_s3_prev") and #num("run_main_s4_prev"): only one seed passes the preregistered 0.4 threshold, and one more falls just short. Removing the selected layer-0 head's write from the selected layer-1 head's keys barely changes that head's induction attention. The relative drops per seed are #num("run_main_s0_kwire"), #num("run_main_s1_kwire"), #num("run_main_s2_kwire"), #num("run_main_s3_kwire") and #num("run_main_s4_kwire"). The selected layer-1 head nevertheless matters causally (H3), and the layer-1 heads do attend to "the word after an earlier copy of the current word" (best $"IS"_"gram"$: #num("main_isgram")).

#figure(image("figures/training_curves.png", width: 100%), caption: [Training dynamics on validation data, all five main seeds (seed 0 bold): in-context gain $G$, best layer-0 previous-token score and best layer-1 induction score.]) <fig:train>

== Where the computation happens (ablations and paths)

Mean-ablating MLP0 or MLP1 raises the copy-position loss far more than ablating any single head (@fig:abl). Term-importance analysis (@fig:ti) shows the same. For seed 0, keeping only paths of order ≤ 2 leaves $L_E =$ #num("run_main_s0_ti2_E"); adding order-3 paths gives #num("run_main_s0_ti3_E"); the full expansion gives #num("run_main_s0_ti4_E"). Long paths through MLP0, a layer-1 head and MLP1 carry the copying. In the hand-crafted model all of it lives in first-order terms (#num("run_handcrafted_ti1_E") at order 1).

#figure(image("figures/ablations.png", width: 75%), caption: [Increase in copy-position loss when one component is mean-ablated (main seeds).]) <fig:abl>
#figure(image("figures/term_importance.png", width: 60%), caption: [Loss when only paths up to a given order are kept (attention patterns and ReLU gates frozen from the full forward pass).]) <fig:ti>

== Attention patterns and output examples

#figure(image("figures/attention_patterns.png", width: 100%), caption: [Attention patterns of all four heads on a sentence that is repeated: trained (seed 0), hand-crafted and untrained models.]) <fig:att>
#figure(image("figures/output_examples.png", width: 100%), caption: [Greedy continuations of three prompts by each model family (output examples).]) <fig:ex>

== Out-of-distribution copying

None of the models copies arbitrary token sequences. On repeated random words, top-1 copy accuracy in the second copy is #num("main_ood_rand_top1") for the main model and #num("run_handcrafted_ood_rand") for the hand-crafted one. On copies of shuffled (ungrammatical) sentences it is #num("main_ood_shuffled_top1") and #num("run_handcrafted_ood_shuf"). In both models, copying is gated by grammar. In the hand-crafted model this follows from its unembedding, which adds the copy signal to grammar log-probabilities. That the trained models behave the same way suggests they also learned "copy only when the copy is grammatical".

== Sensitivity

#figure(image("figures/sensitivity.png", width: 75%), caption: [Gain fraction of the sensitivity variants (3 seeds each) next to the main configuration.]) <fig:sens>
