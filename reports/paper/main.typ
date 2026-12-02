// Paper source. Compile with `uv run tfviz paper` (typst-py, root = repository) -> reports/paper.pdf.
// Every result number is read from results/numbers.json (written by `tfviz numbers`); none is typed by hand.
#let n = json("../../results/numbers.json")
#let num(key) = if key in n { n.at(key) } else { "pending" }

#set document(title: "Watching a two-layer transformer learn to copy", author: "Libor \"Burny\" Burian")
#set page(paper: "a4", margin: (x: 2.1cm, y: 2.2cm), numbering: "1")
#set text(font: ("Libertinus Serif", "New Computer Modern"), size: 10pt)
#set par(justify: true, leading: 0.62em)
#set heading(numbering: "1.1")
#show heading: set block(above: 1.2em, below: 0.7em)
#show link: set text(fill: rgb("#0a5cff"))
#set figure(gap: 0.6em)
#show figure.caption: set text(size: 8.5pt)

#align(center)[
  #text(17pt, weight: "bold")[Watching a two-layer transformer learn to copy:\ a verified, interactive visualization of the residual stream, QK/OV circuits and induction heads]
  #v(0.6em)
  #text(11pt)[Libor "Burny" Burian]
  #v(0.2em)
  #text(9pt)[2026-12-02 · code and live site: #link("https://github.com/BurnyCoder/transformer-visualized")[github.com/BurnyCoder/transformer-visualized] · #link("https://burnycoder.github.io/transformer-visualized/")[burnycoder.github.io/transformer-visualized]]
]

#block(inset: (x: 1.2cm))[
  #set text(size: 9pt)
  *Abstract.* We present an interactive, animated visualization of a complete two-layer transformer (attention and MLP blocks, `d_model = 32`, 26-word vocabulary) in which every number on screen is a real activation, recomputed live in the browser and verified against TransformerLens to $10^(-8)$. It shows the residual stream as an exact additive sum, per-head QK and OV circuits, composition between layers, and autoregressive decoding with a KV cache. To make the displayed mechanisms trustworthy we pair the tool with a preregistered study. We train the model on a toy grammar whose sentences sometimes repeat. For this data, an exact Bayes-optimal predictor and prefix-measurable evaluation masks allow us to measure how much of the achievable in-context gain a model realises (the gain fraction $G$). We ship a hand-crafted model of identical shape whose every weight has a named job. On the test split the main model reaches $G =$ #num("main_G_ci") (mean over #num("main_n") seeds, 95% t-interval). The hand-crafted model reaches #num("handcrafted_G"), and untrained controls reach #num("random_G").
  The preregistered hypotheses about induction-circuit emergence (H1), in-context gain (H2), causal necessity (H3), K-composition (H4), copying (H5), the need for two layers (H6a) and for attention (H6b), and the data control (H7) were decided as: H1 #num("H1_status")\; H2 #num("H2_status")\; H3 #num("H3_status")\; H4 #num("H4_status")\; H5 #num("H5_status")\; H6a #num("H6a_status")\; H6b #num("H6b_status")\; H7 #num("H7_status").
]

= Introduction

Interactive explainers have made transformers more approachable. Transformer Explainer @cho2024 runs GPT-2 in the browser, bbycroft's LLM visualization draws every operation of a small GPT @bycroft2023, and Unfolded animates GPT-2 with a KV cache @unfolded. Yet our review of 21 tools (`reports/state-of-the-art-review.md`) found none that shows, on one model, the five ideas that the mechanistic-interpretability literature uses to explain how transformers compute @elhage2021:
(A1) the residual stream as an additive communication channel,
(A2) the per-head QK and OV circuits,
(A3) real numbers,
(A4) autoregressive decoding with a KV cache, and
(A5) composition between layers, such as a previous-token head feeding an induction head @olsson2022.
Scale is one obstacle. A full QK circuit of GPT-2 is a $50,257 times 50,257$ matrix. LayerNorm is another: it rescales every component's write, so the residual stream is a sum only "up to a variable scaling" @elhage2021.

We therefore build the smallest complete transformer whose internals fit on screen, and remove LayerNorm and biases exactly as the Framework paper does in its analysis. A visualization of a *trained* network still only shows what that network happens to do. To avoid explaining mechanisms that are not there, we (i) design data for which the optimal predictor is known exactly; (ii) preregister quantitative hypotheses about the circuit before training (git tag `prereg-v1`); and (iii) provide a hand-crafted model of the same shape as a ground truth for every view.

*Contributions.*
- An open-source web tool covering A1–A5 on one model. Its TypeScript forward pass, KV-cache decoder and path expansion are unit-tested against PyTorch (§6).
- A toy task with an exact closed-form Bayes-optimal predictor and prefix-measurable masks, which together define a metric of in-context learning that cannot be gamed (§3).
- A hand-crafted two-layer transformer that implements bigram statistics with a ReLU lookup MLP and one-word induction through K-composition, with a BOS attention sink (§4.3).
- A preregistered evaluation of whether, and how, a `d_model = 32` model with MLPs and no LayerNorm forms the induction circuit, with baselines, controls, ablations and sensitivity runs (§7).
- An exact 36-term path expansion of a two-layer model *with* MLPs, obtained by freezing ReLU gates as well as attention patterns. This extends the attention-only expansion of @elhage2021.

= Background and related work

*Transformer circuits.* @elhage2021 view the residual stream as a linear channel that every head and MLP reads from and adds to. A head factorises into a QK circuit $W_Q^T W_K$ (where to attend) and an OV circuit $W_O W_V$ (what to write). The logits of an attention-only model expand into a direct path, individual heads and virtual heads. Heads compose through their queries, keys or values, measured by Frobenius-norm composition scores. In two-layer models an *induction head* emerges: through K-composition with a previous-token head it attends to the token after an earlier copy of the current token, then copies it. @olsson2022 link induction heads to in-context learning and an abrupt phase change during training.

*Small models that learn induction.* Our data follow the "global bigram plus in-context trigger" design of @bietti2023, adapted to readable words. @edelman2024 train two-layer attention-only models with hidden size 16 on in-context Markov chains. @zucchet2025 show that repetition in the data speeds up the emergence of induction. @musat2025 derive a top-down emergence order (copy, then match, then previous-token attention) that we test as an exploratory prediction. @sanford2024 prove that one-layer transformers need size linear in the sequence length for induction. Our metric code follows ARENA chapter 1.2 @arena and TransformerLens @nanda2022.

*Visualizers.* Besides the tools above, CircuitsVis @circuitsvis and BertViz @vig2019 visualize attention patterns, and HeadVis @headvis analyses heads of large models through feature-level QK/OV attributions. A full comparison table is in the state-of-the-art review.

= Task, reference predictors and metric

*Grammar.* 24 words, "." and a start token BOS form a 26-token vocabulary. Every word class has exactly one grammatical role. DET_S $arrow$ (ADJ, prob 0.4) $arrow$ ANIMAL $arrow$ VERB $arrow$ (".", 0.4 | PREP $arrow$ DET_O $arrow$ PLACE $arrow$ "."). The word is uniform within its class. The next-token law inside a *fresh* sentence is therefore an exact bigram chain over words. There are 4,960 sentences of length 4–8.

*Generative process.* A sequence starts with BOS. Each later sentence is, with probability $rho = 0.5$, an exact copy of a uniformly chosen earlier sentence, and otherwise fresh. Sequences are truncated to 24 tokens. Training data are sampled fresh at every step. Validation and test sets (10,000 sequences each) and two OOD probes come from disjoint `SeedSequence` spawn keys, and their SHA-256 hashes are registered.

*Bayes-optimal predictor.* Let $s_1, dots, s_K$ be the completed sentences and $u$ (length $L$) the current partial sentence. The posterior weights are
$w_"fresh" prop (1 - rho [K >= 1]) product_m P(u_m | u_(m-1))$ and $w_j prop (rho \/ K) bb(1)[s_j "starts with" u]$, and
$ p^*(w) = w_"fresh" P(w | x_t) + sum_j w_j bb(1)[s_j [L+1] = w], quad pi_t = 1 - w_"fresh". $
This is exact because copy sources are chosen among the *realised* earlier sentences. We verify it against brute-force enumeration of all hidden copy decisions and against Monte Carlo frequencies (`tests/test_oracles.py`). We also report a one-word induction (IH) oracle, which mixes the bigram distribution with a uniform distribution over the words that followed earlier occurrences of the current word, using one weight per class fitted on validation data.

*Masks and the gain fraction.* Positions are selected from the visible prefix only:
- *E*: $pi_t >= 0.9$ and the grammar is not deterministic. These are the positions where copying pays.
- *F*: $pi_t <= 0.1$ after at least one sentence. Copying here would be a false positive.
- *S1*: the first sentence.
- *A*: all positions.

By Gibbs' inequality no predictor beats Bayes on such sets in expectation. Our primary metric is
$ G = (L_E ("bigram") - L_E ("model")) / (L_E ("bigram") - L_E ("Bayes")), $
the share of the achievable in-context gain that a model realises. On validation data $L_E$ is #num("val_bigram_E") (bigram), #num("val_ih_E") (IH oracle) and #num("val_bayes_E") (Bayes), so the IH oracle has $G_"IH" =$ #num("G_ih_val"). Confidence intervals are cluster-bootstrapped over sequences (10,000 resamples). Across seeds we report means with 95% t-intervals.

= Models

== Architecture and training
All models are TransformerLens 3.9.0 `HookedTransformer`s with 2 layers, 2 heads per layer of size 8, a ReLU MLP of width 64, `d_model = 32`, learned positions, no LayerNorm and all biases frozen at zero. Training uses AdamW (β = 0.9, 0.98, weight decay 0.01), 500 warmup steps followed by cosine decay to 10%, gradient clipping at 1, batch 256 and 20,000 steps.

The learning rate and positional type were fixed by a preregistered pilot on validation data (seeds 100–102). It chose #num("pilot_pos") positions and lr = #num("pilot_lr"), with mean validation $G =$ #num("pilot_meanG").

Confirmatory runs use seeds 0–4. Seed 0 is the model shown in the web app, fixed before training.

== Baselines, controls and ablations
- *Baselines.* A 1-layer model, and an MLP-only model with every $W_O$ frozen at zero.
- *Controls.* Training data without repeats ($rho = 0$), and untrained random initialisations.
- *Architectural ablation.* An attention-only 2-layer model.
- *Inference-time interventions.* Zero and mean ablation of each head and MLP, and a *K-composition wire cut*: the previous-token head's write is removed from the induction head's key input only.
- *Sensitivity runs.* lr $times 1\/3$ and $times 3$; `d_model` 16 and 64; shortformer positions; training $rho$ = 0.25 and 0.75.

There are 46 trained runs in total.

== Hand-crafted model
The hand-crafted model uses all 32 dimensions as named subspaces:
- a 6-bit even-parity word "barcode";
- a two-frequency positional code;
- the previous word's barcode, written by L0H0;
- the copied word's barcode, written by L1H0;
- eight next-class log-probabilities, written by MLP0;
- a constant dimension;
- a BOS flag.

L0H0 attends to position $i-1$ through rotated positional codes. L1H0 matches the current barcode against each key's previous-word barcode (K-composition), with a BOS sink when nothing matches. Each MLP0 neuron fires for exactly one word, a nonlinear lookup. The unembedding adds $alpha_c$ times the copy match to the grammar log-probabilities. For a suitable $alpha_c$ this is exactly a Bayes-style mixture. Ten scalar dials were tuned on validation data. The construction is in `docs/model-math.md` and is tested in `tests/test_handcrafted.py`.

= Analyses
- Previous-token score: mean attention from $t$ to $t-1$.
- In-distribution induction score $"IS"_"gram"$: attention mass on positions just after earlier copies of the current token, averaged over E.
- Classic induction score on repeated random words.
- OV copying score $sum lambda \/ sum |lambda|$ @elhage2021.
- Q/K/V composition scores against a random-matrix baseline.
- Ablations and wire cuts.
- Term importance by path order. With patterns and ReLU gates frozen, the logits are exactly $W_U (1 + M_1)(1 + A_1)(1 + M_0)(1 + A_0) x_0$, which expands into 36 paths whose sum is checked to equal the logits to $10^(-9)$.

The "induction" and "previous-token" heads analysed in H3–H5 are selected on validation data before test evaluation.

= The visualization
The page, built with Svelte 5, recomputes everything live when the sentence, model, checkpoint or interventions change. Its parts:
- A 22-step animated forward pass. Each step comes with a plain-language explanation, its equation and a link to the corresponding Framework section.
- A metro-map view of the residual stream: heads and MLPs are branch stations that read from the trunk and rejoin it at a "+", with a dashed K-composition line.
- KV-cache generation, which displays the per-head K/V tables and the measured difference from a full recomputation.
- Direct logit attribution and a logit lens.
- Full QK/OV circuits with eigenvalues, composition scores, the K-composition circuit, and a path-expansion explorer.
- A training-step slider over 16 checkpoints of the trained model.
- An Evidence tab, generated from the results files.

The vitest suite checks the TypeScript forward pass against float64 TransformerLens caches ($<= 10^(-8)$ on every hook), KV-cache decoding against full recomputation, the path-sum identity, composition scores and the Bayes oracle.

= Results
#include "results.typ"

= Discussion and limitations
#include "discussion.typ"

= Conclusion
#include "conclusion.typ"

#bibliography("refs.bib", style: "ieee")

#pagebreak()
= Appendix
#include "appendix.typ"

#heading(numbering: none)[AI statement]
Claude Code (Anthropic) wrote this codebase and this paper. Human cleanup and rewriting are in progress. A human (the author) provided the exact specification that Claude Code executed.
