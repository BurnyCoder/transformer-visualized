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
  #v(0.1em)
  #text(9pt)[Hypercurious Lab · #link("mailto:burian.lib@gmail.com")[burian.lib\@gmail.com]]
  #v(0.2em)
  #text(9pt)[2026-12-05 · code and live site: #link("https://github.com/BurnyCoder/transformer-visualized")[github.com/BurnyCoder/transformer-visualized] · #link("https://burnycoder.github.io/transformer-visualized/")[burnycoder.github.io/transformer-visualized]]
]

#block(inset: (x: 1.2cm))[
  #set text(size: 9pt)
  *Abstract.* We present an interactive, animated visualization of a complete two-layer transformer (attention and MLP blocks, `d_model = 32`, 26-token vocabulary) in which every number on screen is a real activation, recomputed live in the browser and checked against TransformerLens to $10^(-8)$. It shows the residual stream as an exact additive sum, per-head QK and OV circuits, composition between layers, and autoregressive decoding with a KV cache. To check that the displayed mechanisms are really there, we pair the tool with a preregistered study. We train the model on a toy grammar whose sentences sometimes repeat. For this data an exact Bayes-optimal predictor and prefix-measurable evaluation masks let us measure the share of the achievable in-context gain that a model realises (the gain fraction $G$). A hand-crafted model of identical shape, whose every weight has a named job, serves as ground truth. On the test split the main model reaches $G =$ #num("main_G_ci") (mean over #num("main_n") seeds, 95% t-interval), the hand-crafted model #num("handcrafted_G") and untrained controls #num("random_G").
  The preregistered hypotheses about emergence of the textbook previous-token → induction circuit (H1), in-context gain (H2), causal necessity of a layer-1 head (H3), K-composition (H4), copying (H5), the need for two layers (H6a) and for attention (H6b), and the data control (H7) were decided as: H1 #num("H1_status")\; H2 #num("H2_status")\; H3 #num("H3_status")\; H4 #num("H4_status")\; H5 #num("H5_status")\; H6a #num("H6a_status")\; H6b #num("H6b_status")\; H7 #num("H7_status"). A preregistered follow-up shows that the same architecture does form the textbook circuit when trained on repeated random spans (#num("a1_textbook_k")/5 seeds; addendum hypothesis A1 #num("A1_status")), while an attention-only shortformer variant does not (#num("a2_textbook_k")/5; A2 #num("A2_status")). An independent audit on CPU reproduces every decision from the saved weights with a separate forward pass. It also shows that our in-distribution induction score cannot separate induction from attention to grammatically appropriate earlier words, so we describe the trained models' layer-1 heads in those weaker terms.
]

= Introduction

Interactive explainers have made transformers more approachable. Transformer Explainer @cho2024 runs GPT-2 in the browser, bbycroft's LLM visualization draws every operation of a small GPT @bycroft2023, and Unfolded animates GPT-2 with a KV cache @unfolded. Yet our review of 21 tools (`reports/state-of-the-art-review.md`) found none that combines, on one model:
(a) the residual stream as an additive communication channel @elhage2021,
(b) the per-head QK and OV circuits @elhage2021,
(c) real numbers: every displayed value is an activation of the model,
(d) autoregressive decoding with a KV cache @pope2022, and
(e) composition between layers, such as a previous-token head feeding an induction head @elhage2021 @olsson2022.
Scale is one obstacle. A full QK circuit of GPT-2 is a $50,257 times 50,257$ matrix. LayerNorm is another: it rescales every read of the residual stream, so the contributions of components to the logits are additive only up to an input-dependent scale. The Framework paper notes that, up to a variable scaling, LayerNorm can be merged into adjacent weights @elhage2021.

We therefore build the smallest complete transformer whose internals fit on screen, and train it without LayerNorm and with biases frozen at zero. The Framework paper ignores both in its analysis, although its trained models use LayerNorm @elhage2021; leaving them out of training makes the same analysis exact for our models. A visualization of a *trained* network still only shows what that network happens to do. To avoid explaining mechanisms that are not there, we (i) design data for which the optimal predictor is known exactly; (ii) preregister quantitative hypotheses about the circuit before training (git tag `prereg-v1`); and (iii) provide a hand-crafted model of the same shape as a ground truth for every view.

*Contributions.*
- An open-source web tool covering (a)–(e) on one model. Its TypeScript forward pass is unit-tested against TransformerLens activations to $10^(-8)$; its KV-cache decoder is tested against full recomputation and its path expansion against the logits (@sec:viz).
- A toy task with an exact closed-form Bayes-optimal predictor and prefix-measurable masks, which together define a metric of in-context learning on which no predictor can beat the Bayes-optimal one in expectation (@sec:task).
- A hand-crafted two-layer transformer that implements bigram statistics with a ReLU lookup MLP and one-word induction through K-composition, with a BOS attention sink (@sec:hc).
- A preregistered evaluation of whether, and how, a `d_model = 32` model with MLPs and no LayerNorm forms the induction circuit, with baselines, controls, ablations, sensitivity runs and a preregistered follow-up control (@sec:results).
- Two independent audits, each with its checks pre-specified before they were computed, that recompute every decision from the weights and test the validity of the induction metric, the data generator and the strength of the contrasts the text relies on (Appendix G).
- An exact 36-term path expansion of a two-layer model *with* MLPs, obtained by freezing ReLU gates as well as attention patterns. This extends the attention-only expansion of @elhage2021, using the fact that a ReLU network with a fixed activation pattern is affine @balestriero2018.

= Background and related work

*Transformer circuits.* @elhage2021 view the residual stream as a linear channel that every head and MLP reads from and adds to. A head factorises into a QK circuit $W_Q^T W_K$ (where to attend) and an OV circuit $W_O W_V$ (what to write). The logits of an attention-only model expand into a direct path, individual heads and virtual heads. Heads compose through their queries, keys or values, measured by Frobenius-norm composition scores. In two-layer models an *induction head* emerges: through K-composition with a previous-token head it attends to the token after an earlier copy of the current token, then copies it. @olsson2022 link induction heads to in-context learning and an abrupt phase change during training.

*Small models that learn induction.* Our data are inspired by the global-bigram plus in-context-trigger data of @bietti2023; instead of trigger tokens, whole earlier sentences repeat. @edelman2024 train two-layer attention-only transformers with hidden size 16 on in-context Markov chains. @reddy2023 and @singh2024 study how data properties and circuit components shape the abrupt formation of induction heads on few-shot classification sequences, in two attention layers followed by an MLP classifier @reddy2023 and in two-layer attention-only models @singh2024; @singh2024 find that several induction heads can form and contribute additively. @zucchet2025 show that in-context repetition in the data speeds up the emergence of the induction head that solves their associative-recall task. @musat2025 prove, for a simplified two-layer attention model on an in-context item–label task (gradient flow, three learnable parameter groups), that its parts emerge in a fixed order: the second layer's readout of the retrieved label, then the second layer's query–key match on the item retrieved by layer 1, then the first layer's attention from each label to the preceding item. They observe the same order in a standard two-layer attention-only transformer. We read these parts as copy, match and previous-token attention (our labels, not theirs) and test the order as an exploratory prediction. @sanford2024 prove that a one-layer transformer that solves an induction task on length-$n$ inputs needs $h m p = Omega(n)$ ($h$ heads, embedding dimension $m$, $p$ bits of precision), and note, citing earlier constructions @bietti2023, that two layers suffice with constant $h$ and $m$ and $O(log n)$ precision. @kawata2025 show that a simplified one-layer model with previous-token information in its input learns a positional shortcut instead of an induction head when a max-sum ratio of the distribution of distances between repeated triggers is large, for example when those distances vary little. @aoyama2026 find no induction heads within one billion tokens of pretraining a two-layer GPT-2 (width 768) when the context is 16 tokens or shorter. Repeated random-token sequences are the standard *evaluation* probe for induction heads @olsson2022 @arena; ARENA's model is downloaded pre-trained and only evaluated on them. Our follow-up control (Appendix F) instead *trains* on repeated random spans. Our metric code follows ARENA chapter 1.2 @arena and TransformerLens @nanda2022.

*Visualizers.* Besides the tools above, CircuitsVis @circuitsvis and BertViz @vig2019 visualize attention patterns, and HeadVis @headvis analyses heads of large models through feature-level QK/OV attributions. A full comparison table is in the state-of-the-art review.

= Task, reference predictors and metric <sec:task>

*Grammar.* #num("n_words") words in #num("n_word_classes") classes, "." and a start token BOS form a 26-token vocabulary. Every word class has exactly one grammatical role. DET_S $arrow$ (ADJ, prob 0.4) $arrow$ ANIMAL $arrow$ VERB $arrow$ (".", 0.4 | PREP $arrow$ DET_O $arrow$ PLACE $arrow$ "."). The word is uniform within its class. The next-token law inside a *fresh* sentence is therefore an exact bigram chain over words. There are #num("n_sentence_types") sentences of length 4–8 (mean #num("sent_len_mean") tokens).

*Generative process.* A sequence starts with BOS. Each later sentence is, with probability $rho = 0.5$, an exact copy of a uniformly chosen earlier sentence, and otherwise fresh. Sequences are truncated to 24 tokens, so a test sequence holds on average #num("sents_completed_mean") completed and #num("sents_started_mean") started sentences (at most #num("sents_started_max")). Training data are sampled fresh at every step. Validation and test sets (10,000 sequences each) and two OOD probes come from disjoint `SeedSequence` spawn keys, and their SHA-256 hashes are registered.

*Bayes-optimal predictor.* Let $s_1, dots, s_K$ be the completed sentences and $u$ (length $L$) the current partial sentence. The posterior weights are
$w_"fresh" prop (1 - rho [K >= 1]) product_m P(u_m | u_(m-1))$ and $w_j prop (rho \/ K) bb(1)[s_j "starts with" u]$, and
$ p^*(w) = w_"fresh" P(w | x_t) + sum_j w_j bb(1)[s_j [L+1] = w], quad pi_t = 1 - w_"fresh". $
This is exact because copy sources are chosen among the *realised* earlier sentences. We verify it against brute-force enumeration of all hidden copy decisions and against Monte Carlo frequencies (`tests/test_oracles.py`). We also report a one-word induction (IH) oracle. It mixes the bigram distribution with a uniform distribution over all earlier occurrences of the current word, each contributing the word that followed it, using one mixing weight per class fitted on validation data.

*Masks and the gain fraction.* Positions are selected from the visible prefix only:
- *E*: $pi_t >= 0.9$ and the grammar is not deterministic. These are the positions where copying pays.
- *F*: $pi_t <= 0.1$ after at least one sentence. Copying here would be a false positive.
- *S1*: the first sentence.
- *A*: all positions.

By Gibbs' inequality @cover2006 no predictor beats Bayes on such sets in expectation. Our primary metric is
$ G = (L_E ("bigram") - L_E ("model")) / (L_E ("bigram") - L_E ("Bayes")), $
the share of the achievable in-context gain that a model realises. On validation data, frozen before training as H2's yardstick, $L_E$ is #num("val_bigram_E") (bigram), #num("val_ih_E") (IH oracle) and #num("val_bayes_E") (Bayes), so the IH oracle has $G_"IH" =$ #num("G_ih_val"). On the test split it has $G_"IH" =$ #num("test_G_ih"). Confidence intervals are cluster-bootstrapped over sequences @field2007 (10,000 resamples). Across seeds we report means with 95% t-intervals.

= Models

== Architecture and training
All models are decoder-only transformers @vaswani2017, implemented as TransformerLens 3.9.0 `HookedTransformer`s with 2 layers, 2 heads per layer of size 8, a ReLU MLP of width 64, `d_model = 32`, learned positions, no LayerNorm and all biases frozen at zero. Training uses AdamW @loshchilov2019 (β = 0.9, 0.98, weight decay 0.01), 500 warmup steps followed by cosine decay @loshchilov2017 to 10%, gradient-norm clipping at 1 @pascanu2013, batch 256 and 20,000 steps.

The learning rate and positional type were fixed by a preregistered pilot on validation data (seeds 100–102). It chose #num("pilot_pos") positions and lr = #num("pilot_lr"), with mean validation $G =$ #num("pilot_meanG").

Confirmatory runs use seeds 0–4. Seed 0 is the model shown in the web app, fixed before training. Runs of different families with the same seed share their training-data stream and their initialisation seed, so comparisons between families are paired by seed.

== Baselines, controls and ablations
- *Baselines.* A 1-layer model, and an MLP-only model with every $W_O$ frozen at zero. The MLP-only model still computes attention patterns, but its heads write nothing, so its head scores describe unused heads.
- *Controls.* Training data without repeats ($rho = 0$), and untrained random initialisations.
- *Architectural ablation.* An attention-only 2-layer model.
- *Inference-time interventions.* Zero and mean ablation @wang2023 of each head and MLP (a mean-ablated component's output is replaced, at each position, by its mean at that position over the first 2,000 validation sequences), and a *K-composition wire cut*: the previous-token head's write is removed from the induction head's key input only, an edge-level intervention in the spirit of path patching @wang2023 @goldowsky2023.
- *Sensitivity runs.* lr $times 1\/3$ and $times 3$; `d_model` 16 and 64; shortformer positions @press2021; training $rho$ = 0.25 and 0.75.
- *Follow-up control (preregistration addendum 1).* Our architecture and an attention-only shortformer architecture trained on repeated random spans, the latter also on the grammar, plus a wider grammar variant ($d_"model" = 64$, $d_"head" = 32$, $d_"mlp" = 128$).

The preregistered run matrix has #num("runs_prereg_trained") trained runs. Addendum 1 added #num("runs_addendum1") and the pilot #num("runs_pilot"), so #num("runs_trained_with_pilot") models were trained in total.

== Hand-crafted model <sec:hc>
The hand-crafted model uses all 32 dimensions as named subspaces:
- a 6-bit even-parity word "barcode";
- a two-frequency positional code;
- the previous word's barcode, written by L0H0;
- the copied word's barcode, written by L1H0;
- eight next-class log-probabilities, written by MLP0;
- a constant dimension;
- a BOS flag.

L0H0 attends to position $i-1$ through rotated positional codes. L1H0 matches the current barcode against each key's previous-word barcode (K-composition). When nothing matches it attends to BOS, an attention sink of the kind observed in trained language models @xiao2024. Each MLP0 neuron fires for exactly one word, a nonlinear lookup. The unembedding adds $alpha_c$ times the copy match to the grammar log-probabilities. For a suitable $alpha_c$ this is exactly a Bayes-style mixture. Ten scalar dials ($lambda$, $sigma$ and eight $alpha_c$) were tuned on val[:2000] with the Nelder–Mead method @nelder1965. The construction is in `docs/model-math.md` and is tested in `tests/test_handcrafted.py`.

= Analyses
- Previous-token score: mean attention from $t$ to $t-1$.
- In-distribution induction score $"IS"_"gram"$: attention mass on positions just after earlier copies of the current token, averaged over E. Because every such position also holds a word of the class that grammatically follows the current word, $"IS"_"gram"$ cannot by itself separate induction from class lookup (audit check X1, @sec:x1).
- Classic induction score on repeated random words (11-word spans), computed as in ARENA @arena: the mean of the attention diagonal at the repeat offset, without the entry that attends to BOS. The remaining diagonal still contains the last query of the first copy, so one of its 13 entries is not an induction target.
- OV copying score $sum lambda \/ sum |lambda|$ over the eigenvalues of $W_E W_"OV" W_U$ @elhage2021.
- Q/K/V composition scores @elhage2021, reported next to the empirical score of random matrices of the same shapes, as in ARENA's baseline exercise (≈ $1\/sqrt(d_"model")$) @arena.
- Ablations and wire cuts.
- Term importance by path order @elhage2021. With patterns and ReLU gates frozen, the logits are exactly $W_U (1 + M_1)(1 + A_1)(1 + M_0)(1 + A_0) x_0$, which expands into 36 paths whose sum is checked to equal the logits to $10^(-9)$. It is computed on the first 2,000 test sequences.

The "induction" and "previous-token" heads analysed in H3–H5 are selected on validation data before test evaluation.

= The visualization <sec:viz>
The page, built with Svelte 5, recomputes everything live when the sentence, model, checkpoint or interventions change. Its parts:
- A 22-step animated forward pass. Each step comes with a plain-language explanation, its equation and a link to the corresponding Framework section.
- A metro-map view of the residual stream: heads and MLPs are branch stations that read from the trunk and rejoin it at a "+". A dashed line marks the textbook K-composition route, which holds by construction only in the hand-crafted model.
- KV-cache generation, which displays the per-head K/V tables and the measured difference from a full recomputation.
- Direct logit attribution @elhage2021 and a logit lens @nostalgebraist2020.
- Full QK/OV circuits with eigenvalues, composition scores, the K-composition circuit, and a path-expansion explorer.
- A training-step slider over 16 checkpoints of the trained model.
- An Evidence tab, generated from the results files.

The vitest suite checks the TypeScript forward pass against float64 TransformerLens caches ($<= 10^(-8)$ on every hook and on the logits), KV-cache decoding against full recomputation, the path-sum identity, composition scores and the Bayes oracle.

= Results <sec:results>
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
