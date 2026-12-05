# Literature review: transformer circuits, induction heads, and tooling for a tiny 2-layer transformer

**Project:** transformer-visualized · **Author:** Libor "Burny" Burian · **Date:** 2026-12-02 · **Sources accessed:** 2026-12-02

**Scope.** This review covers the theory and prior results that the project reuses. The project is an animated, interactive view of a tiny 2-layer transformer (attention + MLP per layer, no LayerNorm, zero biases, `d_model=32`, 2 heads per layer, `d_head=8`, `d_mlp=64`, 26-token toy grammar, `n_ctx=24`). It includes a trained model (TransformerLens 3.9.0) and a hand-crafted model with a previous-token head, an induction head and a grammar MLP. For each source the review gives what it is, the math or claims we reuse, and how the project uses it. Existing visualizers are covered separately in [state-of-the-art-review.md](state-of-the-art-review.md).

**Notation warning (read first).**
- The Framework paper uses column vectors: $W_E \in \mathbb{R}^{d_{model}\times n_{vocab}}$, $W_Q, W_K, W_V \in \mathbb{R}^{d_{head}\times d_{model}}$, $W_O \in \mathbb{R}^{d_{model}\times d_{head}}$, $W_U \in \mathbb{R}^{n_{vocab}\times d_{model}}$ ([Framework §Notation](https://transformer-circuits.pub/2021/framework/index.html#variable-definitions)).
- TransformerLens uses row vectors, so every weight is the transpose: `W_E` `[d_vocab, d_model]`, `W_Q` `[n_heads, d_model, d_head]`, `W_O` `[n_heads, d_head, d_model]`, `W_U` `[d_model, d_vocab]` (verified in the 3.9.0 source, §12).
- Our derivation, not a quoted claim: TransformerLens' `model.QK = W_Q W_Kᵀ` is the same bilinear form as the Framework's $W_{QK}=W_Q^\top W_K$, with the query on the left. But `model.OV = W_V W_O` is the transpose of the Framework's $W_{OV}=W_O W_V$. So the Framework's full OV circuit $W_U W_{OV} W_E$ is `[vocab_out, vocab_in]`, while the TransformerLens product `W_E @ W_V @ W_O @ W_U` is `[vocab_in, vocab_out]`.
- Frobenius-norm composition scores do not change under transposition, so they agree across both conventions (§1.9).

---

## Summary: what each source contributes

| # | Source | What we reuse | Where it lands in the project |
|---|---|---|---|
| 1 | Elhage, Nanda, Olsson et al. 2021, *A Mathematical Framework for Transformer Circuits* | Residual stream as an additive channel, virtual weights, $W_{QK}$/$W_{OV}$, path expansion, composition scores, copying eigenvalue statistic, induction via K-composition, term-importance ablation | Core math of every UI panel; hand-crafted model design; analysis metrics |
| 2 | Olsson et al. 2022, *In-context Learning and Induction Heads* | Operational definition of an induction head (prefix matching + copying), in-context-learning score, phase change, the finding that 1-layer models do not form induction heads | Metrics, 1-layer control, training-dynamics view |
| 3 | Bietti et al. 2023, *Birth of a Transformer* | Bigram + in-context-trigger data model, associative-memory view, explicit induction-head weight construction, learning order $W_O^2\to W_K^2\to W_K^1$ | Data design, hand-crafted weights, per-matrix probes |
| 4 | Edelman et al. 2024, *Evolution of Statistical Induction Heads* | Stagewise learning (uniform → unigram → bigram); a simpler solution delays the right one; KL-to-strategy plots | Training-dynamics plots, controls |
| 5 | Singh et al. 2024, *What needs to go right for an induction head?* | Clamping activations during training; additive redundant heads; three interacting subcircuits | Causal training interventions, ablation design |
| 6 | Reddy 2023 (ICLR 2024) | Burstiness and class count drive in-context vs in-weights learning; nested-logit explanation of abrupt learning; progress measures | Data knobs, progress measures |
| 7 | Zucchet et al. 2025 (NeurIPS 2025) | Plateau length follows power laws; repetition speeds up emergence; no-LayerNorm 2-layer setting | Expected plateau, data repetition knob |
| 8 | Sanford, Hsu, Telgarsky 2024 | Formal lower bound: one-layer transformers need size $\Omega(n)$ for induction | Theoretical motivation for 2 layers (asymptotic only) |
| 9 | Musat et al. 2025 | Weight-only progress measures; provable emergence order in a minimal 2-layer model | Weight-space metrics for both models |
| 10 | Adhikari 2025 (ACL 2026 SRW) | A tiny LayerNorm-free attention-only model in TransformerLens, analyzed with full QK/OV circuits and eigenvalue scores | Closest methodological precedent at our scale |
| 11 | ARENA 3.0 ch. 1.2 | Induction, previous-token and composition-score code; random baseline for composition scores | Reference implementation of metrics |
| 12 | TransformerLens 3.9.0 | `HookedTransformer`, hook names, `detect_head`, `FactoredMatrix`, `all_composition_scores` | Training and activation export |
| 13 | McDougall 2023, *Induction heads – illustrated* | Visual grammar for prev-token → induction K-composition | UI storyboard |

---

## 1. Elhage, Nanda, Olsson et al. (2021), "A Mathematical Framework for Transformer Circuits"

**What it is.** Anthropic, published Dec 22, 2021, in the Transformer Circuits Thread. There are 25 authors, from Nelson Elhage, Neel Nanda and Catherine Olsson (core research) to Chris Olah (correspondence) ([citation](https://transformer-circuits.pub/2021/framework/index.html#citation)). It reverse-engineers zero-, one- and two-layer *attention-only* transformers and introduces the vocabulary that the rest of this review, and the project's UI, uses. Below, "Framework" links mean the page URL followed by `#` and the anchor name. All anchors below were checked against the page's HTML.

### 1.1 Simplifications ([#model-simplifications](https://transformer-circuits.pub/2021/framework/index.html#model-simplifications))
- **No MLPs.** The paper studies attention-only models because the authors "had much less success in understanding MLP layers so far". The 2023 retrospective calls MLPs "The biggest weakness of this paper" ([#comment-summary](https://transformer-circuits.pub/2021/framework/index.html#comment-summary)).
- **No biases.** A model with biases "can always be simulated without them by folding them into the weights and creating a dimension that is always one".
- **No LayerNorm.** "Up to a variable scaling, layer norm can be merged into adjacent weights."
- **Caveat.** Their real models *do* use LayerNorm. The appendix folds everything except the variance scaling into adjacent weights ([#handling-layer-normalization](https://transformer-circuits.pub/2021/framework/index.html#handling-layer-normalization)).
- **Their toy models:** zero-, one- and two-layer, decoder-only, attention-only. Typically $n_{heads}=12$ and $d_{head}=64$, context 2048, sinusoidal position information added only "immediately before multiplying by $W_Q$ and $W_K$" ([#model-details](https://transformer-circuits.pub/2021/framework/index.html#model-details)).
- **Not in the paper:** no $1/\sqrt{d_{head}}$ score scaling appears anywhere.

### 1.2 Residual stream as a communication channel; virtual weights ([#residual-comms](https://transformer-circuits.pub/2021/framework/index.html#residual-comms), [#virtual-weights](https://transformer-circuits.pub/2021/framework/index.html#virtual-weights), [#subspaces-and-residual-stream-bandwidth](https://transformer-circuits.pub/2021/framework/index.html#subspaces-and-residual-stream-bandwidth))
- The residual stream is "the sum of the output of all the previous layers and the original embedding". Each layer reads with a linear map and writes by adding. The stream has "a deeply linear structure" and no privileged basis.
- **Virtual weights** are "the product of the output weights of one layer with the input weights of another (ie. $W_I^2 W_O^1$)". They say how much a later layer reads what an earlier one wrote.
- The residual stream is a bandwidth bottleneck. Layers can write into disjoint subspaces. Some heads may delete information, which shows as "large negative eigenvalues" of $W_O W_V$.

### 1.3 Attention heads are independent and additive ([#architecture-attn-independent](https://transformer-circuits.pub/2021/framework/index.html#architecture-attn-independent))
- Split the output matrix into per-head blocks:
  $$W_O^H\,[r^{h_1}; r^{h_2}; \dots] = \sum_i W_O^{h_i} r^{h_i}$$
- So concatenating heads and multiplying by $W_O$ is the same as each head writing into the residual stream independently. Concatenation is used only because it is "a larger and more compute efficient matrix multiply".

### 1.4 Tensor-product form; $W_{QK}$ and $W_{OV}$ ([#architecture-attn-as-movement](https://transformer-circuits.pub/2021/framework/index.html#architecture-attn-as-movement), [#observations-about-attention-heads](https://transformer-circuits.pub/2021/framework/index.html#observations-about-attention-heads))
- Head output:
  $$h(x) = (\mathrm{Id}\otimes W_O)\,(A\otimes \mathrm{Id})\,(\mathrm{Id}\otimes W_V)\,x = (A\otimes W_O W_V)\,x, \qquad A=\mathrm{softmax}(x^\top W_Q^\top W_K x)$$
- The causal mask appears as $\mathrm{softmax}^*$, "Softmax with autoregressive mask", in the notation table.
- **Definitions:** $W_{OV}=W_O W_V$ (*what* is moved) and $W_{QK}=W_Q^\top W_K$ (*where* attention goes). Both are low-rank, with rank at most $d_{head}$, because $d_{head}<d_{model}$. Queries, keys and values are "intermediary by-products".
- **Tensor rule:** $(A\otimes W)\,x = A\,x\,W^\top$ ([#notation-tensor-product](https://transformer-circuits.pub/2021/framework/index.html#notation-tensor-product)), with the mixed-product rule $(A\otimes B)(C\otimes D)=(AC)\otimes(BD)$.
- **Typo on the page:** the body text drops the transpose in one place ("$W_Q W_K$"). The definition above is the correct one.

### 1.5 Zero-layer transformer ([#zero-layer-transformers](https://transformer-circuits.pub/2021/framework/index.html#zero-layer-transformers))
- $T = W_U W_E$, and "the optimal behavior of $W_U W_E$ is to approximate the bigram log-likelihood".
- This *direct path* is present in every deeper model.

### 1.6 One-layer attention-only: path expansion, skip-trigrams, full QK/OV circuits ([#onel-path-expansion](https://transformer-circuits.pub/2021/framework/index.html#onel-path-expansion), [#splitting-attention-head-terms-into-circuits](https://transformer-circuits.pub/2021/framework/index.html#splitting-attention-head-terms-into-circuits), [#interpretation-as-skip-trigrams](https://transformer-circuits.pub/2021/framework/index.html#interpretation-as-skip-trigrams))
- **Path expansion:**
  $$T = \mathrm{Id}\otimes W_U W_E + \sum_{h\in H} A^h \otimes \left(W_U W_{OV}^h W_E\right), \qquad A^h=\mathrm{softmax}^*\!\left(t^\top W_E^\top W_{QK}^h W_E\, t\right)$$
- **Full QK circuit:** $W_E^\top W_{QK}^h W_E$, of shape $[n_{vocab}, n_{vocab}]$, gives query-token × key-token attention scores.
- **Full OV circuit:** $W_U W_{OV}^h W_E$ gives how attending to a source token changes the output logits.
- **Skip-trigrams:** "[source]... [destination][out]".
- **Frozen attention:** with attention patterns held fixed, the logits are "a linear function of the tokens" ([#ov-and-qk-independence](https://transformer-circuits.pub/2021/framework/index.html#ov-and-qk-independence)).
- **Position terms are not written out.** With standard additive positional embeddings, "the one-layer math works out to multiplying $W_{QK}$ by the positional embeddings" ([#primarily-positional-attention-heads](https://transformer-circuits.pub/2021/framework/index.html#primarily-positional-attention-heads)).

### 1.7 Copying detection via eigenvalues ([#copying-matrix](https://transformer-circuits.pub/2021/framework/index.html#copying-matrix))
- **Statistic:** $\sum_i \lambda_i / \sum_i |\lambda_i|$ over the eigenvalues of the full OV circuit $W_U W_{OV}^h W_E$. Values near $+1$ indicate copying.
- **Result:** in their one-layer model, "10 out of 12 heads are significantly copying!"
- **Caveat:** non-orthogonal eigenvectors allow pathological cases, so the statistic is not "dispositive proof".
- The same statistic is applied to QK circuits to detect prefix matching (§1.10).

### 1.8 Two-layer attention-only: path expansion ([#path-expansion-of-logits](https://transformer-circuits.pub/2021/framework/index.html#path-expansion-of-logits), [#path-expansion-of-attention-scores-qk-circuit](https://transformer-circuits.pub/2021/framework/index.html#path-expansion-of-attention-scores-qk-circuit))

**Logits** split into a direct path, individual-head terms and *virtual attention heads*:
$$T = \mathrm{Id}\otimes W_U W_E \;+\; \sum_{h\in H_1\cup H_2} A^h\otimes\left(W_U W_{OV}^h W_E\right) \;+\; \sum_{h_2\in H_2}\sum_{h_1\in H_1} \left(A^{h_2}A^{h_1}\right)\otimes\left(W_U W_{OV}^{h_2} W_{OV}^{h_1} W_E\right)$$
- The virtual-head term comes from $(A^{h_2}\otimes W_{OV}^{h_2})(A^{h_1}\otimes W_{OV}^{h_1}) = (A^{h_2}A^{h_1})\otimes(W_{OV}^{h_2}W_{OV}^{h_1})$.

**Second-layer attention scores** split into four terms:
- no composition: $W_E^\top W_{QK}^h W_E$;
- Q-composition: $A^{h_q}\otimes \mathrm{Id}\otimes (W_E^\top W_{OV}^{h_q\top} W_{QK}^h W_E)$;
- K-composition: $\mathrm{Id}\otimes A^{h_k}\otimes (W_E^\top W_{QK}^h W_{OV}^{h_k} W_E)$;
- Q and K together: $A^{h_q}\otimes A^{h_k}\otimes (W_E^\top W_{OV}^{h_q\top} W_{QK}^h W_{OV}^{h_k} W_E)$.

### 1.9 Q-, K- and V-composition and the Frobenius composition score ([#three-kinds-of-composition](https://transformer-circuits.pub/2021/framework/index.html#three-kinds-of-composition), [#analyzing-a-two-layer-model](https://transformer-circuits.pub/2021/framework/index.html#analyzing-a-two-layer-model), errata at [#comment-errata](https://transformer-circuits.pub/2021/framework/index.html#comment-errata))

**Definition.** A later head's $W_Q$, $W_K$ or $W_V$ "reads in a subspace affected by a previous head".

**Scores, as written:**
$$\text{Q: }\frac{\lVert W_{QK}^{h_2\top} W_{OV}^{h_1}\rVert_F}{\lVert W_{QK}^{h_2\top}\rVert_F\,\lVert W_{OV}^{h_1}\rVert_F},\quad
\text{K: }\frac{\lVert W_{QK}^{h_2} W_{OV}^{h_1}\rVert_F}{\lVert W_{QK}^{h_2}\rVert_F\,\lVert W_{OV}^{h_1}\rVert_F},\quad
\text{V: }\frac{\lVert W_{OV}^{h_2} W_{OV}^{h_1}\rVert_F}{\lVert W_{OV}^{h_2}\rVert_F\,\lVert W_{OV}^{h_1}\rVert_F}$$
- "By default, we subtract off the empirical expected amount for random matrices of the same shapes."

**Errata** ("Correction: Attention Head Composition Diagram", Chris Olah, at [#comment-errata](https://transformer-circuits.pub/2021/framework/index.html#comment-errata)):
- A low-rank matrix library wrongly applied the cyclic identity, which holds for trace and eigenvalues, to the Frobenius norm.
- Intended term: $\lVert W_Q^{h_2\top}W_K^{h_2}W_O^{h_1}W_V^{h_1}\rVert_F$. Actually computed: a cyclically permuted product, $\lVert W_K^{h_2}W_O^{h_1}W_V^{h_1}W_Q^{h_2\top}\rVert_F$ or $\lVert W_V^{h_1}W_Q^{h_2\top}W_K^{h_2}W_O^{h_1}\rVert_F$.
- Only one diagram was affected, but "there is more attention head composition going on in that model than it seemed".
- The corrected plot keeps the previous-token → induction K-composition and adds composition with a head that attends to the last several tokens.
- The formulas above are correct; the bug was in the code.
- **Lesson for us:** compute the norm of the *ordered* product, and unit-test it against a dense computation.

### 1.10 Induction heads via K-composition ([#induction-heads](https://transformer-circuits.pub/2021/framework/index.html#induction-heads), [#how-induction-heads-work](https://transformer-circuits.pub/2021/framework/index.html#how-induction-heads-work), [#checking-the-mechanistic-theory](https://transformer-circuits.pub/2021/framework/index.html#checking-the-mechanistic-theory))
- **Behavior:** $[a][b]\dots[a]\to[b]$. When there is no earlier match, the head attends to the start token.
- **Mechanism:** the minimal mechanism is "K-composition with a previous token head". The QK term is $\mathrm{Id}\otimes A^{h_{-1}}\otimes W$, where $W$ is a "same matching" matrix.
- **Evidence:**
  - Behavior on repeated random token sequences.
  - A 2-D plot of eigenvalue positivity: the OV statistic of $W_U W_{OV}^h W_E$ against the QK statistic of $W_E^\top W_{QK}^h W_{OV}^{h_{-1}} W_E$. The induction heads sit in the extreme corner.

### 1.11 Term-importance analysis ([#term-importance-analysis](https://transformer-circuits.pub/2021/framework/index.html#term-importance-analysis), [#virtual-attention-heads](https://transformer-circuits.pub/2021/framework/index.html#virtual-attention-heads))

**Method:**
1. Record the attention patterns.
2. Rerun with the patterns frozen and selected head outputs replaced by zeros (or by values saved from an earlier run).
3. Read off the loss differences. These give the marginal contribution of each order of path term.

**Reported values** (a figure, read from the image) for their two-layer model:
| Term | Contribution vs uniform | Terms | Per term |
|---|---|---|---|
| Direct path | −1.8 nats | — | — |
| Individual heads | −5.2 nats | 24 | — |
| Virtual heads | −0.3 nats | 144 | −0.002 nats |

Conclusion: the virtual heads matter little in that model.

### 1.12 MLP appendix: directly relevant because our model has MLPs ([#mlp-layers](https://transformer-circuits.pub/2021/framework/index.html#mlp-layers), [#path-expansion-of-mlp-layer-in-one-layer-model](https://transformer-circuits.pub/2021/framework/index.html#path-expansion-of-mlp-layer-in-one-layer-model))
- **MLP layer:** $a^m=\mathrm{GeLU}(W_I^m x)$, then $x \leftarrow x + W_O^m a^m$.
- The nonlinearity means "we can't linearize through MLP layers".
- What stays linear:
  - the MLP *pre-activation* has a path expansion, $W_I^m W_E + \sum_h A^h\otimes(W_I^m W_{OV}^h W_E)$;
  - for the last MLP, $W_U W_O^m$ is a linear readout.

**How this project uses §1.**
- **No LayerNorm.** Our model has none, so the residual decomposition $x^{(L)} = W_E t + W_{pos} + \sum_{\text{components}} \text{output}$ is *exact*, not "up to a variable scaling". Every UI panel that shows the residual stream as a stacked sum of embedding, head and MLP writes is exact (§1.2, §1.3).
- **Each head gets two panels:** a QK panel (full QK circuit, plus positional QK, since our positional embeddings are added to the residual stream) and an OV panel (full OV circuit and the copying statistic) (§1.4, §1.6, §1.7).
- **Path expansion.** The two-layer logit expansion (§1.8) becomes a "path view" that shows the direct path, each head and the virtual heads. Because our model has MLPs, we add MLP paths, which can only be shown as exact *contributions* from the forward pass, not as weight products (§1.12).
- **Composition matrices.** Composition scores with the random baseline subtracted (§1.9) give the 2×2 layer-0 → layer-1 matrices for Q, K and V. The errata is a required unit test.
- **Hand-crafted model.** It instantiates §1.10 directly: one layer-0 head with a positional QK that attends to $t-1$ and an OV that copies the token into a free subspace; one layer-1 head whose $W_K$ reads that subspace (K-composition) and whose OV copies to the logits.
- **Causal evaluation.** Term importance (§1.11) is the template for the project's path ablations.
- **Attention scaling.** The Framework writes no $1/\sqrt{d_{head}}$ factor, but TransformerLens divides scores by $\sqrt{d_{head}}$ by default (§12). The UI's full QK circuit must include that factor to reproduce the actual attention pattern. (This is our inference from the two sources.)

---

## 2. Olsson et al. (2022), "In-context Learning and Induction Heads"

**What it is.** Anthropic, Mar 8, 2022, Transformer Circuits Thread, 26 authors. The first authors are Catherine Olsson, Nelson Elhage and Neel Nanda; Chris Olah is the corresponding author ([paper](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)). Links below are anchors on that page.

**Key definitions and claims**
- **Induction head** ([#definition-of-induction-heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html#definition-of-induction-heads), inside [#key-concepts](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html#key-concepts)): on a repeated random token sequence, a head that shows both:
  - "Prefix matching: The head attends back to previous tokens that were followed by the current and/or recent tokens."
  - "Copying: The head's output increases the logit corresponding to the attended-to token."
- **In-context learning score** ([#in-context-learning-key-concept](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html#in-context-learning-key-concept)): "the loss of the 500th token in the context minus the average loss of the 50th token in the context, averaged over dataset examples". The indices were chosen "somewhat arbitrarily". The sign convention is stated the other way round in Argument 1.
- **Phase change** ([#argument-phase-change](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html#argument-phase-change)): in-context learning develops abruptly "(roughly 2.5 to 5 billion tokens)" into training, at the same time as induction heads form.
- **Six arguments** linking induction heads to in-context learning:
  1. co-occurrence ([#argument-phase-change](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html#argument-phase-change));
  2. co-perturbation via a "smeared key" architecture ([#argument-architectural-requirements](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html#argument-architectural-requirements));
  3. direct ablation ([#argument-ablations](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html#argument-ablations));
  4. generality of behaviors ([#argument-induction-heads-can-implement-abstract-behaviors](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html#argument-induction-heads-can-implement-abstract-behaviors));
  5. mechanistic plausibility ([#argument-induction-head-mechanism](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html#argument-induction-head-mechanism));
  6. continuity from small to large models ([#argument-extrapolation](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html#argument-extrapolation)).
  - The strength of the evidence differs by model size: "For large models with MLP's, we must therefore rely on mainly correlational evidence", while small attention-only models allow ablations.
- **One-layer models:** "The exception is the one-layer model, where induction heads never form", because induction heads "require a composition of attention heads in different layers".
- **Models** ([#model-analysis-table](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html#model-analysis-table)): 34 models.
  - Small attention-only models and small models with MLPs, 1–6 layers each; the small models have $d_{model}=768$, 12 heads per layer and context 8192.
  - Full-scale models up to 40 layers.
  - Smeared-key models (1–2 layers).
- **Head scoring** ([#head-activation-evaluators](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html#head-activation-evaluators)):
  - prefix matching uses 25 random tokens repeated 4 times after a start token, averaged over 10 examples;
  - the previous-token score is the mean attention from token $i$ to $i-1$.

**How this project uses it.**
- **Induction criterion:** both properties are required. Prefix matching is measured on repeated random sequences; copying is measured with the OV eigenvalue statistic and with a direct logit test.
- **1-layer control:** a 1-layer model of the same width is the negative control for "induction requires two layers". The prediction is that it does not form an induction head.
- **ICL score:** the score is adapted to `n_ctx=24` (late-token loss minus early-token loss). The exact indices are a project choice, to be fixed in the preregistration, because Olsson's 50/500 indices do not fit.
- **Training view:** it plots the ICL score and the per-head induction score over checkpoints, to look for a phase change.

---

## 3. Bietti, Cabannes, Bouchacourt, Jégou, Bottou (2023), "Birth of a Transformer: A Memory Viewpoint"

**What it is.** [arXiv 2306.00802](https://arxiv.org/abs/2306.00802), v1 1 Jun 2023, v2 6 Nov 2023, NeurIPS 2023 (arXiv comment). Code is at [github.com/albietz/transformer-birth](https://github.com/albietz/transformer-birth), which now redirects to `abietti/transformer-birth`. It is PyTorch and has **no license file** (GitHub API), so we cite the paper and reimplement rather than copy code.

**Key math and claims**
- **Data.** Character-level bigram data (tiny Shakespeare, $N=65$). There are $K$ trigger tokens $q_k$, each followed by an output token $o_k$ that is fixed within a sequence. All other transitions follow a global bigram distribution. So the model must learn global bigrams (in the weights) and in-context bigrams (an induction head).
- **Associative memories.** Weights are sums of outer products, $W=\sum_{i,j}\alpha_{ij}\,v_j u_i^\top$, over near-orthogonal random embeddings. Their Lemma 1 shows gradients have exactly this outer-product form.
- **Simplified model.**
  - "We ignore normalization layers in order to simplify the architecture."
  - One head per layer, $W_Q=I$.
  - "We freeze input, output and positional embeddings … to their random initialization."
  - $W_V^1, W_O^1, W_V^2$ are frozen; $W_K^1, W_K^2, W_O^2$ and a linear feed-forward $W_F$ are trained.
- **Explicit induction-head construction** (their eq. 7–8):
  - $W_K^1=\sum_t p_t\,p_{t-1}^\top$ (previous-token head);
  - $W_K^2=\sum_{k} w_E(k)\,(W_O^1W_V^1w_E(k))^\top$ (match the copied previous token);
  - $W_O^2=\sum_k w_U(k)\,(W_V^2 w_E(k))^\top$ (copy to output);
  - $W_F=\sum_{ij}\log\pi_b(j|i)\,w_U(j)\,w_E(i)^\top$ (global bigram).
- **Learning order.**
  - Global bigrams are learned before the induction head.
  - Within the induction head, learning is top-down: $W_O^2$, then $W_K^2$, then $W_K^1$. This is their Theorem 3, informal, for sequential gradient steps on the population loss.
- **Probes.**
  - Per-matrix memory recall, $R(\hat W, W^*)$ (eq. 9).
  - KL between $\mathrm{softmax}(W_U W_F w_E(k))$ and $\pi_b(\cdot|k)$ for the feed-forward layer (eq. 10).
- **Data effects.** Fewer triggers, rare fixed triggers and random triggers all slow learning.

**How this project uses it.**
- **Data design.** The project's grammar follows the "global bigram + in-context copying" design. The word grammar is a first-order Markov chain over classes, which gives an exact bigram oracle (see `src/tfviz/grammar.py`).
- **Hand-crafted weights.** Eq. 7–8 is the template.
  - The grammar MLP plays the role of $W_F$ (a learned bigram map, here nonlinear).
  - The heads follow the $W_K^1$ / $W_K^2$ / $W_O^2$ pattern.
  - Our inference: with $d_{head}=8$, each $W_{QK}$ has rank ≤ 8, so the previous-token and matching memories must use compact positional and token codes rather than full-rank outer-product sums.
- **Logged probes.** Recall-style probes per matrix, and the learning order, are logged as testable predictions.

---

## 4. Edelman, Edelman, Goel, Malach, Tsilivis (2024), "The Evolution of Statistical Induction Heads: In-Context Learning Markov Chains"

**What it is.** [arXiv 2402.11004](https://arxiv.org/abs/2402.11004), v1 16 Feb 2024; NeurIPS 2024 poster. The author order differs between arXiv and NeurIPS (Ezra Edelman is first at NeurIPS). Code: [EzraEdelman/Evolution-of-Statistical-Induction-Heads](https://github.com/EzraEdelman/Evolution-of-Statistical-Induction-Heads), MIT, built on minGPT.

**Key claims**
- **Task (ICL-MC).** Each sequence is sampled from its own Markov chain, with transition rows drawn from $\mathrm{Dir}(\alpha)$, $\alpha=1$, over $k=2$–$3$ states. The Bayes-optimal predictor is the in-context bigram estimate.
- **Stages.** "After an initial stage in which predictions are uniform, they learn to sub-optimally predict using in-context single-token statistics (unigrams)", then jump to bigrams.
- **Simpler solution delays the right one.** There is "evidence that the presence of the simpler unigram solution may delay formation of the final bigram solution". A 1-layer transformer "fails to undergo a phase transition".
- **Construction.** A 2-layer attention-only construction: layer 1 copies the previous token into a separate block; layer 2 counts bigrams.
- **Minimal model.** In their minimal model, the second layer is learned first (Lemma 3.1).

**How this project uses it.**
- **Stage plot.** KL from the model's predictions to each candidate strategy (uniform; unigram; grammar bigram oracle; induction-copy oracle), plotted across checkpoints. This gives a stage view in the training dashboard.
- **Plateau warning.** A shortcut plateau (e.g. unigram copying) may delay the induction solution.

---

## 5. Singh, Moskovitz, Hill, Chan, Saxe (2024), "What needs to go right for an induction head?"

**What it is.** [arXiv 2404.07129](https://arxiv.org/abs/2404.07129), v1 10 Apr 2024; ICML 2024, PMLR vol. 235, pp. 45637–45662. Code: [aadityasingh/icl-dynamics](https://github.com/aadityasingh/icl-dynamics) (JAX), **no license file**.

**Key claims**
- **Method:** "a novel framework for causally modifying activations throughout model training" (clamping), inspired by optogenetics.
- **Setup:** a 2-layer attention-only model with 8 heads per layer, $d=64$, RoPE, *with* LayerNorm, trained on Omniglot few-shot sequences.
- **Additive, redundant heads:** "multiple induction heads form, contributing additively". The previous-token → induction wiring is many-to-many. The paper cautions against relying only on knock-out ablations.
- **Phase change persists:** clamping a perfect previous-token pattern from the start still leaves a phase change.
- **Three subcircuits:** the phase change arises from three interacting subcircuits:
  - (A) previous-token attention and copying;
  - (B) the induction QK match;
  - (C) copying via V and the output.
  A toy multiplicative loss reproduces the saddle followed by the phase change.

**How this project uses it.**
- **Ablation design:** both knock-out and keep-only-one ablations, since our layers have only 2 heads each.
- **Optional clamping experiment:** clamp layer-0 head 0 to an ideal previous-token pattern during training using TransformerLens hooks. Whether hook-based clamping interacts cleanly with autograd is our inference, untested.

---

## 6. Reddy (2023), "The mechanistic basis of data dependence and abrupt learning in an in-context classification task"

**What it is.** [arXiv 2312.03002](https://arxiv.org/abs/2312.03002), v1 3 Dec 2023, single author Gautam Reddy. ICLR 2024 (oral, per iclr.cc). No official code found.

**Key claims**
- **Model:** two single-head attention layers followed by a 3-layer ReLU MLP classifier, trained on bursty item–label sequences.
- **Data dependence:** "Increasing the burstiness B and the number of classes K promotes ICL while decreasing IWL". A Zipfian class distribution lets both coexist.
- **Abruptness:** a minimal two-parameter induction-head model stacked on a classifier reproduces the data dependencies. Abruptness comes from "three nested logits" in the loss, which create cliffs.
- **Progress measures:**
  - ILA1: layer-1 attention to the previous token;
  - TILA2: layer-2 attention to the correct label;
  - CLA: the probability of predicting a label present in the context.

**How this project uses it.**
- **Data knob:** burstiness, i.e. how often a sentence or phrase repeats within the 24-token context, controls how much signal rewards the induction head.
- **Progress measures:** ILA1 and TILA2 map directly onto our layer-0 previous-token and layer-1 induction heads.

---

## 7. Zucchet, d'Angelo, Lampinen, Chan (2025), "The emergence of sparse attention: impact of data distribution and benefits of repetition"

**What it is.** [arXiv 2505.17863](https://arxiv.org/abs/2505.17863), v1 23 May 2025, v2 10 Dec 2025; NeurIPS 2025 (arXiv comment; listed as an oral at [neurips.cc](https://neurips.cc/virtual/2025/oral/116475)). Code: [NicolasZucchet/The-emergence-of-sparse-attention](https://github.com/NicolasZucchet/The-emergence-of-sparse-attention), **no license file**.

**Key claims**
- **Plateau scaling:** emergence timing "follows power laws based on task structure, architecture, and optimizer choice". In a toy linear-regression-through-attention model, "feedforward weight learning precedes and drives attention learning".
- **Repetition helps:** in-context repetition (burstiness $B$) and cross-sample repetition shorten the plateau. Too much repetition leads to strategies "that do not generalize well".
- **Their transformer fits:** in-context associative recall (an induction-style task) gives $T_{plateau}\approx 0.55\,N_{tokens}^{0.79}N_{pairs}^{2.25}$, with both attention layers becoming sparse in "only one phase transition". These exponents are specific to their setting ($d_{model}=256$, Adam) and are not predictions for ours.
- **Setup:** the regression experiments use a 2-layer, 4-head, $d_{model}=256$ transformer with no LayerNorm (their Table 1). The paper's text and table disagree on LayerNorm for the recall task.

**How this project uses it.** It justifies watching for a loss plateau before induction emerges, and using within-context repetition as a lever if the trained model fails to form an induction head. It also predicts that plateau length grows with context length, and ours is short (24).

---

## 8. Sanford, Hsu, Telgarsky (2024), "One-layer transformers fail to solve the induction heads task"

**What it is.** [arXiv 2408.14332](https://arxiv.org/abs/2408.14332), v1 26 Aug 2024. No venue is listed.

**Key claims**
- **Theorem 1:** a one-layer transformer with $h$ heads, embedding dimension $m$ and $p$ bits of precision that solves induction over a 3-symbol alphabet needs $hmp=\Omega(n)$.
- **Proof:** a reduction from the INDEX problem in communication complexity.
- **Contrast with two layers:** the bound is "exponentially larger than the size sufficient for a two-layer transformer". The cited two-layer constructions (Bietti et al. 2023; Sanford et al. 2024) use $h=O(1)$, $m=O(1)$ and $p=O(\log n)$.
- **Scope:** the input and output maps around the attention layer are arbitrary per-position functions.

**How this project uses it.**
- **Motivation, not a guarantee.** It is the formal reason why the visualized circuit spans two layers.
- **Caveat (our inference):** the bound is asymptotic with unspecified constants, so it does not rule out a 1-layer model at $n=24$. The 1-layer control must be tested empirically, not assumed to fail.

---

## 9. Musat, Pimentel, Noci, Stolfo, Sachan, Hofmann (2025), "On the Emergence of Induction Heads for In-Context Learning"

**What it is.** [arXiv 2511.01033](https://arxiv.org/abs/2511.01033), v1 2 Nov 2025, v2 8 Jan 2026. No venue is listed, and no code was found.

**Key claims**
- **Low-dimensional dynamics.** In a minimal "disentangled" 2-layer attention-only model, training from zero init stays in a 19-dimensional subspace (Theorem 1). Three parameters suffice to express the induction head.
- **Emergence order.** Theorem 2: parameters emerge in the order "$T_\gamma < T_\beta < T_\alpha$", with $T_\alpha, T_\beta=\Theta(N^2)$ and $T_\gamma=\Theta(N)$:
  - the output copy ($\gamma$) comes first;
  - then the induction match ($\beta$);
  - then the previous-token attention ($\alpha$).
- **Standard transformers.** A standard 2-layer, 1-head-per-layer attention-only transformer with no normalization shows the same order in weight-only progress measures (their eq. 20–22):
  - $\tilde\alpha=\sum_i (W_K^1p_{i-1})^\top(W_Q^1p_i)$
  - $\tilde\beta=\sum_i (W_K^2W_O^1W_V^1t_i)^\top(W_Q^2t_i)$
  - $\tilde\gamma=\mathrm{tr}(W_o W_O^2W_V^2T)$

**How this project uses it.**
- **Weight-only measures.** Our model has no LayerNorm and zero biases, so the three measures can be computed directly from checkpoints (minding TransformerLens transposes). They give a third independent test of the "top-down" learning order, after Bietti and Reddy.
- **Overlap caveat (our inference):** with $d_{model}=32 < n_{vocab}+n_{ctx}=50$, token and position codes must overlap, unlike in their disentangled setting.

---

## 10. Adhikari (2025), "Emergence of Minimal Circuits for Indirect Object Identification in Attention-Only Transformers"

**What it is.** [arXiv 2510.25013](https://arxiv.org/abs/2510.25013), v1 28 Oct 2025, v2 29 Jun 2026, single author Rabin Adhikari. Published at ACL 2026, Volume 4 (Student Research Workshop), pp. 36–46, DOI [10.18653/v1/2026.acl-srw.4](https://doi.org/10.18653/v1/2026.acl-srw.4). No code was found.

**Key claims**
- **Setup:** tiny attention-only transformers, "Feed-forward networks and layer normalization were omitted". Vocabulary 8, $d_{model}=8$, trained with TransformerLens on a symbolic IOI task.
- **One layer suffices for this task:** a 1-layer, 2-head model "achieves perfect IOI accuracy despite lacking MLPs and normalization layers". One head is additive and one is contrastive.
- **Analysis tools:**
  - the full circuits $W_E^\top W_Q^\top W_K W_E$ and $W_U W_O W_V W_E$;
  - the eigenvalue score $\sum\lambda/\sum|\lambda|$;
  - logit-lens residual decomposition.
- **Composition ablations** in a 2-layer, 1-head model (§4.3.3): subtracting the layer-1 output from the layer-2 query, key or value input causes an accuracy *drop* of ≈100% (Q), ≈26.67% (K) and ≈93.33% (V). The paper concludes "the model is heavily relying on the Q and V-compositions". Its abstract says the model composes "primarily through query-key interactions", which reads as broader than the ablation supports.

**How this project uses it.**
- **Closest precedent.** It is the nearest precedent for analyzing a LayerNorm-free toy model end to end in TransformerLens with Framework tools.
- **Counterpoint to §8.** With fixed template positions, one layer with 2 heads is enough for IOI. Our inference, combining this with §2 and §8: it is induction at *variable* positions that needs cross-layer composition. So the project's data should place repeated content at varying offsets.

---

## 11. ARENA 3.0, chapter 1.2 "Intro to Mech Interp" (finding induction heads)

**What it is.** The ARENA course chapter ([page](https://learn.arena.education/chapter1_transformer_interp/02_intro_mech_interp/2-finding-induction-heads/)). The source repo `callummcdougall/ARENA_3.0` now redirects to [ARENA-education/ARENA_materials](https://github.com/ARENA-education/ARENA_materials).

**Key reusable content**
- **Model** ([#introducing-our-toy-attention-only-model](https://learn.arena.education/chapter1_transformer_interp/02_intro_mech_interp/2-finding-induction-heads/#introducing-our-toy-attention-only-model)):
  - a 2-layer attention-only model: $d_{model}=768$, 12 heads, $d_{head}=64$, `n_ctx=2048`, `normalization_type=None`, `positional_embedding_type="shortformer"`;
  - "It has no MLP layers, no LayerNorms, and no biases";
  - weights `arena-education/attn_only_2L_half`.
- **Induction score** ([#exercise-make-an-induction-head-detector](https://learn.arena.education/chapter1_transformer_interp/02_intro_mech_interp/2-finding-induction-heads/#exercise-make-an-induction-head-detector)):
  - input `[BOS, x_1..x_n, x_1..x_n]` of random tokens, `seq_len=50`;
  - score = mean of `attention_pattern.diagonal(-seq_len+1)`;
  - threshold 0.4, which the page calls "a bit arbitrary".
  - The hooks page uses `offset=1-seq_len` over a batch of 10 ([3-transformerlens-hooks](https://learn.arena.education/chapter1_transformer_interp/02_intro_mech_interp/3-transformerlens-hooks/#exercise-calculate-induction-scores-with-hooks)).
- **Previous-token score:** mean of `diagonal(-1)`. The page also has current-token and first-token detectors.
- **Composition scores** ([4-reverse-engineering-induction-circuits #composition-scores](https://learn.arena.education/chapter1_transformer_interp/02_intro_mech_interp/4-reverse-engineering-induction-circuits/#composition-scores)):
  - formula $\lVert W_A W_B\rVert_F/(\lVert W_A\rVert_F\lVert W_B\rVert_F)$, with TransformerLens-oriented `W_QK = W_Q @ W_K.T` and `W_OV = W_V @ W_O`;
  - Q: `(W_OV[0,i], W_QK[1,j])`; K: `(W_OV[0,i], W_QK[1,j].T)`; V: `(W_OV[0,i], W_OV[1,j])`. These equal the Framework formulas after transposition (§1.9).
- **Random baseline** ([#exercise-setting-a-baseline](https://learn.arena.education/chapter1_transformer_interp/02_intro_mech_interp/4-reverse-engineering-induction-circuits/#exercise-setting-a-baseline)):
  - 300 samples of products of two random rank-$d_{head}$ matrices, each the product of two `kaiming_uniform_(a=√5)` `(d_model, d_head)` factors; the mean is used as the plot's zero point;
  - the course test asserts the mean is within 0.005 of $1/\sqrt{d_{model}}$ ([tests.py L225](https://github.com/ARENA-education/ARENA_materials/blob/main/chapter1_transformer_interp/exercises/part2_intro_to_mech_interp/tests.py)).
  - At our size ($d_{model}=32$, $d_{head}=8$) that expectation is $1/\sqrt{32}\approx0.177$. A quick reproduction for this review (numpy, 5,000 samples, seed 0, same initialization) gave mean 0.1757 and standard deviation 0.0191. This is *not* a project result; the project will compute its own baseline in code.

**How this project uses it.** The project's metric code follows ARENA's definitions: induction score, previous-token score, composition scores minus the empirical random baseline. Our context is shorter: `n_ctx=24` allows a repeated block of at most 11 tokens after BOS.

---

## 12. TransformerLens (pinned to 3.9.0)

**What it is.** A library for mechanistic interpretability of GPT-style models ([TransformerLensOrg/TransformerLens](https://github.com/TransformerLensOrg/TransformerLens), MIT).

**Versions and the pin**
- 3.9.0 was released on GitHub on 2026-09-11 and uploaded to PyPI on 2026-09-12 (`requires_python >=3.10,<4.0`, [PyPI](https://pypi.org/project/transformer-lens/3.9.0/)).
- v4.0.0 was released on 2026-09-21; the latest is v4.4.1 (2026-11-24).
- The [v4 migration guide](https://transformerlensorg.github.io/TransformerLens/content/migrating_to_v4.html) says "TransformerLens 4.0 removes the legacy Hooked* model stack":
  - `HookedTransformerConfig` is replaced by `TransformerBridgeConfig` with `TransformerBridge.boot_native(cfg)`;
  - bug fixes for `HookedTransformer` are "silo'ed to the 3.x branch".
- The project therefore pins **3.9.0**, which still ships `HookedTransformer`. In 3.9.0, constructing one already emits a deprecation warning.

**Verified details in the 3.9.0 source**
- **Hook names** (`blocks.{l}.` prefix where applicable):
  - top level: `hook_embed`, `hook_pos_embed`;
  - per block: `hook_resid_pre`, `hook_attn_out`, `hook_resid_mid` (present because the model is not attention-only), `hook_mlp_out`, `hook_resid_post`;
  - attention: `attn.hook_q/k/v`, `attn.hook_attn_scores`, `attn.hook_pattern`, `attn.hook_z`, `attn.hook_result`. `hook_result` fires only with `use_attn_result=True` and has shape `[batch, pos, head, d_model]`, i.e. the per-head residual writes of §1.3;
  - MLP: `mlp.hook_pre`, `mlp.hook_post`;
  - unembedding: `unembed.hook_in/out`.
  - With `normalization_type=None` the norms are identities and `ln_final` is never created, so there are no LayerNorm hooks.
  - `transformer_lens.utils.get_act_name` maps short names to these, e.g. `get_act_name('k', 6, 'a') == 'blocks.6.attn.hook_k'`.
- **Attention scaling:** `use_attn_scale=True` by default, and `attn_scale` defaults to $\sqrt{d_{head}}$ (`config/hooked_transformer_config.py`).
- **Initialization:** with `init_mode="gpt2"`, `initializer_range` defaults to $0.8/\sqrt{d_{model}}$.
- **Biases cannot be disabled by config.** `b_Q, b_K, b_V, b_O, b_in, b_out, b_U` are always created as `nn.Parameter(torch.zeros(...))`. *Project implication:* "zero biases" requires freezing them (`requires_grad=False`) or leaving them out of the optimizer. Otherwise they train away from zero.
- **Weight shapes:** `W_E` `[d_vocab, d_model]`, `W_pos` `[n_ctx, d_model]`, `W_Q/W_K/W_V` `[n_heads, d_model, d_head]`, `W_O` `[n_heads, d_head, d_model]`, `W_in` `[d_model, d_mlp]`, `W_out` `[d_mlp, d_model]`, `W_U` `[d_model, d_vocab_out]`.
- **Circuit helpers:** `model.QK = FactoredMatrix(W_Q, W_K^T)`, `model.OV = FactoredMatrix(W_V, W_O)`, and `model.all_composition_scores(mode)` computes the Frobenius ratio of §1.9.
- **`head_detector.detect_head`:**
  - signature: `detect_head(model, seq, detection_pattern, heads=None, cache=None, *, exclude_bos=False, exclude_current_token=False, error_measure="mul")`;
  - built-in patterns: `"previous_token_head"`, `"duplicate_token_head"`, `"induction_head"`;
  - `"mul"` sums the elementwise product with the ideal pattern, normalized by the attention mass.
  - **Two constraints that bite us:**
    - it calls `model.to_tokens(seq)`, which needs a tokenizer that our 26-word model does not have;
    - it asserts `1 < seq_len < n_ctx`, i.e. at most 23 tokens for us.
  - Workaround: call `get_*_detection_pattern(tokens)` and `compute_head_attention_similarity_score(...)` directly on token tensors.

---

## 13. Callum McDougall (2023), "Induction heads – illustrated"

**What it is.** A LessWrong post, 2023-01-02 ([link](https://www.lesswrong.com/posts/TvrfY4c9eaGLeyDkE/induction-heads-illustrated)), with a version 2 on the author's site ([perfectlynormal.co.uk](https://www.perfectlynormal.co.uk/blog-induction-heads-illustrated)). ARENA 1.2 links to it.

**Key content**
- **Convention:** diagrams use the TransformerLens right-multiplication convention ($W_{QK}=W_QW_K^\top$, $W_{OV}=W_VW_O$).
- **K-composition diagram** ("K-composition (the common one)"), completing "Dursley" from tokens D/urs/ley:
  - a layer-0 previous-token head uses positional embeddings to write "I follow 'D'" into the residual stream;
  - the layer-1 induction head's query "I am 'D'" matches that key;
  - its OV circuit turns "I am 'urs'" into "'urs' is next".
- **Q-composition:** a second diagram shows it, and notes it forms less easily because it needs "pointer arithmetic".
- **Shortformer:** shortformer positional embeddings make Q-composition impossible.

**How this project uses it.** It is the storyboard for the induction animation. The hand-crafted model's residual subspaces get the same human-readable labels ("current token", "previous token", "predicted next"), so viewers can follow each read and write.

---

## How this project builds on the literature

1. **The math the UI renders is the Framework's.**
   - Residual stream = exact sum of component writes, exact because there is no LayerNorm.
   - Per-head $W_{QK}$/$W_{OV}$ and full circuits.
   - Two-layer path expansion with virtual heads, plus explicit MLP paths that the Framework could not linearize (§1).
   - Conventions are converted explicitly between Framework (column vectors) and TransformerLens (row vectors).
2. **The hand-crafted model is a constructive proof of the induction mechanism.** It builds a previous-token head, K-composition and a copying OV following Framework §1.10 and Bietti eq. 7–8, inside the same 2-layer shape as the trained model. That makes it a ground-truth reference for every metric.
3. **The metrics are standard and reimplemented, not invented:**
   - induction and previous-token scores (Olsson, ARENA);
   - copying eigenvalue statistic (Framework, Adhikari);
   - composition scores minus the empirical random baseline, about $1/\sqrt{d_{model}}\approx0.177$ at our width (Framework, ARENA);
   - term or path ablations (Framework);
   - weight-only progress measures (Musat);
   - KL to candidate strategies (Edelman).
4. **Falsifiable predictions taken from the literature, to be preregistered:**
   - (a) a matched 1-layer control does not form an induction head (Olsson; motivated by Sanford et al. but not implied at $n=24$);
   - (b) the bigram/grammar component is learned before the induction head (Bietti);
   - (c) within the induction circuit, the layer-1 output/copy and match are learned before the layer-0 previous-token attention (Bietti Thm 3, Edelman Lemma 3.1, Reddy, Musat Thm 2: four sources, three of them results in simplified or minimal models; in Reddy's full network the previous-token and target-label measures appear together at the transition, and Musat's Appendix B.1 lists the rates in a different order);
   - (d) induction emergence shows a plateau followed by a sharp transition, shortened by within-context repetition (Olsson, Zucchet, Reddy).
5. **Implementation pitfalls the sources expose:**
   - frozen zero biases are needed in TransformerLens (§12);
   - $1/\sqrt{d_{head}}$ scaling must appear in displayed QK scores (§12);
   - composition norms must be computed on correctly ordered products (Framework errata, §1.9);
   - `detect_head` needs a tokenizer and `seq_len < n_ctx` (§12);
   - `d_head=8` caps every $W_{QK}$/$W_{OV}$ at rank 8 (§1.4; Bietti).

---

## Verification notes

**How it was checked.**
- Every source was opened on 2026-12-02, through WebFetch/WebSearch, raw HTML via `curl`, the GitHub API (`gh api`), PyPI JSON, and full-text arXiv HTML/PDF.
- Seven research subagents first extracted each source with verbatim quotes.
- I then independently re-checked these:
  - all 11 arXiv IDs cited here as of 2026-12-02 (sections added later were checked by the audits, reviews 3–4): titles, first authors, submission dates and comments, from the abs-page metadata;
  - every GitHub license and redirect cited here;
  - the TransformerLens release dates, the migration-guide sentences, `attn_scale` / `initializer_range` / bias creation, and `detect_head`'s `to_tokens` and `n_ctx` assertions in the v3.9.0 source;
  - the ARENA `tests.py` baseline assertion and ARENA page anchors;
  - all Framework and Olsson anchors used above (by grepping the downloaded HTML for the exact `id`s);
  - key Framework sentences: virtual weights, bias folding, LayerNorm merging, "10 out of 12 heads", "subtract off the empirical expected amount", the errata text, and model details;
  - Olsson's date, the ICL-score definition, "somewhat arbitrarily", "2.5 to 5 billion tokens", the one-layer sentence, and the "mainly correlational evidence" sentence;
  - Adhikari's §4.3.3 composition-ablation passage.
- On 2026-12-02 every URL in both reports returned HTTP 200 (71 distinct URLs at the time; the repo-wide link check `scripts/check_links.py` now covers all of them; the only exception is an ACM DOI page in the state-of-the-art review, which blocks automated clients).

**Verified only indirectly or with caveats.**
- **Framework equations that exist only as images:** the path expansions in §1.6 and §1.8, the term-importance numbers in §1.11 and the copying histogram. They were transcribed by a subagent that extracted and read the PNGs; I did not re-read the images myself.
- **Olsson:** the ICL score's sign is stated inconsistently in the paper itself. The paper gives both "12B" and "13B" for its largest model, so neither number is quoted here.
- **Edelman:** the arXiv v1 and NeurIPS versions differ in author order, a learning rate and the main proposition. Cite the NeurIPS version for final claims.
- **Zucchet:** the text and Table 1 disagree on whether LayerNorm was used in the associative-recall experiments.
- **ARENA:** the plotted baseline value is an image and was not read. Only the $1/\sqrt{d_{model}}$ test assertion is verified, and the 0.1757 ± 0.0191 figure is this review's own quick reproduction.
- **Corrected during fact-check:** Adhikari's §4.3.3 composition numbers are accuracy *drops* (Q ≈100%, V ≈93.33%, K ≈26.67%), re-read from the arXiv HTML. A first draft had misread them as remaining accuracy.
- **Venues:** Reddy's ICLR 2024 oral status and Singh's PMLR pages were checked by a subagent on the venue sites, not re-opened by me. Sanford et al. and Musat et al. list no venue.
- **Code:** none was found for Reddy, Musat or Adhikari, though some could exist unindexed. The repos for Bietti (`abietti/transformer-birth`), Singh (`icl-dynamics`) and Zucchet have **no license file**: cite them and do not copy code.

**Left unverified.**
- McDougall's Alignment Forum crosspost. The LessWrong post and the author's v2 page were verified.
- Proofs and appendices: Bietti App. B, Edelman App. A/B, Singh App. E/H, Musat appendices.
- Adhikari's bias setting and training length are not reported in the paper.
- **Labeled as our inferences** (logical derivations, not claims from the sources):
  - the TransformerLens ↔ Framework transpose mapping;
  - the rank-8 capacity constraint;
  - the asymptotic-only reading of Sanford et al.;
  - the need for $1/\sqrt{d_{head}}$ in the UI;
  - the feasibility of clamping through hooks.

---

## Addendum: conditions for induction-head formation

Added 2026-12-02, after the main results, to design the control experiment in
[preregistration-addendum-1.md](preregistration-addendum-1.md). Sources were opened by a research agent; items marked
*(unverified)* were seen only in abstracts or snippets. Inferences are labelled as ours.

**Settings where the textbook circuit forms**

- **Olsson et al. 2022** ([PDF](https://arxiv.org/pdf/2209.11895), model details):
  - Models: 1–6 layers, attention-only and with MLPs, d_model 768, context 8192, trained on ~10B tokens of web text,
    books and code. Positions use a shortformer-style variant that never enters the residual stream.
  - No induction heads form in 1-layer models.
  - "Smeared key" models give 1-layer models in-context learning.
  - A second induction mechanism, *pointer arithmetic* (copy an earlier occurrence's position, then shift it by
    Q-composition), "isn't available to the models we study here, since they do not add positional information into
    the residual stream".
- **ARENA ch. 1.2 `attn_only_2L_half`**
  ([solutions.py](https://raw.githubusercontent.com/ARENA-education/ARENA_materials/main/chapter1_transformer_interp/exercises/part2_intro_to_mech_interp/solutions.py)):
  - Model: attention-only, no LayerNorm, no biases, shortformer positions (which ARENA says make induction heads form
    "2-3 times earlier"), d_model 768, n_ctx 2048.
  - ARENA names 0.7 as the previous-token head and notes that 0.4 also uses previous-token information (ablating it
    lowers the induction score by about 0.2); the induction heads are 1.4 and 1.10.
- **Repeated random tokens** are an *evaluation* in ARENA, not training data. The closest training example found is an
  unreviewed repository ([toy-induction-lockout](https://github.com/NitzanBrain/toy-induction-lockout)): 2-layer
  attention-only, d 64, vocabulary 64, random segment + copy. The 2-layer model formed induction; the 1-layer did not.
- **Bietti et al. 2023**, **Edelman et al. 2024**, **Reddy 2023**, **Singh et al. 2024**, **Zucchet et al. 2025** are
  covered above.
  - Edelman: a simpler (unigram) solution is "a distractor which delays learning".
  - Singh: previous-token and induction heads are many-to-many and redundant, so single-head ablations barely hurt.
  - Zucchet: in-context repetition speeds emergence about 4× in their linear-regression task (Fig. 5; 2× for
    cross-sample repetition), and qualitatively also for associative recall (Fig. 16).

**Factors that change whether the circuit forms, as opposed to an alternative solution**

- **Shortcuts in the data.** Kawata et al. 2025 ([arXiv 2512.18634](https://arxiv.org/abs/2512.18634v1)) *(abstract)*:
  in a simplified 1-layer model on a trigger-copy task, the solution depends on a "max-sum" ratio of trigger-to-trigger
  distances: a low ratio gives an induction head, a high ratio a positional shortcut.
  - *Our inference:* in our grammar the class of the *next* word follows from the current word's class, so a head can
    narrow its candidates to earlier words of that class without any previous-word information, and needs it only to
    choose among them. This fits our 1-layer model's high G; the audit's class-lookup check (X1) tests it. (An earlier
    version said the previous word's class follows from the current word's class; that is wrong for this grammar,
    e.g. ANIMAL can follow DET_S or ADJ.)
- **Context length.** Aoyama, Wilcox & Schneider ([arXiv 2511.16893](https://arxiv.org/html/2511.16893)) pretrain a
  50M-parameter 2-layer GPT-2 on natural text; with contexts of 4, 8 or 16 tokens no induction heads formed, at a fixed
  batch size of 16. Our context is 24. (A reader comment on the Olsson et al. page reports induction learned on
  synthetic data with context length 4, so this is setting-specific.)
- **MLPs.** Small models with MLPs still formed induction heads (Olsson). An MLP can act as a feature selector between
  the two attention layers, giving a "generalized induction head" (Chen et al. 2024,
  [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/hash/7aae9e3ec211249e05bd07271a6b1441-Abstract.html))
  *(abstract)*.
- **Width** *(our inference)*.
  - A rank-≤ 8 W_QK cannot make all 26×26 scores exactly c·δ_ij (that needs rank ≥ 25, since softmax ignores a
    per-row offset). But attention only needs each token's self-score to beat its cross-scores by a margin, which is
    possible in 2 dimensions with a small margin and in 6 dimensions with margin 4 (our hand-crafted head uses 6-bit
    even-parity codes). Low rank lowers the achievable margin and adds interference; it does not rule out matching.
  - The 32-dimensional stream must hold token, position and previous-token information. With one-hot features that
    would be ≈ 76 dimensions; with distributed codes it fits (the hand-crafted model uses 6 + 4 + 6 dimensions), at the
    cost of interference.
  - The audit later found that a wider model (d_model 64, d_head 32, d_mlp 128, `gram_wide`) does not form the
    textbook circuit on the grammar either, so width alone does not explain the grammar result.
- **Other implementations of in-context copying:**
  - n-gram heads (Akyürek et al. 2024, [arXiv 2401.12973](https://arxiv.org/abs/2401.12973));
  - concept induction heads (Feucht et al. 2025, [arXiv 2504.03022](https://arxiv.org/abs/2504.03022));
  - induction weakened by removing the loss on copyable tokens ([arXiv 2511.05743](https://arxiv.org/abs/2511.05743));
  - all *(abstracts)*.

**How this project uses it.** The control experiment trains our architecture, and the canonical attention-only +
shortformer architecture, on repeated random spans with no grammar, in a 2×2 design with the grammar runs, plus a
wider variant (d_model 64, d_head 32, d_mlp 128). The circuit analysis now includes previous-token attention summed over heads,
duplicate-token attention (pointer arithmetic) and query-side cuts.
