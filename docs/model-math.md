# Model math

This document collects the equations implemented in `src/tfviz` and re-implemented in `web/src/lib/model`.

**Conventions.** TransformerLens (TL) multiplies row vectors on the left: `x @ W`. The Framework paper
([Elhage et al. 2021](https://transformer-circuits.pub/2021/framework/index.html)) uses column vectors, so its matrices are the
transposes of TL's.

## 1. Forward pass (no LayerNorm, zero biases)

Notation: tokens $t_0..t_{T-1}$, with $t_0$ = BOS; embedding $W_E \in \mathbb{R}^{V\times d}$; positional embedding
$W_{pos} \in \mathbb{R}^{n_{ctx}\times d}$.

$$x^{(0)}_i = W_E[t_i] + W_{pos}[i] \qquad \text{(hook\_embed + hook\_pos\_embed = blocks.0.hook\_resid\_pre)}$$

For each layer $l$ and head $h$ (TL hook names in brackets):

$$q_i = x_i W_Q^{l,h},\quad k_j = x_j W_K^{l,h},\quad v_j = x_j W_V^{l,h} \quad [\text{attn.hook\_q/k/v}]$$
$$s_{ij} = \frac{q_i\cdot k_j}{\sqrt{d_{head}}}\ (j\le i),\qquad A_{ij} = \mathrm{softmax}_j(s_{ij}) \quad [\text{hook\_attn\_scores, hook\_pattern}]$$
$$z_i = \sum_j A_{ij} v_j,\qquad \mathrm{head}_i = z_i W_O^{l,h} \quad [\text{hook\_z}]$$
$$x^{mid} = x + \sum_h \mathrm{head} \quad [\text{hook\_attn\_out, hook\_resid\_mid}]$$
$$x^{post} = x^{mid} + \mathrm{ReLU}(x^{mid} W_{in}) W_{out} \quad [\text{mlp.hook\_pre/post, hook\_mlp\_out, hook\_resid\_post}]$$
$$\mathrm{logits}_i = x^{(L)}_i W_U$$

The residual stream after the last layer is exactly the sum of all component writes:

$$x^{(L)} = \underbrace{W_E[t] + W_{pos}}_{\text{embeddings}} + \sum_{l,h}\mathrm{head}^{l,h} + \sum_l \mathrm{mlp}^l .$$

This holds because there is no LayerNorm to rescale the writes. Direct logit attribution (each term $\times W_U$) is therefore
exact. The Residual tab of the web app shows exactly this sum.

**KV cache.** With causal masking, position $i$ never depends on positions $j>i$. So when a token is appended, every earlier
$k_j, v_j$ (and every earlier residual vector) is unchanged. Only the new position's row has to be computed:
- its query attends over the cached keys plus its own key;
- the cache grows by one row per head per layer.

The vitest suite checks that incremental decoding equals full recomputation.

## 2. Circuits (Framework paper ↔ TL)

| object | Framework (column vectors) | here (TL row vectors) | shape |
|---|---|---|---|
| QK bilinear form | $W_{QK}=W_Q^\top W_K$ | `QK = W_Q @ W_K.T / sqrt(d_head)` | d × d |
| OV map | $W_{OV}=W_O W_V$ | `OV = W_V @ W_O` | d × d |
| full QK circuit | $W_E^\top W_{QK} W_E$ | `W_E @ QK @ W_E.T` (rows = query token) | V × V |
| full OV circuit | $W_U W_{OV} W_E$ | `W_E @ OV @ W_U` (rows = attended token) | V × V |
| K-composition circuit | $W_E^\top W_{QK}^{h_2} W_{OV}^{h_1} W_E$ | `W_E @ QK2 @ (W_E @ OV1).T` | V × V |

**Layer-0 score decomposition.** With standard positional embeddings,
$x = e + p$ and $s_{ij} = e_iQKe_j^\top + e_iQKp_j^\top + p_iQKe_j^\top + p_iQKp_j^\top$. This is exact; it is tested in
`tests/test_circuits.py`.

**Copying score** (Framework, "Detecting Copying Behavior"): $\sum_i\lambda_i / \sum_i|\lambda_i|$ over the eigenvalues of
the full OV circuit, excluding BOS. Because $\mathrm{eig}(AB)$ and $\mathrm{eig}(BA)$ share their non-zero eigenvalues
([Framework, "Working with Low-Rank Matrices"](https://transformer-circuits.pub/2021/framework/index.html#working-with-low-rank-matrices)), it is
computed on the $d_{head}\times d_{head}$ matrix `W_O @ W_U' @ W_E' @ W_V`.

**Composition scores.** $\lVert AB\rVert_F/(\lVert A\rVert_F\lVert B\rVert_F)$ with $A$ = OV of the layer-0 head and $B$ =
`QK` (Q), `QK.T` (K) or `OV` (V) of the layer-1 head. The ordering matches TL's `all_composition_scores`, and this is tested.
The baseline comes from random Gaussian matrices of the same shapes (2,000 draws). At $d=32$, $d_{head}=8$ its mean is about
0.175, i.e. about $1/\sqrt{d_{model}}$, the value ARENA ch. 1.2's tests check. Elhage et al. subtract this random mean;
TL's `all_composition_scores` subtracts nothing.

**Path expansion with frozen patterns and ReLU gates (our extension).** Freeze every attention pattern $A^{l,h}$ and every
MLP's ReLU gate $D^l = \mathbb{1}[\mathrm{pre}>0]$. Each component is then linear in its input:

$$\mathrm{head}(x) = A\,(xW_V)\,W_O,\qquad \mathrm{mlp}(x) = ((xW_{in})\odot D)\,W_{out}$$

The residual recursion then expands as

$$\mathrm{logits} = W_U\,(1+M_1)(1+A_1)(1+M_0)(1+A_0)\,x^{(0)},\qquad A_l = \textstyle\sum_h \mathrm{head}^{l,h}$$

This gives $3\times2\times3\times2 = 36$ path terms, which sum exactly to the logits:
- the direct path;
- single components;
- virtual heads such as L0H0→L1H0 (V-composition);
- head→MLP chains, and so on.

The Framework's expansion covers attention-only models. Freezing the MLP gates is our addition to that expansion, and it
is labelled as such wherever it is shown. That a ReLU network with frozen gates is an exact local affine map is known
([Balestriero & Baraniuk 2018, A Spline Theory of Deep Learning, ICML](https://proceedings.mlr.press/v80/balestriero18b.html), Theorem 1). The expansion is exact for one input but describes the
network only locally, and truncating it is not monotone in path order for three main seeds (paper, Appendix C).

## 3. Data and the Bayes-optimal predictor

**Grammar.** Every class has exactly one role, so

$$P(t'\mid t) = \frac{T[c(t), c(t')]}{|c(t')|}$$

with $T$ the class-transition matrix. This is the exact next-token law inside a fresh sentence.

**Generative process.** Each sentence $k\ge 2$ is, with probability $\rho$, a copy of sentence $j$, with $j$ uniform over the
$k-1$ earlier sentences. Otherwise it is fresh.

**Bayes predictor.** Given the completed sentences $s_1..s_K$ and the current partial sentence $u=(u_1..u_L)$, the hypotheses
are "fresh" and "copy of $j$":

$$w_{\text{fresh}} \propto (1-\rho\,[K\ge1])\prod_{m=1}^{L} P(u_m\mid u_{m-1}),\qquad w_j \propto \frac{\rho}{K}\,\mathbb{1}[s_j[1..L]=u]$$
$$p^*(w) = w_{\text{fresh}}\,P(w\mid x_t) + \sum_j w_j\,\mathbb{1}[s_j[L+1]=w],\qquad \pi_t = 1-w_{\text{fresh}}$$

**Why this is exact.**
1. Sentence $k$'s law, given the *realised* earlier sentences, is this mixture, however those earlier sentences were
   generated. So the hidden choices of earlier sentences never need to be summed out.
2. Hypotheses are indexed by position $j$, so duplicate earlier sentences simply add up.
3. Truncation removes only future tokens.

`tests/test_oracles.py` checks the closed form against brute-force enumeration over all hidden assignments (25 sequences, plus
a duplicate case) and against Monte Carlo frequencies of the sampler.

**Masks and the primary metric.** For any predictor $q$ and any set of positions chosen from the prefix,
$\mathbb{E}[-\log q] \ge \mathbb{E}[-\log p^*]$ (Gibbs' inequality, applied per prefix;
[Cover & Thomas 2006](https://doi.org/10.1002/047174882X), Theorem 2.6.3). The masks E/F/S1/A depend only on $\pi_t$,
$H_t$ and $K_t$, all functions of the prefix, so on each mask no predictor beats the Bayes-optimal one in expected loss:
a model cannot raise $G$ above 1 in expectation by exploiting how positions are selected. The primary metric is

$$G = \frac{L_E[\text{bigram}] - L_E[\text{model}]}{L_E[\text{bigram}] - L_E[\text{Bayes}]}.$$

## 4. Hand-crafted model

**Residual layout** (`src/tfviz/handcrafted.py`):

| dims | content |
|---|---|
| 0–5 | barcode |
| 6–9 | position |
| 10–15 | previous barcode |
| 16–21 | copied barcode |
| 22–29 | next-class log-probs |
| 30 | constant |
| 31 | is-BOS (= 5) |

**Barcodes.** Barcodes are $\{\pm1\}^6$ with an even number of $-1$s. Distinct codes therefore have dot products in
$\{2,-2,-6\}$. They are assigned by a seeded local search that minimises dot-2 pairs among words that can follow the same word.

**L0H0 (previous token).** $p_i = (\cos\omega_1 i, \sin\omega_1 i, \cos\omega_2 i, \sin\omega_2 i)$ with
$\omega_1=\pi/12$, $\omega_2=47\pi/60$. Set $W_Q = sR(\omega)$ and $W_K = sI$ in each frequency plane, with
$s^2/\sqrt{d_{head}} = \kappa$. Then

$$s_{ij} = \kappa\big(\cos\omega_1(i-1-j)+\cos\omega_2(i-1-j)\big),$$

which is maximal at $j=i-1$. The OV circuit copies the barcode into dims 10–15.

**L1H0 (induction).**

$$s_{ij} = \lambda\,(\text{barcode}_i\cdot\text{prevbarcode}_j) + \sigma\,[j=\text{BOS}].$$

A match scores $6\lambda$. Near misses score at most $2\lambda$. When nothing matches, the BOS "sink" $\sigma$ wins. The OV
circuit copies the barcode at the key position (the token after the match) into dims 16–21. This is K-composition: the key
reads what L0H0 wrote.

**MLP0.** Neuron $w$ has pre-activation $\text{barcode}_w\cdot x - 4$. That is 2 for word $w$ and at most −2 for every other
word, so after the ReLU only $w$'s neuron fires. It writes $\log T[c(w),\cdot]$ into dims 22–29.

**Unembedding.** $\mathrm{logit}(w) = \log P(w\mid x_t) + \alpha_{c(w)}\,(\text{copied}\cdot\text{barcode}_w)/6$. For a
single copied word $w^*$,
$\mathrm{softmax}(\log P + \alpha\mathbb{1}[w=w^*]) = (1-\pi)P + \pi\,\mathbb{1}[w^*]$ exactly when
$\alpha = \log\!\big(1+\pi/((1-\pi)P(w^*))\big)$. So with the right copy strengths, the model's output *is* a Bayes-style
mixture.
