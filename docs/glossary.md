# Glossary

Generated from `src/tfviz/glossary.py` (also shown in the web app's Glossary tab). Do not edit by hand.

## model

| term | in plain words | precisely |
|---|---|---|
| **token** | One unit of text the model reads, here a whole word, '.' or the start marker <bos>. | An integer id in {0..25}; the vocabulary is 24 words, '.' and <bos>. The input is a sequence of at most 24 tokens. |
| **<bos> (beginning of sequence)** | A special start marker at position 0 of every sentence the model reads. It is never predicted. | Token 0. It gives every head a position it can always attend to: an attention sink. |
| **embedding (W_E)** | A lookup table that turns each word into a list of 32 numbers. | W_E ∈ R^{26×32}; row t is token t's vector. Embedding is a row lookup (equivalently, a one-hot vector times W_E). |
| **positional embedding (W_pos)** | A second lookup that adds 'where am I in the sentence' to each word's numbers. | W_pos ∈ R^{24×32}; row i is added at position i ('standard' positions). With 'shortformer' positions it is added only to the query and key inputs (Press et al. 2021, Shortformer). ([source](https://arxiv.org/abs/2012.15832)) |
| **residual stream** | The running notebook of 32 numbers per word. Every layer reads it and adds its result to it, so the parts communicate only through it. | x = embedding + position + Σ head outputs + Σ MLP outputs. Without LayerNorm this sum is exact, so each component's contribution can be read off. ([source](https://transformer-circuits.pub/2021/framework/index.html#residual-comms)) |
| **no privileged basis** | In a trained model the 32 numbers have no fixed individual meanings; information sits in combinations of them. | Every read and write of the residual stream is a linear map, so rotating the stream (and every matrix that touches it) leaves the computation unchanged. Single dimensions are therefore not special. ([source](https://transformer-circuits.pub/2021/framework/index.html#residual-comms)) |
| **d_model, d_head, d_mlp, n_ctx** | The model's sizes: 32 numbers per word, 8 numbers per head, 64 MLP neurons, at most 24 tokens. | d_model = 32 (residual width), n_heads = 2 per layer with d_head = 8, d_mlp = 64, n_ctx = 24, d_vocab = 26. |
| **layer** | One round of 'attention, then MLP'. This model has two. | A transformer block: x ← x + Σ_h head_h(x), then x ← x + MLP(x). |
| **bias terms (and why they are zero)** | Fixed numbers a layer adds regardless of its input. This model has none; a dimension that is always 1 can play their role. | All b_Q, b_K, b_V, b_O, b_in, b_out, b_U are frozen at 0, as in the Framework paper. Without biases every layer is a pure matrix multiplication, which keeps the circuit math exact. ([source](https://transformer-circuits.pub/2021/framework/index.html#model-simplifications)) |
| **LayerNorm (and why there is none)** | Most real models rescale the stream before each layer. We leave that out so the stream stays an exact sum. | With LayerNorm, component writes are rescaled per position before being read, so the decomposition holds only up to a variable scale; without it, direct logit attribution and path expansion are exact. ([source](https://transformer-circuits.pub/2021/framework/index.html#model-simplifications)) |

## attention

| term | in plain words | precisely |
|---|---|---|
| **attention head** | A part that looks back at earlier words and copies information from the ones it finds relevant. | head(x)_i = Σ_j A_ij x_j W_V W_O with A = softmax(causal(q·k / √d_head)); its output is added to the stream. ([source](https://transformer-circuits.pub/2021/framework/index.html#architecture-attn-as-movement)) |
| **query, key, value (q, k, v)** | Three small vectors per word: the query says what this word is looking for, the key says what each word offers, and the value is what gets passed on. | q = x W_Q, k = x W_K, v = x W_V, each of size d_head = 8. They are intermediate by-products of the two real objects, W_QK and W_OV. |
| **attention score** | How well a query matches a key; a bigger score means more attention. | s_ij = q_i · k_j / √d_head for j ≤ i. Dividing by √8 stops the softmax from saturating too early (Vaswani et al. 2017, §3.2.1). ([source](https://arxiv.org/abs/1706.03762)) |
| **causal mask** | A word may only look at itself and earlier words, never at later ones. | s_ij = −∞ for j > i before the softmax, so A_ij = 0. In the score grids these cells are gray. |
| **softmax** | Turns a list of scores into positive weights that add up to 1. | softmax(s)_j = e^{s_j} / Σ_k e^{s_k}. |
| **attention pattern (A)** | For each word, how much it listens to each earlier word. Each row adds up to 1. | A = softmax of the masked scores, a 24×24 lower-triangular matrix per head. It is the only nonlinear part of a head. |
| **attention sink** | When a head has nothing to look for, it parks its attention on <bos>, which passes on nothing useful. | Attention weights must sum to 1, so 'attend to nothing' is implemented as attending to a token whose value contributes (almost) nothing, typically the first token (Xiao et al. 2024). ([source](https://arxiv.org/abs/2309.17453)) |
| **W_O (output matrix)** | Turns a head's 8-number result back into 32 numbers it can add to the stream. | W_O^h ∈ R^{8×32}; head output = z W_O with z = A v. |
| **heads are independent and additive** | Each head adds its own result to the stream; heads do not talk to each other directly. | Concatenating heads and multiplying by W_O equals Σ_h z_h W_O^h. ([source](https://transformer-circuits.pub/2021/framework/index.html#architecture-attn-independent)) |

## MLP

| term | in plain words | precisely |
|---|---|---|
| **MLP** | A small two-layer network applied to each word separately; it can act like a lookup table. | MLP(x) = ReLU(x W_in) W_out with W_in ∈ R^{32×64} and W_out ∈ R^{64×32}. It never moves information between positions. |
| **neuron** | One of the MLP's 64 detectors: it fires when its pattern is present in the stream. | Neuron n: pre-activation x · W_in[:, n]; post-activation ReLU of that; it writes post · W_out[n, :]. |
| **ReLU** | 'Keep positive numbers, turn negative ones into 0.' | ReLU(z) = max(0, z), the MLP's nonlinearity. The on/off pattern of all neurons is its 'gate'. |

## output

| term | in plain words | precisely |
|---|---|---|
| **unembedding (W_U) and logits** | At the top, the final 32 numbers are compared with every word's direction to give each possible next word a score. | logits = x_final W_U with W_U ∈ R^{32×26}; probabilities = softmax(logits). |
| **loss and nats** | How surprised the model is by the actual next word: lower is better. 0 means certain and right. | Cross-entropy −ln p(actual next token), measured in nats (natural log). Guessing uniformly among the 25 possible tokens costs ln 25 ≈ 3.22 nats. |
| **temperature, greedy, sampling** | How the next word is picked when generating: greedy takes the most likely word, sampling picks at random according to the probabilities, and a higher temperature makes the choice more random. | Sample from softmax(logits / T). T = 0 means argmax (greedy). Sampling uses a seeded generator, so runs are reproducible. |
| **autoregressive generation** | Writing text one word at a time: predict a word, append it, repeat. | t_{i+1} ~ p(· | t_0..t_i), repeated until the 24-token context is full. |
| **KV cache** | When a word is added, the earlier words' keys and values do not change, so they are stored and reused; only the new word is computed. | Because of the causal mask, k_j and v_j for j < T are independent of later tokens. Decoding computes q, k, v for position T only and attends over the cached K, V (see Pope et al. 2022). The page checks this against full recomputation. ([source](https://arxiv.org/abs/2211.05102)) |

## circuits

| term | in plain words | precisely |
|---|---|---|
| **QK circuit** | Which words a head wants to look at, read directly from its weights. | W_QK = W_Q W_Kᵀ (TransformerLens row convention). The full QK circuit W_E W_QK W_Eᵀ / √d_head gives [query word, key word] scores. ([source](https://transformer-circuits.pub/2021/framework/index.html#splitting-attention-head-terms-into-circuits)) |
| **OV circuit** | What a head writes when it looks at a word: which output words it makes more or less likely. | W_OV = W_V W_O. The full OV circuit W_E W_OV W_U gives [attended word, output logit] effects. ([source](https://transformer-circuits.pub/2021/framework/index.html#splitting-attention-head-terms-into-circuits)) |
| **copying score (eigenvalues)** | One number saying whether a head copies, i.e. raises the likelihood of the word it looks at: +1 = pure copying, −1 = anti-copying. | Σλ / Σ|λ| over the eigenvalues of the full OV circuit (BOS excluded), computed on the d_head×d_head matrix. ([source](https://transformer-circuits.pub/2021/framework/index.html#copying-matrix)) |
| **Q-, K-, V-composition** | A later head building on an earlier one by reading what it wrote with its queries, keys or values. | Composition score ‖W_A W_B‖_F / (‖W_A‖‖W_B‖) with W_A = W_OV of the layer-0 head and W_B = W_QK (Q), W_QKᵀ (K) or W_OV (V) of the layer-1 head. The random-matrix baseline is ≈ 1/√32. ([source](https://transformer-circuits.pub/2021/framework/index.html#three-kinds-of-composition)) |
| **previous-token head** | A head that looks exactly one word back. | Previous-token score = mean attention from t to t − 1. |
| **induction head** | A head that finds an earlier occurrence of the current word and looks at the word that came after it, so that word can be predicted again: '…A B … A → B'. | It attends to {s + 1 : x_s = x_t, s < t} (prefix matching) and copies it (OV copying). The classic circuit uses K-composition with a previous-token head. ([source](https://transformer-circuits.pub/2021/framework/index.html#induction-heads)) |
| **IS_gram (induction score)** | How much of a head's attention goes to 'the word after an earlier copy of the current word', where copying pays. | Mean over mask E of Σ_{s+1: x_s = x_t, s<t} A_{t, s+1}. The classic score on repeated random words is reported as IS_rand. |
| **path expansion and virtual heads** | Writing the output as a sum of routes through the network: straight from embedding to output, through one head, through a head and then another head, and so on. | With attention patterns (and here also ReLU on/off gates) frozen, logits = W_U(1+M1)(1+A1)(1+M0)(1+A0)x0 expands into 36 exactly additive terms. Two-head terms are virtual heads. Freezing the gates is our extension of the paper's attention-only expansion; that frozen ReLU gates give the exact local affine map is known (Balestriero & Baraniuk 2018, ICML, proceedings.mlr.press/v80/balestriero18b). ([source](https://transformer-circuits.pub/2021/framework/index.html#path-expansion-of-logits)) |
| **direct logit attribution** | How much each part's write pushes up the score of a particular next word. | For component c with write w_c at a position, its contribution to word v's logit is w_c · W_U[:, v]. The contributions sum exactly to the logit (no LayerNorm). Term as used in ARENA ch. 1.2. ([source](https://learn.arena.education/chapter1_transformer_interp/02_intro_mech_interp/2-finding-induction-heads/)) |
| **logit lens** | Peeking at what the model would predict if it stopped after a given layer. | softmax(x_ℓ W_U) for the residual stream x_ℓ after each block (nostalgebraist 2020). ([source](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens)) |

## experiments

| term | in plain words | precisely |
|---|---|---|
| **ablation (zero, mean)** | Switching a part off to see what breaks. 'Zero' removes its output; 'mean' replaces it with its average output, keeping typical values but removing input-specific information. | Replace a head's z (or an MLP's output) by 0 or by its per-position mean over 2,000 validation sequences. Mean ablation as in Wang et al. 2023 (IOI, ICLR 2023). ([source](https://arxiv.org/abs/2211.00593)) |
| **K-composition wire cut** | Removing one layer-0 head's write only from what one layer-1 head's keys see, to test whether the layer-1 head relies on it. | Key input of L1Hj := resid − write of L0Hi; queries, values and other heads are unchanged. |
| **preregistration** | Writing down the hypotheses, thresholds and analysis before running the experiments, so results cannot be cherry-picked. | Frozen at git tag prereg-v1 (reports/preregistration.md); decisions are applied mechanically by analyze.py. |
| **seed** | The starting point of the random numbers. Different seeds give differently initialised models trained on different random data. | Main runs use seeds 0–4. Seed 0 is shown on the page, a choice fixed before training. |
| **hand-crafted model** | A model of the same shape whose every weight was set by hand, so each part has a named job. | A previous-token head, an induction head with a <bos> sink, a ReLU grammar-lookup MLP and resting heads; 10 scalar dials are tuned on validation data. See 'What the 32 numbers mean'. |
| **untrained model** | The same network with random starting weights, before any learning. It shows what training changed. | TransformerLens default initialisation, seeds 0–4. |
| **training step and checkpoint** | One update of the weights on a batch of 256 training sequences (24 tokens each). A checkpoint is a saved copy of the weights during training. | 20,000 steps per run; 16 of the 38 log-spaced checkpoints are on the page (training-step slider). |

## evaluation

| term | in plain words | precisely |
|---|---|---|
| **toy grammar** | The made-up language the model learns: 'the big cat sat on my rug .' and similar, from 24 words in 7 word classes, plus '.'. | An exact first-order Markov chain over words (each class has one role; word uniform within class). It has 4,960 possible sentences. |
| **repeated sentences (p_rep)** | In the training data, each later sentence is, half the time, an exact copy of an earlier one, so copying from context pays off. | With p_rep = 0.5, sentence k ≥ 2 copies a uniformly chosen earlier sentence; otherwise it is fresh. |
| **bigram oracle** | The best possible guess from the grammar alone, ignoring everything but the current word. | P(next | current word) of the exact chain; it defines G = 0. |
| **Bayes-optimal reader ('ideal reader')** | The best possible guess for this data: it knows sentences may repeat and how likely that is. | Exact posterior over 'fresh' vs 'copy of earlier sentence j' given the visible prefix. It defines G = 1. π is its belief that the current sentence is a copy. |
| **IH oracle** | Grammar plus 'copy what followed an earlier occurrence of this word', each earlier occurrence equally likely. | λ_class · uniform over followers of earlier occurrences of x_t + (1 − λ) · bigram, with λ fitted on validation data. |
| **masks E, F, S1, A** | Groups of positions used for scoring. E: copying clearly pays. F: copying would be a mistake. S1: the first sentence (grammar only). A: everything. | E: π_t ≥ 0.9. F: at least one finished sentence and π_t ≤ 0.1. S1: no finished sentence yet. E, F and S1 also require the grammar's next-word distribution to be non-deterministic (H_t > 0). All depend only on the prefix, so on each mask no predictor beats the Bayes-optimal one in expected loss (Gibbs' inequality). |
| **gain fraction G** | The share of the possible improvement from copying that a model achieves: 0 = grammar alone, 1 = perfect reader. It can be negative for a model worse than the grammar. | G = (L_E[bigram] − L_E[model]) / (L_E[bigram] − L_E[Bayes]) on the test split, with a 95% cluster-bootstrap CI. |
