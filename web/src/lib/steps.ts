// The guided forward pass: an ordered list of steps, each with what the stage shows and an explanation.
//
// Global context: the Forward tab walks through one forward pass in 22 steps (embedding -> layer 0
// attention -> MLP 0 -> layer 1 attention -> MLP 1 -> unembedding -> probabilities -> "it's all a sum").
// Every explanation has a plain-language part, the exact equation (KaTeX, TransformerLens row-vector
// convention: x @ W) and a pointer to the section of Elhage et al. 2021 it illustrates.

const FW = "https://transformer-circuits.pub/2021/framework/index.html";

export type StepKind =
  | "tokens" | "embed" | "pos" | "qkv" | "scores" | "pattern" | "move" | "write"
  | "mlpPre" | "mlpRelu" | "mlpWrite" | "unembed" | "probs" | "sum";

export interface Step {
  id: string;
  kind: StepKind;
  layer?: number;
  station: string; // metro-map station highlighted while this step is shown
  title: string;
  intuition: string;
  math: string;
  detail: string;
  see: string; // what the stage shows for this step (caption above the picture)
  cite?: { label: string; href: string };
}

function attnSteps(l: number): Step[] {
  const isL1 = l === 1;
  return [
    {
      id: `qkv${l}`, kind: "qkv", layer: l, station: `L${l}attn`,
      title: `Layer ${l}: every head reads the residual stream`,
      see: `On the stage: the residual stream at the followed word (32 numbers), and for each layer-${l} head the 8-number query, key and value made from it. Hover a cell for its value.`,
      intuition: isL1
        ? "Layer-1 heads read the same stream, which now also contains what layer 0 wrote. A key vector built from that extra information is how one head can build on another (K-composition)."
        : "Each attention head makes three small vectors from the residual stream at every position: a query (what am I looking for?), a key (what do I offer?) and a value (what would I pass on?).",
      math: String.raw`q_i = x_i W_Q^{h},\quad k_j = x_j W_K^{h},\quad v_j = x_j W_V^{h}\qquad (W_Q^h \in \mathbb{R}^{32\times 8})`,
      detail: "Queries, keys and values are only 8 numbers each (d_head = 8): heads read low-rank slices of the 32-dimensional stream. The paper calls q, k, v intermediate by-products of the two real objects, W_QK and W_OV.",
      cite: { label: "Framework: Attention Heads as Information Movement", href: `${FW}#architecture-attn-as-movement` },
    },
    {
      id: `scores${l}`, kind: "scores", layer: l, station: `L${l}attn`,
      title: `Layer ${l}: queries meet keys`,
      see: `On the stage: one grid per head. Rows are the word doing the looking (query), columns the word looked at (key); colour is the score. Gray cells are masked future positions. The outlined row is the followed word; its five highest scores are listed below each grid.`,
      intuition: "Each position compares its query with the key of every earlier position. A big dot product means 'this earlier token is what I'm looking for'. Future positions are masked out: the model may only look back.",
      math: String.raw`s_{ij} = \frac{q_i \cdot k_j}{\sqrt{d_{head}}}\ \ (j \le i),\qquad s_{ij} = -\infty\ \ (j > i)`,
      detail: "Why divide by √8? A dot product of two 8-number vectors grows with their length; dividing by √(d_head) keeps scores in a range where softmax does not become a hard 0/1 switch too early (Vaswani et al. 2017, §3.2.1, arxiv.org/abs/1706.03762). Because q and k are both linear in the stream, s_ij = x_i W_QK x_jᵀ / √8 with W_QK = W_Q W_Kᵀ: one bilinear form per head (the QK circuit, see the Circuits tab).",
      cite: { label: "Framework: Splitting heads into QK and OV circuits", href: `${FW}#splitting-attention-head-terms-into-circuits` },
    },
    {
      id: `pattern${l}`, kind: "pattern", layer: l, station: `L${l}attn`,
      title: `Layer ${l}: softmax turns scores into an attention pattern`,
      see: `On the stage: arcs from the followed word to the words it attends to (one colour per head, thicker = more attention), and each head's full attention pattern (rows sum to 1). The list shows the followed word's five strongest targets.`,
      intuition: isL1
        ? "An induction head (in the hand-crafted model: L1H0) attends to the token right after an earlier copy of the current word. With nothing to match, it parks its attention on the first token (an attention sink). Check whether the trained model does the same."
        : "Softmax turns each row of scores into weights that sum to 1: how much the position listens to each earlier token. A previous-token head (in the hand-crafted model: L0H0) puts almost all its weight one step back.",
      math: String.raw`A_{ij} = \frac{e^{s_{ij}}}{\sum_{j' \le i} e^{s_{ij'}}},\qquad \sum_j A_{ij} = 1`,
      detail: "The attention pattern A is the only nonlinear part of a head. Freeze it and the head becomes a linear map: the paper's 'freezing attention patterns' trick, used here for path expansion.",
      cite: { label: "Framework: OV and QK independence", href: `${FW}#ov-and-qk-independence` },
    },
    {
      id: `move${l}`, kind: "move", layer: l, station: `L${l}attn`,
      title: `Layer ${l}: values move between positions`,
      see: `On the stage: for each head, the value vectors of the three most-attended words, already multiplied by their attention weight; their sum z (8 numbers); and z × W_O, the 32 numbers the head adds to the stream.`,
      intuition: "Each position collects the value vectors of the tokens it attends to, weighted by attention, and projects the result back up to 32 numbers. This is the only place where information moves between positions.",
      math: String.raw`z_i = \sum_j A_{ij}\, v_j,\qquad \mathrm{head}^h(x)_i = z_i\, W_O^{h} = \sum_j A_{ij}\, x_j\, W_V^h W_O^h`,
      detail: "W_OV = W_V W_O (32 x 32, rank <= 8) decides what is read from the source and how it is written to the destination: the OV circuit.",
      cite: { label: "Framework: h(x) = (A ⊗ W_O W_V) x", href: `${FW}#architecture-attn-as-movement` },
    },
    {
      id: `write${l}`, kind: "write", layer: l, station: `L${l}attn`,
      title: `Layer ${l}: heads add their outputs to the stream`,
      see: `On the stage: the stream before layer ${l}, each head's output, and their sum, which is the stream after attention. All strips share one colour scale, so you can see which head changed which numbers. A faded strip is an ablated head.`,
      intuition: "Each head simply adds its output to the residual stream. Heads don't talk to each other directly: they communicate only by writing into and reading from this shared stream.",
      math: String.raw`x^{\text{mid}} = x + \sum_h \mathrm{head}^h(x)`,
      detail: "Concatenating heads and multiplying by W_O is exactly the same as each head adding its own W_O^h z^h: heads are independent and additive.",
      cite: { label: "Framework: Attention heads are independent and additive", href: `${FW}#architecture-attn-independent` },
    },
  ];
}

function mlpSteps(l: number): Step[] {
  return [
    {
      id: `mlpPre${l}`, kind: "mlpPre", layer: l, station: `MLP${l}`,
      title: `MLP ${l}: 64 neurons read the stream`,
      see: `On the stage: the 32-number stream entering MLP ${l} and the 64 neuron pre-activations it produces (one cell per neuron; 4 rows of 16). Hover for the neuron number and value.`,
      intuition: l === 0
        ? "The MLP works on each position separately. Each of its 64 neurons takes a weighted sum of the 32 numbers in the stream: a detector for some pattern."
        : "The second MLP again works on each position separately, now seeing everything both attention layers wrote.",
      math: String.raw`\mathrm{pre}_i = x^{\text{mid}}_i\, W_{in},\qquad W_{in} \in \mathbb{R}^{32\times 64}`,
      detail: "Unlike attention, the MLP never moves information between positions; it transforms the information that is already at a position.",
      cite: { label: "Framework: MLP layers", href: `${FW}#mlp-layers` },
    },
    {
      id: `mlpRelu${l}`, kind: "mlpRelu", layer: l, station: `MLP${l}`,
      title: `MLP ${l}: ReLU keeps only the active neurons`,
      see: `On the stage: the 64 pre-activations before and after ReLU (negative cells become 0), and the list of neurons that stay active, with their meaning in the hand-crafted model.`,
      intuition: "ReLU sets every negative pre-activation to zero. Only neurons whose pattern is present stay on. In the hand-crafted model each MLP-0 neuron detects exactly one word.",
      math: String.raw`\mathrm{post}_i = \max(0, \mathrm{pre}_i)`,
      detail: "This on/off gate is the nonlinearity that makes MLPs hard to analyse. Freezing the gates (as the Circuits tab's path expansion does) makes the MLP linear for one input.",
    },
    {
      id: `mlpWrite${l}`, kind: "mlpWrite", layer: l, station: `MLP${l}`,
      title: `MLP ${l}: active neurons write back`,
      see: `On the stage: the stream before MLP ${l}, what the MLP writes, and the resulting stream after layer ${l}, on one shared colour scale.`,
      intuition: "Each active neuron adds its output direction, scaled by how active it is, to the residual stream. The hand-crafted model's word detectors write 'which word classes can come next'.",
      math: String.raw`x^{\text{post}} = x^{\text{mid}} + \mathrm{post}\, W_{out},\qquad W_{out} \in \mathbb{R}^{64\times 32}`,
      detail: "W_U W_out (32 -> 26) is a linear readout of each neuron's direct effect on the logits.",
      cite: { label: "Framework: MLP layers appendix", href: `${FW}#mlp-layers` },
    },
  ];
}

export const STEPS: Step[] = [
  {
    id: "tokens", kind: "tokens", station: "tokens",
    title: "Words become token ids",
    see: "On the stage: the sentence as word chips (with position numbers) and each word's token id. The outlined chip is the position the stage follows; click another chip to switch.",
    intuition: "The model doesn't see letters, only token ids. Our toy vocabulary has 26 tokens: a start token, a full stop and 24 words. Each prediction is made at one position: 'what comes after this word?'",
    math: String.raw`t = (t_0, t_1, \dots, t_{T-1}),\quad t_0 = \langle\mathrm{bos}\rangle,\quad t_i \in \{0,\dots,25\}`,
    detail: "Click any word to choose the position whose computation the stage follows. The first token is always <bos>, which gives every head a safe place to put attention.",
  },
  {
    id: "embed", kind: "embed", station: "embed",
    title: "Each token looks up a vector",
    see: "On the stage: the whole embedding matrix W_E (26 tokens × 32 numbers) with the followed word's row outlined, and that row copied out as the word's vector.",
    intuition: "Every token id selects one row of the embedding matrix W_E: a list of 32 numbers that represents the word. Same word, same vector, wherever it appears.",
    math: String.raw`x_i^{\text{tok}} = W_E[t_i],\qquad W_E \in \mathbb{R}^{26\times 32}`,
    detail: "In the hand-crafted model dims 0–5 hold a 6-bit 'barcode' of the word. Dim 30 is 1 for every word: the model has no bias terms (like the paper, all biases are zero), and a dimension that is always 1 lets later weights add fixed amounts, exactly what a bias would do. Dim 31 is 5 only for <bos>, so heads can find the start token and use it as a resting place. All other dims start at 0 and are filled by later layers: see 'What the 32 numbers mean' below the explanation.",
    cite: { label: "Framework: zero-layer transformer (W_U W_E)", href: `${FW}#zero-layer-transformers` },
  },
  {
    id: "pos", kind: "pos", station: "embed",
    title: "Add position: the residual stream begins",
    see: "On the stage: the word vector, the position vector for this position, and their sum x₀; below, x₀ for every position (one row each): the residual stream before layer 0.",
    intuition: "A second lookup adds where the word is (position 0, 1, 2...). The sum x0 is the start of the residual stream: one vector per position that every later layer reads from and writes to.",
    math: String.raw`x^{(0)}_i = W_E[t_i] + W_{pos}[i]`,
    detail: "The residual stream has no privileged basis and does no computation itself: it is a communication channel.",
    cite: { label: "Framework: the residual stream as a communication channel", href: `${FW}#residual-comms` },
  },
  ...attnSteps(0),
  ...mlpSteps(0),
  ...attnSteps(1),
  ...mlpSteps(1),
  {
    id: "unembed", kind: "unembed", station: "unembed",
    title: "Read out: the stream becomes logits",
    see: "On the stage: the final residual stream at the followed word, and the 10 highest next-word logits it produces (bars grow right for positive, left for negative values).",
    intuition: "At the top, the final residual vector is compared with every word's unembedding direction. The result is one score (logit) per possible next word.",
    math: String.raw`\ell_i = x^{(2)}_i\, W_U,\qquad W_U \in \mathbb{R}^{32\times 26}`,
    detail: "The path straight from the embedding (W_E + W_pos) to W_U (the direct path) can only use the current word and its position, so it learns mostly bigram statistics: 'after the comes an adjective or an animal'.",
    cite: { label: "Framework: zero-layer transformers", href: `${FW}#zero-layer-transformers` },
  },
  {
    id: "probs", kind: "probs", station: "unembed",
    title: "Softmax: a probability for every next word",
    see: "On the stage: the model's top next-word probabilities next to the Bayes-optimal 'ideal reader' and the grammar alone (bigram), for the same words. If the actual next word is known, it is marked and its loss is shown.",
    intuition: "Softmax turns logits into probabilities. Compare the model with the grammar alone (bigram) and with an ideal reader that knows the data has repeated sentences (Bayes-optimal).",
    math: String.raw`p(t_{i+1} = w) = \frac{e^{\ell_{i,w}}}{\sum_{w'} e^{\ell_{i,w'}}},\qquad \text{loss}_i = -\log p(t_{i+1})`,
    detail: "The ideal reader's belief that the current sentence is a copy (pi) is shown above the bars. The metric G measures how much of the possible gain from copying a model realises.",
  },
  {
    id: "sum", kind: "sum", station: "unembed",
    title: "It's all a sum",
    see: "On the stage: left, every component's write at this position on one colour scale, and their sum, the final stream. Right, how much each component pushes the logit of the predicted word; the bars add up to that logit.",
    intuition: "With no LayerNorm, the final residual stream is exactly the embedding plus every head's write plus every MLP's write. So each component's contribution to the predicted word's logit can be read off directly.",
    math: String.raw`x^{(2)} = \underbrace{W_E[t] + W_{pos}}_{\text{embed}} + \sum_{l,h} \mathrm{head}^{l,h} + \sum_l \mathrm{mlp}^l,\qquad \ell_w = \sum_{\text{comp}} \mathrm{comp}\cdot W_U[:, w]`,
    detail: "The paper ignores LayerNorm for simplicity (its own trained models used it); leaving LayerNorm out of our model makes this decomposition (direct logit attribution) exact: every write is read by the unembedding without rescaling.",
    cite: { label: "Framework: model simplifications", href: `${FW}#model-simplifications` },
  },
];

/** Metro-map stations, bottom to top. */
export const STATIONS = [
  { id: "tokens", label: "tokens" },
  { id: "embed", label: "embed + position" },
  { id: "L0attn", label: "layer 0 attention", heads: ["L0H0", "L0H1"] },
  { id: "MLP0", label: "MLP 0" },
  { id: "L1attn", label: "layer 1 attention", heads: ["L1H0", "L1H1"] },
  { id: "MLP1", label: "MLP 1" },
  { id: "unembed", label: "unembed" },
];
