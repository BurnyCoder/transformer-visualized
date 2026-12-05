# Web app guide

The page has a header (model switch, training-step slider, guided tour), a sentence bar, and four tabs. Every view is computed
live in the browser by `web/src/lib/model/forward.ts`. That forward pass is a TypeScript re-implementation of the
TransformerLens model, and it is checked against PyTorch float64 caches by `web/tests/unit/forward.test.ts`.

## Header

- **Model**
  - *Hand-crafted:* every weight is set by hand, so each residual subspace has a name and each head has one job. The strips
    show subspace boundaries as thin marks.
  - *Trained (seed 0):* learned by gradient descent. Seed 0 was fixed in advance in the preregistration.
  - *Untrained:* random initial weights, as a control.
- **Training step** (trained model only): loads one of 16 saved checkpoints into every view. Use it to watch the
  previous-token and induction heads form.
- **Guided tour:** 16 cards that set up the page and explain one idea each.

## Sentence bar

- **Example:** preset sentences.
  - *repeated sentence:* induction matters.
  - *fresh sentences:* grammar only.
  - *same start, new ending:* a false-positive copy.
  - *random words repeated:* out of distribution.
- **Sentence box:** type words from the vocabulary (24 words and the full stop; with the start token, 26 tokens). Unknown words are reported.
- **Append:** add a word. Words the grammar allows next come first.
- **Generate next token / Fill to 24:** the model writes. It uses greedy decoding at temperature 0, otherwise it samples.
  Each new token is computed with a KV cache (see below).

## Forward pass tab

- **Metro map (left).**
  - The thick trunk is the residual stream.
  - Head and MLP stations branch off, read, and add their output back at a "+".
  - The dashed line marks the textbook K-composition route (layer-0 head 0 → layer-1 head 0 keys). It holds by
    construction in the hand-crafted model; the trained models mostly do not use it (H4 falsified).
  - Click a station to jump to its first step.
- **Player.** Use ⏮ ◀ ▶ ▶▶, or the keys Space, ← and →. N generates a token.
- **Stage.** It shows the current step for the **focused position**: click any word chip to follow that position.

| steps | what you see |
|---|---|
| 1–3 | token ids, the embedding lookup, adding the position |
| 4–8 | layer-0 attention: q/k/v, scores with the causal mask, softmax with attention arcs, values moving, heads adding their writes |
| 9–11 | MLP 0: pre-activations, the ReLU gate, writing back |
| 12–19 | the same for layer 1 |
| 20–22 | logits; probabilities against the bigram and Bayes-optimal "ideal reader"; the final stream as an exact sum, with direct logit attribution |

- **Explanation card.** Plain-language intuition, the exact equation, and a link to the matching section of
  *A Mathematical Framework for Transformer Circuits*.
- **KV cache panel.**
  - Shows each head's K and V tables, one row per position.
  - After a generation step it shows that one row was computed and the rest reused.
  - It also shows the largest difference from a full recomputation of the sequence (about 1e-16).

- **How to read the pictures** (legend, above the stage): colours for numbers and for attention, masked cells,
  `cat·3` labels, `<bos>`, and component names.
- **What the 32 numbers mean** (below the explanation, and at the top of the Residual tab).
  - *Hand-crafted model:* every group of dimensions with what it holds, who writes and reads it, and why it exists, plus
    how each weight block is built. For example, dim 30 is always 1 because the model has no bias terms and a constant
    dimension plays their role (MLP thresholds, the attention-sink score, per-word logit offsets). Dim 31 flags `<bos>`
    so heads can rest there.
  - *Trained and untrained models:* why single dimensions have no fixed meaning (no privileged basis), and which tools
    to use instead.
  - The texts come from `src/tfviz/handcrafted_meta.py`.

## Residual stream tab

- **The stream as a sum.** One strip per component at the focused position. Untick a component to ablate it
  (mean or zero ablation).
- **Direct logit attribution.** Each component's push on a chosen word's logit. The bars sum exactly to the logit.
- **Logit lens.** The top predictions read from the stream after each block.
- **Cut the K-composition wire.** Removes one layer-0 head's write from one layer-1 head's key input only.

## Circuits tab

- **Head selector.**
- **QK circuit.** The full token×token circuit and the positional circuit. A previous-token head shows a stripe just below
  the diagonal.
- **OV circuit.** The full token×token circuit, its eigenvalues in the complex plane, and the copying score.
- **Composition scores** (Q/K/V, layer 0 → layer 1) against a random baseline, and the **K-composition circuit**. A diagonal
  means "attend where the previous word equals the current word".
- **Path expansion.** The logits at the focused position split into 36 exactly additive paths, with attention patterns and
  ReLU gates frozen. Tick and untick paths to see what each set predicts.

## Evidence tab

- Reference predictors on validation data.
- Each model's test numbers with 95% CIs.
- Training curves.
- Preregistered hypotheses and per-group tables. These come from `results/summary/evidence.json`.

## Glossary tab

Every term used on the page, in plain words and precisely, with links to primary sources. It can be filtered. The
same entries are in [glossary.md](glossary.md); both come from `src/tfviz/glossary.py`.

Each forward-pass step also has a **"What you see"** caption above the stage that describes its picture. Every control
(temperature, ablation modes, training-step slider, path orders) has an inline explanation or a tooltip.

## Building

```bash
uv run tfviz export-web        # writes web/src/data/bundle.json and web/tests/fixtures/*.json
cd web && npm ci
npm test                       # forward pass vs PyTorch, KV cache, circuits, Bayes oracle
npm run dev                    # http://localhost:5173
npm run build                  # dist/ for GitHub Pages
npm run build:single           # dist-single/index.html, one self-contained file
npx playwright install chromium && npm run e2e
```
