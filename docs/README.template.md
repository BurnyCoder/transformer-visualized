<!-- README.md is generated from docs/README.template.md by `uv run tfviz numbers` ({{key}} -> results/numbers.json). Edit the template, not README.md. -->
# transformer-visualized

**An animated, interactive look inside a tiny two-layer transformer, where every number on screen is real.**

**[Open the live visualization](https://burnycoder.github.io/transformer-visualized/)** · paper: [reports/paper.pdf](reports/paper.pdf) ·
models and data on [Hugging Face](https://huggingface.co/collections/BurnyCoder) · protocol: [preregistration](reports/preregistration.md) (git tag `prereg-v1`)

You type a short sentence, and the page shows step by step:
- how each word becomes a vector;
- how that vector travels up the *residual stream*;
- how attention heads read from it and write back into it;
- how the MLP looks words up;
- how the result becomes next-word probabilities;
- how generation repeats this one token at a time, reusing cached keys and values.

The design follows Anthropic's [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)
(Elhage, Nanda et al., 2021).

![The forward-pass view: metro-map residual stream, animated stage and explanation card](docs/media/forward.png)

## In plain words

- **The model.** A language model reads text one word at a time and guesses the next word. Ours is deliberately tiny: it
  knows 26 words ("the big cat sat on my rug ."), each word is a list of 32 numbers, and it has two layers, so every number
  inside it fits on screen.
- **Two ways to guess.** The model can learn two kinds of skill:
  - **Grammar:** after "the", an adjective or an animal comes next.
  - **Copying from context:** if "the big cat sat" appeared earlier and the text now says "the big cat", the next word is
    probably "sat". Transformers do this with a two-step trick called an **induction head**. A head in layer 0 notes "the
    word before me was X". A head in layer 1 then finds an earlier X and copies the word that came after it.
- **Three models to compare.** The page lets you switch between:
  - a model **trained** by gradient descent;
  - a model whose weights we **set by hand**, so that every part has one labelled job;
  - an **untrained** model with random weights.

## Key findings

1. **The trained model nearly matches a perfect reader of this data.**
   - Plain words: on positions where copying an earlier sentence pays, the 2-layer model realises {{main_G}} of the
     achievable gain (mean over {{main_n}} seeds; 1 = Bayes-optimal).
   - Detail: this is above a "grammar + copy the word that followed the last occurrence" oracle ({{G_ih_val}}). The
     no-repeat control gets G = {{ctrl_norep_G}}, so the gain is learned in-context copying, not memorised sentences.
2. **Induction-style attention emerges, but mostly not through the textbook wiring.**
   - Plain words: in {{main_n_isgram_ge}} of {{main_n_seeds}} seeds a layer-1 head looks at "the word after an
     earlier copy of the current word", which is what an induction head does. The classic circuit also needs a layer-0
     head that notes the previous word and passes it straight to that head's keys. Such a head appears in only
     {{main_n_prev_ge}} of {{main_n_seeds}} seeds. The hand-crafted model shows the textbook version exactly.
   - Detail: preregistered H1 (previous-token head *and* induction head), H4 (direct K-composition) and H5 (copying
     OV ≥ 0.7) are {{H1_status}}, {{H4_status}} and {{H5_status}}, while H2 (gain) and H3 (a layer-1 head is causally
     necessary) are {{H2_status}} and {{H3_status}}.
   - A control (preregistration addendum 1) trains the same architecture on the standard synthetic task, repeated
     random words, to check that our pipeline finds the textbook circuit when training should produce it.
3. **The MLPs do much of the work (exploratory).**
   - Removing layer-0 attention plus MLP0 from the layer-1 keys removes most induction attention.
   - Removing layer-0 attention alone does not.
   - This is consistent with K-composition routed through MLP0. Path patching would be the confirming test.
4. **Simple baselines are stronger than preregistered.**
   - A 1-layer model reaches G = {{base_1layer_G}}: a rigid grammar lets one-layer "skip-trigram" copying recover much
     of the gain.
   - A position-only predictor reaches G = {{posbigram_G}}, which is why the MLP-only baseline is not exactly 0.
5. **No model copies arbitrary token sequences.**
   - Copy accuracy on repeated random words is {{main_ood_rand_top1}} (main) and {{run_handcrafted_ood_rand}}
     (hand-crafted).
   - Copying stays gated by grammar.

## Results at a glance (test set, preregistered)

The **gain fraction G** is the share of the possible improvement from copying that a model realises on positions where
copying pays. 0 = what the grammar alone gives; 1 = what a perfect, Bayes-optimal reader of this data achieves.

| model | G (95% CI) | loss on copy positions (nats) | loss, all positions | seeds |
|---|---|---|---|---|
| Bayes-optimal reader (reference) | 1 | {{val_bayes_E}} (val) | {{val_bayes_A}} (val) | – |
| grammar + 1-word copying (IH oracle, reference) | {{G_ih_val}} (val) | {{val_ih_E}} (val) | {{val_ih_A}} (val) | – |
| **2-layer transformer (main)** | **{{main_G_ci}}** | {{main_loss_E}} | {{main_loss_A}} | {{main_n}} |
| attention-only 2-layer (ablation) | {{abl_attnonly_G_ci}} | {{abl_attnonly_loss_E}} | {{abl_attnonly_loss_A}} | {{abl_attnonly_n}} |
| 1-layer (baseline) | {{base_1layer_G_ci}} | {{base_1layer_loss_E}} | {{base_1layer_loss_A}} | {{base_1layer_n}} |
| MLP-only, attention switched off (baseline) | {{base_mlponly_G_ci}} | {{base_mlponly_loss_E}} | {{base_mlponly_loss_A}} | {{base_mlponly_n}} |
| trained without repeated sentences (control) | {{ctrl_norep_G_ci}} | {{ctrl_norep_loss_E}} | {{ctrl_norep_loss_A}} | {{ctrl_norep_n}} |
| hand-crafted weights | {{handcrafted_G}} | {{handcrafted_loss_E}} | {{handcrafted_loss_A}} | – |
| untrained (control) | {{random_G_ci}} | {{random_loss_E}} | {{random_loss_A}} | {{random_n}} |
| grammar only (bigram oracle, reference) | 0 | {{val_bigram_E}} (val) | {{val_bigram_A}} (val) | – |

How to read it: CIs over seeds are 95% t-intervals; the hand-crafted row uses a cluster bootstrap over test sequences. All
numbers are generated from `results/` by `uv run tfviz numbers`.

**Preregistered hypotheses** (thresholds frozen before training; decision rule over 5 seeds):

| | hypothesis | result | evidence |
|---|---|---|---|
| H1 | a previous-token head and an induction head emerge | **{{H1_status}}** | {{H1_summary}} |
| H2 | in-context gain G ≥ 0.7 × G_IH | **{{H2_status}}** | {{H2_summary}} |
| H3 | mean-ablating the induction head removes ≥ 50% of the gain | **{{H3_status}}** | {{H3_summary}} |
| H4 | the induction head reads the previous-token head through its keys (K-composition) | **{{H4_status}}** | {{H4_summary}} |
| H5 | the induction head's OV circuit copies | **{{H5_status}}** | {{H5_summary}} |
| H6a | two layers are needed | **{{H6a_status}}** | {{H6a_summary}} |
| H6b | attention is needed | **{{H6b_status}}** | {{H6b_summary}} |
| H7 | no induction without repeats in training | **{{H7_status}}** | {{H7_summary}} |

![Gain fraction G by model family](reports/paper/figures/gain_by_group.png)
![Training curves: the gain and the head scores rise together](reports/paper/figures/training_curves.png)
![Attention patterns on a repeated sentence: trained, hand-crafted, untrained](reports/paper/figures/attention_patterns.png)

## For experts

| | |
|---|---|
| **Architecture** | 2 layers × (2 heads, `d_head = 8` + ReLU MLP, `d_mlp = 64`); `d_model = 32`; `n_ctx = 24`; vocab 26; learned positions |
| **Simplifications** | No LayerNorm and all biases frozen at zero, as in the Framework paper. So $W_{QK}=W_Q^\top W_K$, $W_{OV}=W_O W_V$, direct logit attribution and path expansion are exact. |
| **Data** | An exact word-level bigram grammar. Each later sentence is, with $p=0.5$, a copy of an earlier one, after [Bietti et al. 2023](https://arxiv.org/abs/2306.00802). |
| **References** | Exact bigram oracle, closed-form Bayes-optimal predictor (checked against brute force), 1-token induction oracle |
| **Metric** | $G = (L_E[\text{bigram}] - L_E[\text{model}]) / (L_E[\text{bigram}] - L_E[\text{Bayes}])$ on mask E, which depends on the prefix only, so it cannot be gamed |
| **Training** | AdamW, lr {{pilot_lr}} (preregistered pilot, {{pilot_pos}} positions), 20k steps of fresh data, seeds 0–4 |
| **Library** | [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) 3.9.0 (`HookedTransformer`; 4.0 removed it) |
| **Analyses** | Full QK/OV circuits, OV-eigenvalue copying score, Q/K/V composition scores against a random baseline, zero/mean ablations, a K-composition wire cut, and a 36-term path expansion with frozen attention patterns and ReLU gates |

## What is new

The [state-of-the-art review](reports/state-of-the-art-review.md) assessed 21 visualizers on five axes:
1. residual stream as an additive channel;
2. per-head QK/OV;
3. real numbers;
4. autoregression with a KV cache;
5. composition between layers.

None covers all five; the best cover three ([Unfolded](https://github.com/isaacbitran/unfolded) and
[Zack Proser's essay](https://zackproser.com/blog/the-attention-head)). This project covers all five on one model, at a scale
where each full QK/OV circuit is a 26×26 matrix. It pairs a **trained** model with a **hand-crafted ground-truth** model of
identical shape, which we found in no reviewed tool. Every displayed tensor is verified against TransformerLens.

## Architecture

```mermaid
flowchart BT
    T["tokens: &lt;bos&gt; the big cat sat ."] --> E["W_E (word) + W_pos (position)"]
    E --> R0(("x₀ residual stream"))
    R0 --> H00["L0 head 0"] & H01["L0 head 1"]
    H00 --> A0(("+"))
    H01 --> A0
    R0 --> A0
    A0 --> M0["MLP 0"] --> A1(("+"))
    A0 --> A1
    A1 --> H10["L1 head 0"] & H11["L1 head 1"]
    H10 --> A2(("+"))
    H11 --> A2
    A1 --> A2
    A2 --> M1["MLP 1"] --> A3(("+"))
    A2 --> A3
    A3 --> U["W_U → logits → softmax → next word"]
    H00 -. "K-composition: writes 'previous word'\nread by L1 keys" .-> H10
```

## Features of the web app

- **Forward pass:** a 22-step animation. Each step has an explanation (intuition, equation, and the Framework section it
  illustrates). The metro-map residual stream shows heads and MLPs as stations that read from the trunk and add back.
- **Generation with a KV cache:** each new token computes one row of keys and values per head and reuses the rest. The page
  checks this against full recomputation.
- **Residual stream:** the exact sum of component writes, direct logit attribution, a logit lens, live ablations, and a
  K-composition wire cut.
- **Circuits:** full QK/OV circuits, OV eigenvalues and copying scores, composition scores against a random baseline, the
  K-composition circuit, and a path-expansion explorer.
- **Evidence:** reference predictors, results with confidence intervals, training curves, preregistered hypotheses.
- **Model switch and training replay:** hand-crafted / trained / untrained, plus 16 training checkpoints.
- **Glossary** of every term ([docs/glossary.md](docs/glossary.md)), a **"What you see"** caption for each step, a legend, and an explanation of every residual dimension of the hand-crafted model.
- **Guided tour:** 16 cards. The app works in light and dark mode and from phone to desktop widths.

More in [docs/ui-guide.md](docs/ui-guide.md).

## What happens when you run it

`uv run tfviz all` runs these phases in order. Each reads from and writes to `results/`, and each is cached, so it can be
resumed:

1. **env:** records versions and hardware.
2. **data:** seeded val/test/OOD splits; their SHA-256 hashes are verified against the preregistration.
3. **oracles:** bigram, Bayes-optimal and 1-token-induction references, and the evaluation masks.
4. **handcraft:** builds the hand-set model and tunes its 10 dials on validation data only.
5. **train:** the 46-run matrix on fresh synthetic data, 2 runs at a time on one GPU, with live metrics in
   `uv run tensorboard --logdir logs/tb`.
6. **evaluate:** for every model on val and test:
   - losses per mask and G with bootstrap CIs;
   - head scores, circuits, ablations, wire cuts and path terms.
7. **analyze:** group tables, and preregistered hypothesis decisions applied mechanically.
8. **figures:** every figure from the results files.
9. **numbers:** writes `results/numbers.json` and renders this README.
10. **export-web:** the web bundle and the float64 test fixtures.

Phases that run only when named:
- `uv run tfviz pilot`: once, before training.
- `uv run tfviz publish-hf`: uploads to Hugging Face.
- `uv run tfviz paper`: builds the PDF.

## Install and use

Requirements: [uv](https://docs.astral.sh/uv/), Node 22+ (web app), optionally an NVIDIA GPU. CPU also works: the model has
about 15k parameters.

```bash
git clone https://github.com/BurnyCoder/transformer-visualized && cd transformer-visualized
uv sync                      # Python 3.12 venv in .venv (CUDA torch wheels on Windows, CPU wheels on Linux)
uv run pytest                # unit tests
uv run tfviz all             # whole pipeline (resumable); `uv run tfviz pilot` first on a fresh clone
uv run tfviz paper           # reports/paper.pdf
cd web && npm ci && npm test && npm run dev   # web app at http://localhost:5173
```

Configuration lives in `.env` (copy `.env.example`): `TFVIZ_DEVICE`, `HF_TOKEN`, `HF_NAMESPACE`.

## Planned and executed runs

Preregistered run matrix: 46 trained runs, plus the hand-crafted model and 5 untrained controls. Full table:
[reports/planned-runs.md](reports/planned-runs.md). Experiment log: [reports/experiments/experiments.md](reports/experiments/experiments.md).

| group | what | seeds |
|---|---|---|
| main | 2-layer attention + MLP (the UI shows seed 0, fixed in advance) | 5 |
| baselines | 1-layer; MLP-only (attention output frozen at zero) | 5 each |
| ablation | attention-only 2-layer; per-head zero/mean ablations; K-composition wire cut; path terms | 5 |
| controls | trained without repeated sentences; untrained random init | 5 each |
| sensitivity | lr ×1/3 and ×3, d_model 16 and 64, shortformer positions, p_rep 0.25 and 0.75 | 3 each |

## Repository layout

| path | contents |
|---|---|
| `src/tfviz/` | Python package |
| `src/tfviz/grammar.py`, `data.py`, `oracles.py`, `metrics.py` | data, reference predictors, statistics |
| `src/tfviz/model.py`, `handcrafted.py`, `train.py`, `runner.py` | models, training, orchestration |
| `src/tfviz/circuits.py`, `ablations.py`, `evaluate.py`, `analyze.py` | analyses and hypothesis decisions |
| `src/tfviz/figures.py`, `numbers.py`, `export_web.py`, `hf.py`, `cli.py` | outputs, publishing, CLI |
| `tests/` | pytest suite |
| `web/` | Svelte 5 web app (`web/src/lib/model/` is the TypeScript transformer) with vitest and Playwright tests |
| `results/` | raw results: data hashes, oracle values, per-run metrics and evaluations, `numbers.json` |
| `reports/` | literature and SoTA reviews, preregistration, planned runs, plan, progress, experiments, reviews, paper |
| `docs/` | [model math](docs/model-math.md), [web app guide](docs/ui-guide.md), this README's template |

## Technologies

Python 3.12, uv, PyTorch 2.14 (CUDA 13.0), TransformerLens 3.9.0, NumPy, SciPy, safetensors, TensorBoard, Matplotlib,
Typst; Svelte 5, Vite 8, TypeScript 6, D3 (scales), KaTeX, Vitest, Playwright; GitHub Actions and Pages; Hugging Face Hub.

## To do

- [x] Literature and state-of-the-art reviews, preregistration (`prereg-v1`)
- [x] Data, oracles, models, hand-crafted model, training, analyses (tests)
- [x] Web app with verified TypeScript forward pass, KV cache, circuits, tour; GitHub Pages
- [x] Pilot and the main seed-0 run
- [ ] Remaining runs (seeds 1–4, baselines, controls, ablations, sensitivity), reviews, final paper
- Ideas after that:
  - a larger hand-crafted variant without code leakage (d_model 40);
  - a controlled user study of the explainer;
  - clamping experiments during training (Singh et al. 2024).

## License

MIT for code.
