# transformer-visualized

**An animated, interactive look inside a tiny two-layer transformer, where every number on screen is real.** You type a
short sentence, and the page shows step by step:
- how each word becomes a vector;
- how that vector travels up the *residual stream*;
- how attention heads read from it and write back into it;
- how the MLP looks words up;
- how the result becomes next-word probabilities;
- how generation repeats this one token at a time, reusing cached keys and values.

The design follows Anthropic's
[A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)
(Elhage, Nanda et al., 2021): residual stream as a communication channel, QK and OV circuits, composition between layers,
and induction heads.

> **Status (2026-12-02): preregistered, pre-results.** Code for data, oracles, models, training, analysis and evaluation is
> implemented and tested. The protocol is frozen in [reports/preregistration.md](reports/preregistration.md) at tag
> `prereg-v1`. No trained-model results exist yet. The web app is being built next. Progress:
> [reports/progress.md](reports/progress.md).

## In plain words

- **The model.** A language model reads text one word at a time and guesses the next word. Ours is deliberately tiny: it
  knows 26 words ("the big cat sat on my rug ."), each word is a list of 32 numbers, and it has only two layers. Every number
  inside it fits on screen.
- **Two ways to guess.** The model can learn two kinds of skill:
  - **Grammar:** after "the", an adjective or an animal comes next.
  - **Copying from context:** if "the red fox ran" appeared earlier and the text now says "the red fox", the next word is
    probably "ran". Transformers do this with a two-step trick called an **induction head**. One head in layer 0 notes "the
    word before me was X". A head in layer 1 then searches for an earlier X and copies the word that came after it.
- **Two models to compare.** The page lets you switch between:
  - a model **trained** by gradient descent;
  - a model whose weights we **set by hand** so that every part has one clear, labelled job;
  - an **untrained** model with random weights, for comparison.

## For experts

| | |
|---|---|
| **Architecture** | 2 layers × (2 attention heads, `d_head = 8` + ReLU MLP, `d_mlp = 64`); `d_model = 32`; `n_ctx = 24`; vocab 26; learned positional embeddings |
| **Simplifications** | No LayerNorm, all biases zero and frozen (the Framework paper's simplifications). So $W_{QK}=W_Q^\top W_K$, $W_{OV}=W_O W_V$, direct logit attribution and path expansion are exact. |
| **Data** | An exact word-level bigram grammar. Each later sentence is, with $p=0.5$, a copy of an earlier one (in-context repeats), after [Bietti et al. 2023](https://arxiv.org/abs/2306.00802). |
| **References** | Exact bigram oracle, closed-form Bayes-optimal predictor (checked against brute force), and a 1-token induction oracle |
| **Primary metric** | $G = (L_E[\text{bigram}] - L_E[\text{model}]) / (L_E[\text{bigram}] - L_E[\text{Bayes}])$ on positions where copying pays (mask E, chosen from the prefix only) |
| **Library** | [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) 3.9.0 (`HookedTransformer`; 4.0 removed it) |
| **Analyses** | Full QK/OV circuits, OV-eigenvalue copying score, Q/K/V composition scores against a random baseline, zero/mean ablations, a K-composition "wire cut", and a 36-term path expansion with frozen attention patterns and ReLU gates |

## What is new

The [state-of-the-art review](reports/state-of-the-art-review.md) assessed 21 visualizers on five axes:
1. residual stream as an additive channel;
2. per-head QK/OV circuits;
3. real numbers;
4. autoregression with a KV cache;
5. composition between layers.

None covers all five; the best cover three ([Unfolded](https://github.com/isaacbitran/unfolded) and
[Zack Proser's essay](https://zackproser.com/blog/the-attention-head)). This project aims at all five on one model, at a scale
where each full QK/OV circuit is a 26×26 matrix that fits on screen. It also pairs a **trained** model with a
**hand-crafted ground-truth** model of identical shape. We found no reviewed tool that does this.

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

## What happens when you run it

`uv run tfviz all` runs these phases in order. Each reads from and writes to `results/`, and each is cached, so it can be
resumed:

1. **env:** records versions and hardware.
2. **data:** builds the seeded val/test/OOD splits and verifies their SHA-256 hashes against the preregistration.
3. **oracles:** computes the bigram, Bayes-optimal and 1-token-induction references and the evaluation masks.
4. **handcraft:** builds the hand-set model and tunes its 10 dials on validation data only.
5. **train:** trains the run matrix on fresh synthetic data, several runs in parallel on one GPU, with live metrics in
   TensorBoard (`uv run tensorboard --logdir logs/tb`).
6. **evaluate:** computes, for every model on val and test:
   - losses per mask, G with bootstrap CIs, and head scores;
   - circuits, ablations, K-wire cuts and path terms.

`uv run tfviz pilot` runs once before `train`. It applies the preregistered pilot rule, which picks the learning rate and
positional type on validation data only.

## Planned experiments

The preregistered run matrix has 46 trained runs, plus the hand-crafted model and 5 untrained controls. Full table:
[reports/planned-runs.md](reports/planned-runs.md).

| group | what | seeds |
|---|---|---|
| main | 2-layer attention + MLP (the model shown in the UI is seed 0, fixed in advance) | 5 |
| baselines | 1-layer model; MLP-only (attention output frozen at zero) | 5 each |
| ablation | attention-only 2-layer; per-head zero/mean ablations; K-composition wire cut; path terms | 5 |
| controls | trained without repeated sentences; untrained random init | 5 each |
| sensitivity | lr ×1/3 and ×3, d_model 16 and 64, other positional type, p_rep 0.25 and 0.75 | 3 each |

Confirmatory hypotheses, each with a falsification threshold, are listed in the
[preregistration](reports/preregistration.md#5-confirmatory-hypotheses-main-runs-seeds-04-evaluated-on-test):

| | hypothesis |
|---|---|
| H1 | Emergence of a previous-token head and an induction head |
| H2 | In-context gain: G ≥ 0.7 × G_IH |
| H3 | Causal necessity of the induction head |
| H4 | K-composition |
| H5 | Copying OV circuit |
| H6a / H6b | Two layers and attention are needed |
| H7 | No induction without repeats in training |

## Install and use

Requirements: [uv](https://docs.astral.sh/uv/), Node 22+ (for the web app), and optionally an NVIDIA GPU. CPU works too: the
model has about 15k parameters.

```bash
git clone https://github.com/BurnyCoder/transformer-visualized
cd transformer-visualized
uv sync                      # Python 3.12 venv in .venv (torch CUDA wheels on Windows, CPU wheels on Linux)
uv run pytest                # unit tests (grammar, data, oracles, model, hand-crafted model, circuits, training)
uv run tfviz data            # build and verify the data splits
uv run tfviz oracles         # reference predictors on val
uv run tfviz pilot           # preregistered pilot (once)
uv run tfviz all             # everything else, resumable
```

Configuration lives in `.env` (copy `.env.example`): `TFVIZ_DEVICE` (`auto`/`cuda`/`cpu`), and `HF_TOKEN` / `HF_NAMESPACE`
for uploading models.

## Repository layout

| path | contents |
|---|---|
| `src/tfviz/` | Python package |
| `src/tfviz/grammar.py`, `data.py` | toy grammar; sequence generator and splits |
| `src/tfviz/oracles.py`, `metrics.py` | reference predictors and masks; bootstrap statistics and head scores |
| `src/tfviz/model.py`, `handcrafted.py`, `train.py` | TL model builder; hand-set weights; training loop |
| `src/tfviz/circuits.py`, `ablations.py`, `evaluate.py` | QK/OV, composition and path expansion; interventions; per-run evaluation |
| `src/tfviz/runner.py`, `phases_models.py`, `pipeline.py`, `cli.py` | orchestration and the `tfviz` CLI |
| `tests/` | pytest suite |
| `web/` | Svelte web app (in progress) |
| `results/` | raw results: data splits and hashes, oracle values, per-run metrics and evaluations |
| `reports/` | literature and SoTA reviews, preregistration, planned runs, plan, progress, experiments, reviews, paper |
| `docs/` | [model math](docs/model-math.md): forward pass, circuits, Bayes oracle derivation, hand-crafted construction |

## Technologies

Python 3.12, uv, PyTorch 2.14 (CUDA 13.0), TransformerLens 3.9.0, NumPy, SciPy, safetensors, TensorBoard, Typst (paper);
planned for the web app: Svelte 5, Vite, TypeScript, D3, KaTeX, Vitest, Playwright, GitHub Pages.

## To do

- [x] Literature review and state-of-the-art review
- [x] Grammar, data, exact oracles, masks (tests)
- [x] Model core, hand-crafted model, training, circuits, ablations, evaluation (tests)
- [x] Preregistration (tag `prereg-v1`)
- [ ] Web app: TS forward pass checked against PyTorch, KV cache, Forward / Residual / Circuits / Evidence tabs, guided tour
- [ ] Pilot, then main seed 0, seeds 1–4, baselines, controls, ablations, sensitivity
- [ ] Figures, paper (`reports/paper.pdf`), Hugging Face collection, GitHub Pages deployment

## License

MIT for code.
