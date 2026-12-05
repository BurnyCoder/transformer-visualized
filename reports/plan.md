> This is the approved project plan (2026-12-02), kept up to date as the project progresses. Status and progress are in
> [progress.md](progress.md); the preregistered protocol (which takes precedence over this plan where they differ) is in
> [preregistration.md](preregistration.md).
>
> **Updates since approval**
> - TransformerLens 3.9.0 + torch 2.14.1+cu130 (CUDA 13.0 wheels; driver supports CUDA 13.4) work on the RTX 5070.
> - Steady-state speed: 9 ms/step on the GPU vs 20 ms/step on 8 CPU threads, so training uses the GPU with several runs in
>   parallel (the tiny model leaves the GPU mostly idle).
> - The OOD random-repeat probe samples words without replacement (see experiments/learnings.md).
> - Hypothesis H6 is split into H6a (two layers needed) and H6b (attention needed).
> - The literature review added an exploratory learning-order prediction (copy -> match -> previous-token alignment).

# Plan: "transformer-visualized": an interactive, animated 2-layer transformer explainer

## 1. Context
**What the user asked for:** an animated, interactive, colourful and explained visualization of data flowing step by step through a
**two-layer transformer** (attention + MLP). It should show:
- how the input x is transformed in the forward pass;
- how it changes over autoregressive steps;
- how the residual stream is read from and written to;
- how attention, the MLP and the unembedding fit together.

It is inspired by Elhage, Nanda et al. 2021, *A Mathematical Framework for Transformer Circuits*
(https://transformer-circuits.pub/2021/framework/index.html). The project folder is empty and is not yet a git repo.

**User decisions:**
- **Full research pipeline** per global CLAUDE.md:
  - literature review, then a preregistration pushed before any results;
  - run matrix; seeds, baselines, controls, ablations and sensitivity runs;
  - reports/experiments, reviews, paper.pdf;
  - Hugging Face collection, public GitHub repo with feature-branch PRs (merged by me), GitHub Pages.
- **Both a trained and a hand-crafted model** with the same shapes, switchable in the UI, plus an untrained random-init control.
- **Tiny word grammar** tokens.
- **Workbench + guided tour** layout.

**The gap this fills:** I surveyed Transformer Explainer, bbycroft LLM-viz, Unfolded, CircuitsVis, BertViz, HeadVis, PatchLens and AnimatedLLM. None of them shows all of the following with real numbers at a legible scale:
1. the residual stream as an additive communication channel;
2. per-head QK/OV circuits;
3. composition across two layers (previous-token head → induction head);
4. autoregressive generation with a KV cache.

In Transformer Explainer's 90-participant user study, the MLP, "the only objective without dedicated interactive elements", showed comparatively lower quiz accuracy and self-rated understanding ([Cho et al., CHI 2026, §9.4.3](https://arxiv.org/abs/2408.04619)), so the MLP gets a real, interactive job here.

**Environment:** uv 0.13.6, Node 24, gh (BurnyCoder), hf CLI 1.30, ffmpeg, typst, pandoc, RTX 5070 Laptop (8 GB, Blackwell, so torch needs cu128 or newer).

## 2. Core technical decisions
- **Library:** TransformerLens **pinned to 3.9.0**, the last release with `HookedTransformer` (4.0 removed it). Python 3.12 via uv, torch from the cu128 index on Windows (CPU index in CI).
  - TL hook names (`blocks.{l}.attn.hook_pattern`, …) are the shared vocabulary of the Python side, the TS side, the UI labels and the explanations.
  - Fallback if install conflicts: an ~80-line PyTorch model built on TL's `HookPoint`.
- **Architecture (identical for trained, hand-crafted and random):**
  - n_layers=2, d_model=32, n_heads=2, d_head=8, d_mlp=64, ReLU.
  - **No LayerNorm, biases frozen at 0.** These are the Framework paper's simplifications, so W_QK = W_QᵀW_K, W_OV = W_OW_V, direct logit attribution and path expansion are all exact.
  - Learned standard positional embeddings, n_ctx=24, d_vocab=26.
- **Grammar.** 24 words + "." + BOS, and every class has exactly one grammatical role, so the bigram oracle is exact:

  | class | words | next class |
  |---|---|---|
  | BOS / "." | — | DET_S (1.0) |
  | DET_S | the, a | ADJ 0.4 / ANIMAL 0.6 |
  | ADJ | big, small, happy | ANIMAL |
  | ANIMAL | cat, dog, fox, pig, hen | VERB |
  | VERB | sat, ran, hid, slept | "." 0.4 / PREP 0.6 |
  | PREP | on, under, near | DET_O |
  | DET_O | my, your | PLACE |
  | PLACE | bed, box, rug, log, mat | "." |

  - Words are uniform within each class.
  - Sentences are 4–8 tokens (mean 6.2), so about 3.4 sentences fit in a sequence.
- **Generative process.** Start from `[BOS]`. Every sentence after the first is, with p_rep = 0.5, an exact copy of a uniformly chosen earlier sentence; otherwise it is freshly sampled. Truncate at 24 tokens. Sampling is vectorised over the table of 4,960 possible sentences.
  - Grounding: Bietti et al. 2023 (bigram statistics + in-context triggers), Edelman et al. 2024 (tiny 2-layer models, d=16), Zucchet et al. 2025 (repetition speeds emergence).
- **Exact reference predictors:**
  - uniform (ln 25);
  - bigram oracle;
  - **Bayes-optimal** closed form: the posterior over "fresh" vs "copy of sentence j" given the current partial sentence, at O(K·L) cost, checked by brute-force enumeration in pytest;
  - an "IH oracle" (bigram + 1-token induction, with λ per class fitted on val).
  - The Bayes oracle is ported to TS so the UI shows an "ideal reader" next to the model.
- **Metrics.** All masks are prefix-measurable, so they can't be gamed (Gibbs' inequality):
  - **E** (primary): π_t ≥ 0.9 and H_t > 0, i.e. positions where copying should pay.
  - **F**: K_t ≥ 1, π_t ≤ 0.1, H_t > 0, i.e. positions where copying would be a false positive.
  - **S1**: first-sentence positions with H_t > 0.
  - **A**: all positions.
  - Primary statistic: **G = (L_E,bigram − L_E,model) / (L_E,bigram − L_E,Bayes)**.
  - Confidence intervals: cluster bootstrap over sequences (B = 10k) and t-intervals across seeds.
  - Also reported: prev-token score; an in-distribution induction score IS_gram (attention mass on positions just after earlier copies of the current token); the classic repeated-random-token induction score (secondary, out of distribution); OV copying score Σλ/Σ|λ|; Q/K/V composition scores with an empirical random baseline and z-scores (descriptive only, since they are weak and scale-dependent at d=32).
- **Splits.** val and test come from distinct SeedSequence children. Their files and SHA-256 hashes go in the preregistration, and test is touched once, at final evaluation. OOD sets: repeated random words, and copies of shuffled sentences. Seed 0 is preregistered as the model shown in the UI, to prevent cherry-picking.

## 3. Hand-crafted model (d_model=32 fully used; every subspace named and coloured in the UI)

| dims | content | written by | read by |
|---|---|---|---|
| 0–5 | word "barcode": 6-bit ±1 even parity (BOS = 0) | W_E | L0H0 V, L1H0 Q/V, MLP0 |
| 6–9 | position (cos, sin) at ω₁=π/12 and ω₂=47π/60 | W_pos | L0H0 Q/K |
| 10–15 | previous-word barcode | L0H0 (previous-token head) | L1H0 K (**K-composition**) |
| 16–21 | copied-word barcode | L1H0 (induction head; BOS is the sink when nothing matches) | W_U |
| 22–29 | next-class scores ("grammar book") | MLP0 (one ReLU detector neuron per word) | W_U |
| 30 / 31 | constant 1 / is-BOS (= 5) | W_E | thresholds, sink, W_U bias |

- **Resting heads.** L0H1 and L1H1 attend to BOS and have zero OV, which shows attention sinks honestly. MLP1 is zero.
- **Unembedding.** Logits = log P_grammar + α_class·(copy match). This is exactly the Bayes mixture when α_c = log(1 + π/((1−π)P_g(c))).
- **Tuning.** 10 scalar "dials" (λ, σ and 8 values of α) are tuned on val only.
- **Known limitations, documented:**
  - leakage of about 0.03 nats from 6-dimensional codes (an 8-word branch set needs 8 orthogonal codes);
  - the opening word of the first sentence can't be copied after ".".
- **Tests:**
  - prev-attention ≥ 0.95 at every position (designed for 0.975);
  - a unique match gets ≥ 0.9 attention;
  - the no-match sink gets ≥ 0.8;
  - S1 loss is within 0.05 nats of the bigram oracle.

## 4. Repo layout and pipeline (package `tfviz`)
```
pyproject.toml   uv; py3.12; transformer-lens==3.9.0; torch (cu128 index, platform marker); safetensors, huggingface_hub,
                 matplotlib, tensorboard, typst (py), pytest
src/tfviz/
  cli.py         `uv run tfviz all|<phase> [--force]`: one wrapper that calls the named phases in order:
                 env → data → oracles → handcraft → train → evaluate → analyze → figures → export-web → numbers → paper
                 (`pilot`, `publish-hf` run only when asked)
  phases.py      phase registry + content-hash caching (results/.phases/), so runs are idempotent and resumable
  config.py      ArchCfg / DataCfg / TrainCfg / RunSpec dataclasses, RUN_MATRIX, spec_hash
  grammar.py     vocab, classes, transitions, barcodes, sentence table
  data.py        sample_batch (tokens + latent labels), build/load splits with hash verification, OOD sets
  oracles.py     bigram, bayes (closed form) + bayes_bruteforce, IH oracle + λ fit, masks E/F/S1/A
  model.py       HookedTransformerConfig builder, freeze_biases, baseline variants (1L, attn-only, MLP-only)
  handcrafted.py Layout, Knobs, build_handcrafted, tune_knobs(val), verify_handcrafted
  train.py       AdamW + warmup + clip; ~40 log-spaced checkpoints; JSONL metrics (source of truth) + TensorBoard
  metrics.py     ce_by_mask, G, cluster bootstrap, prev-token / IS_gram / IS_rand scores
  circuits.py    full QK (4-way tok/pos decomposition), full OV, OV eigenvalues via the 8×8 product, copying score,
                 composition scores (cross-checked against TL all_composition_scores) + random baseline,
                 K-composition circuit, path expansion (frozen patterns + frozen ReLU gates; exact; labelled "ours")
  ablations.py   zero/mean ablation, K-composition "cut the wire" (remove L0H0 output from L1H0 key input only)
  evaluate.py / analyze.py   per-run eval.json; aggregate; evaluate hypotheses from preregistration.yaml
  export_web.py  web bundle (JSON, float32 base64 tensors) + float64 run_with_cache fixtures for vitest
  figures.py, numbers.py (numbers.json; README rendered from docs/README.template.md), paper.py, hf.py, logging_setup.py
tests/           grammar, data, oracles (closed form == brute force), model, handcrafted, circuits (path terms sum to
                 logits; eigenvalue identity; TL cross-check), export schema, numbers/README freshness
web/             Svelte app (§5) with unit tests, e2e tests and fixtures
results/         data/ (+manifest hashes), oracles/, runs/<id>/{config,metrics.jsonl,eval.json}, summary/, hypotheses.json, numbers.json
reports/         literature-review.md, state-of-the-art-review.md, preregistration.md + .yaml, planned-runs.md, plan.md,
                 progress.md, experiments/ (experiments.md, learnings.md, one subfolder per experiment), reviews/,
                 paper/main.typ (reads results/numbers.json via json()), paper.pdf, summary.md
docs/            design.md, model-math.md, ui-guide.md, README.template.md, media/ (screenshots, GIF)
logs/            timestamped pipeline logs, TensorBoard (gitignored)
.github/workflows/  ci.yml (pytest on CPU, svelte-check, vitest, build, README freshness), pages.yml (deploy-pages@v5)
```
- **Bundle schema** `tfviz-bundle/1`:
  - vocab and classes, grammar, arch;
  - per model: weights with TL names, checkpoints with val metrics, subspaces (hand-crafted only), head roles, mean activations for ablation, precomputed eigenvalues / copying / composition / scores / metrics with CIs;
  - examples;
  - evidence: curves, ablations, baselines, sensitivity, hypothesis statuses.
- **Code style:** thorough per-line comments with local and global context, and source URLs in comments (TL source, Framework paper sections, ARENA), per CLAUDE.md.

## 5. Web app (Svelte 5 + Vite 8 + TS 6, D3 scales only, KaTeX pre-rendered at build time)
- **Design idea, "metro map":**
  - The residual stream is one thick trunk line. Each head and MLP is a station that branches off (read) and rejoins at ⊕ (write by addition), echoing the paper's architecture diagram.
  - Fixed colours per component: embed/pos graphite, L0H0 red, L0H1 amber, MLP0 green, L1H0 blue, L1H1 violet, MLP1 teal.
  - QK uses magenta and OV gold, as in the paper.
  - Values use a colour-blind-safe diverging scale, chosen and validated with the dataviz skill.
  - Figtree font, light and dark themes, `prefers-reduced-motion` respected.
- **Header:**
  - model toggle (Hand-crafted / Trained seed 0 / Untrained);
  - training-checkpoint slider: a time-lapse of the induction head forming;
  - word-chip sentence composer with presets ("repeat → induction", "fresh → grammar", "false-positive copy");
  - tour button;
  - hash tabs `#forward #residual #circuits #evidence`.
- **Forward tab:** a big stage (canvas for value strips and heatmaps, SVG for arcs), the metro map, play/step/back/speed controls (keys Space / ← → / N), and an explanation card (intuition + KaTeX math + paper section citation). The 22 steps:
  1. words → ids
  2. embed (W_E row lifts)
  3. add position → x₀
  4. L0 heads read q/k/v
  5. scores ÷√8 with causal mask
  6. softmax + arcs
  7. weighted values move along the arcs → z → ×W_O
  8. write: heads add to the trunk (independent and additive)
  9. MLP0 pre-activations
  10. MLP0 ReLU clip
  11. MLP0 writes
  12–19. layer 1 the same way, plus a dashed **K-composition wire** L0H0→L1H0 keys, the induction stripe, the BOS sink, the "copied word" band, and a "cut the wire" toggle
  20. unembed → logit bars
  21. probabilities + loss: model vs Bayes "ideal reader" vs bigram
  22. "it's all a sum": stacked contributions
- **Generate mode (autoregressive):**
  - sample (greedy, or seeded temperature) and append the token;
  - earlier columns lock and dim, since the causal mask means they never change;
  - only the new column is computed;
  - the per-head K/V cache tables gain a row;
  - a counter shows "1 computed / t reused";
  - a "recompute all" toggle gives identical numbers (asserted in vitest).
- **Residual tab:**
  - per-position component stack: embed, pos, 4 heads, 2 MLPs (exact sum);
  - direct logit attribution;
  - logit lens at 5 points;
  - live head and MLP ablation toggles.
- **Circuits tab (Framework paper):**
  - full QK heatmaps (token and position parts);
  - full OV heatmaps with an eigenvalue complex-plane plot and copying score;
  - Q/K/V composition matrix against a random-baseline band;
  - K-composition circuit (should show a diagonal);
  - path-expansion explorer: toggle direct / single-head / virtual-head / MLP terms and watch the logits change.
- **Evidence tab:**
  - loss and G curves with the phase change;
  - prev-token vs IS_gram over training;
  - per-mask losses against the oracles;
  - ablation and baseline tables with 95% CIs;
  - hypotheses table (supported / falsified / inconclusive), all read from the bundle.
- **Guided tour:** 16 cards that target `data-tour-id` elements and drive the player.
- **TS model library (`web/src/lib/model/`):**
  - `tensor.ts`, `forward.ts` (cache keyed by TL hook names), `kvcache.ts`, `ablate.ts`, `circuits.ts`, `paths.ts`, `decode.ts`;
  - plus `data/oracle.ts` and `sampler.ts` (seeded PRNG).
- **Performance:** tensors held in `$state.raw`; the cache computed with `$derived`; one `Tween` progress value drives canvas interpolation (no per-cell stores).
- **Builds:**
  - normal → GitHub Pages;
  - `vite-plugin-singlefile` → a single HTML file published as a private claude.ai artifact (target under 3 MB).

## 6. Research protocol
- **Preregistration before any results.** `reports/preregistration.md` plus a machine-readable `.yaml`. It is pushed and tagged `prereg-v1` before any training. It includes a **preregistered pilot rule**:
  - pilot seeds 100–102 on val only pick lr ∈ {3e-4, 1e-3, 3e-3} and positional type (standard, falling back to shortformer) by a fixed criterion;
  - the pilot is disclosed;
  - confirmatory runs use seeds 0–4.
- **Hypotheses.** Each is decided per seed: supported if ≥ 4/5 seeds pass, falsified if ≤ 2/5, inconclusive at 3/5.
  - **H1 emergence:** some L0 head has prev-token score ≥ 0.4, and some L1 head has IS_gram ≥ 0.4.
  - **H2 in-context gain:** mean G ≥ 0.7·G_IH and every seed's CI lower bound > 0. Falsified if < 0.3·G_IH. G_IH is computed from data alone and frozen in the preregistration.
  - **H3 causal necessity:** mean-ablating the val-selected induction head removes ≥ 50% of the E-gain (per seed; values < 0.2 are reported as strong falsification).
  - **H4 K-composition:** (a) prev→induction is the largest K-composition pair; (b) cutting that wire lowers IS_gram by ≥ 50%.
  - **H5 copying:** the induction head's OV copying score is ≥ 0.7 (per seed; values < 0.4 are reported as strong falsification).
  - **H6 architecture:** H6a, mean G for 1-layer ≤ 0.5 × mean G for 2-layer with separated t-intervals (falsified if > 0.8×); H6b, |mean G| for MLP-only ≤ 0.05 (falsified if > 0.15). The frozen rules are in `preregistration.md` §5.
  - **H7 data control:** trained with p_rep = 0, max IS_gram ≤ 0.2 and G ≤ 0.1.
  - **Exploratory:** prev-token score emerges before induction; G for attention-only vs the full model; trained vs hand-crafted; shortformer timing; false-positive (F) penalty.
- **Run matrix** (46 preregistered trained runs at ~2–4 min each on GPU, ≈2–3 h; later also 16 addendum-1 runs and 9 pilot runs; written out in `reports/planned-runs.md` and the README):

  | group | runs | seeds |
  |---|---|---|
  | R0, no training | hand-crafted (+ dials ±25%), untrained ×5, oracles | – |
  | R1 main | 2L attention+MLP | 0 |
  | R2 main | seeds 1–4 | 4 |
  | baselines | 1-layer; MLP-only (W_O frozen at 0) | 5 each |
  | ablations | attention-only 2L (trained); per-head zero/mean ablation; K-wire cut; term importance (inference) | 5 |
  | control | p_rep = 0 data | 5 |
  | sensitivity | lr ×1/3 and ×3, d_model {16, 64}, the other positional type, p_rep {0.25, 0.75} | 3 each |

- **Training:** infinite fresh data, AdamW, warmup, gradient clipping. Every run is under 30 minutes, so a resume step isn't needed, but each run's outputs are cached by spec hash. Live monitoring via `uv run tensorboard --logdir logs/tb`.

- **Audits.** Two independent audits re-derive every decision on the CPU with code that does not reuse the pipeline's
  metric code, after pre-specifying their checks: review 3 (`reports/audit/prespec.md`, checks X1–X6) and review 4
  (`reports/audit/prespec-2.md`, checks Y0–Y8). Their corrections change wording only; every decision is unchanged.

## 7. Execution order (each phase on its own branch → PR → merge → push)
0. **Setup:** `uv init`, `git init`, `.gitignore`/`.gitattributes`/`.env.example`, folder skeleton, `gh repo create BurnyCoder/transformer-visualized --public` (public is required for free Pages).
1. **Literature and SoTA review** (`reports/literature-review.md`, `state-of-the-art-review.md`), built from this session's research, then a fact-check pass checking every citation link.
2. **Preregistration** (`.md` + `.yaml` + data hashes), `planned-runs.md`, `plan.md`, `progress.md`, a detailed README skeleton. Push and tag `prereg-v1`.
3. **Python core + pytest:** grammar, data, oracles, model, hand-crafted model, train, metrics, circuits, ablations, export. Then CI.
4. **Web core + vitest/Playwright:** TS model checked against fixtures, KV cache, stage and steps, the four tabs, tour, Pages workflow and singlefile build.
5. **End-to-end smoke run** (`tfviz all` at tiny step counts). Inspect the logs and the site in the browser pane; fix until clean.
6. **Review 1** (`reports/reviews/review-1.md`): fact-check, scientific soundness, NeurIPS-style red team.
7. **R0 (no training) → R1 (seed 0)** → evaluate → export → update site, README, paper and reports → push to GitHub and HF (one model repo with `runs/<id>/` subfolders + dataset repo with splits, both in the collection "transformer-visualized"), redeploy Pages, publish the artifact.
8. **R2 (seeds 1–4)** → push. **Review 2.**
9. **Baselines → controls → ablations**, pushing after each group.
10. **Sensitivity runs** → push. **Review 3** (triple-check).
11. **Final pass:**
    - figures and numbers from one command;
    - `reports/paper.pdf` (Typst; Libor "Burny" Burian as author; date; AI statement at the end; arch diagram; eval table; output examples);
    - `summary.md`, `experiments.md`, `learnings.md`;
    - README with screenshots and GIF (Playwright + ffmpeg) and the run matrix and results table;
    - docs;
    - final push, Pages, artifact.
    - `progress.md` is updated at every phase.

**Rough effort:** about 1–2 days of agent work, mostly the web app. Training itself is about 3 hours.

## 8. Risks → mitigations
- **Induction doesn't form at d = 32.** Use the preregistered pilot rule (lr, then shortformer). If it still fails, fall back to d = 64 or attention-only and report the negative result honestly.
- **Trained mechanism is distributed** (two partial heads). Select heads on val, report combined ablations, treat mechanism claims as exploratory.
- **Composition score is weak.** The causal wire-cut test is primary; scores are reported next to the mean and sd of a random baseline.
- **TL 3.9 + cu128 on Windows.** Pin Python 3.12 and check `torch.cuda.get_arch_list()` includes sm_120. The model has ~15k parameters, so deterministic CPU training is the fallback.
- **Animation jank with ~10k cells.** Draw on canvas, keep state raw, use a single tween.
- **Single-file size.** Pre-render KaTeX, use woff2 fonts only, float32 base64 weights, a subset of checkpoints.
- **Numbers drifting.** `numbers.json` is the single source; the README and paper are rendered from templates; CI checks freshness.

## 9. Verification
- `uv run pytest` must pass:
  - Bayes closed form == brute force;
  - hand-crafted construction thresholds;
  - path-expansion terms sum to the logits (1e-5);
  - composition scores match TL;
  - export schema.
- `npm --prefix web run test` must pass:
  - TS forward == PyTorch fixtures (float64, ≤ 1e-8 on every hook and on the logits) for all 3 models;
  - incremental KV decode == full recompute;
  - circuits == brute force;
  - the TS Bayes oracle == the Python fixture.
- Playwright e2e:
  - the page loads with no console errors;
  - stepping through all 22 steps works;
  - generating up to 24 tokens works;
  - toggling the models and tabs works;
  - the tour completes;
  - screenshots are taken at 400 px, 720 px and desktop widths.
- `uv run tfviz all` from a clean clone regenerates every result, figure, `numbers.json`, the README tables and `paper.pdf`. CI enforces README freshness.
- Visual check in the browser pane of the dev server and the deployed Pages site. Then confirm the hypothesis statuses in `results/hypotheses.json` match the paper and README.
