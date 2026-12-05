# State-of-the-art review: transformer visualizers and interpretability UIs

**Project:** transformer-visualized · **Author:** Libor "Burny" Burian · **Date:** 2026-12-02 · **Sources accessed:** 2026-12-02

**Scope.** This review covers existing tools and explainers that visualize transformer internals. We assess them against what this project wants to show for a tiny 2-layer transformer (attention + MLP, no LayerNorm, `d_model=32`, 2 heads per layer, real weights, trained and hand-crafted). The theory behind the axes is in [literature-review.md](literature-review.md) (Framework = Elhage, Nanda et al. 2021, [transformer-circuits.pub/2021/framework](https://transformer-circuits.pub/2021/framework/index.html)).

## Assessment axes

| Axis | Question | Framework anchor |
|---|---|---|
| **A1** Residual stream | Is the residual stream shown as an additive communication channel, with components reading from a running sum and writing back into it? | [#residual-comms](https://transformer-circuits.pub/2021/framework/index.html#residual-comms) |
| **A2** Per-head QK/OV | Does it show each head's QK and OV circuits ($W_{QK}$, $W_{OV}$, full circuits, or a QK/OV attribution), not only attention patterns? | [#splitting-attention-head-terms-into-circuits](https://transformer-circuits.pub/2021/framework/index.html#splitting-attention-head-terms-into-circuits) |
| **A3** Real numbers | Are actual tensor values from a real model visible, rather than schematic or toy numbers? | — |
| **A4** Autoregression / KV cache | Does it show generation token by token, ideally with cached keys and values? | — |
| **A5** Two layers composing | Does it show cross-layer composition, e.g. a previous-token head feeding an induction head? | [#three-kinds-of-composition](https://transformer-circuits.pub/2021/framework/index.html#three-kinds-of-composition) |

**Rating scale.**
- **Yes:** the feature is present, with evidence quoted from the tool's site, paper or source.
- **Partial:** a limited version is present.
- **No:** not found in the site, paper or source we inspected. This is absence of evidence from those sources, not proof the feature cannot exist.
- Ratings for interactive apps that would not render under automated fetching (bbycroft, AttentionViz, Dodrio) rest on their source code and papers.

---

## A. In-browser LLM explainers

### Transformer Explainer (Georgia Tech Polo Club)
- **URL:** [poloclub.github.io/transformer-explainer](https://poloclub.github.io/transformer-explainer/)
- **Repo:** [poloclub/transformer-explainer](https://github.com/poloclub/transformer-explainer), **MIT**.
- **Stack:** SvelteKit/Svelte 5, D3 (with d3-sankey), GSAP, KaTeX, Tailwind/Flowbite, `onnxruntime-web`, `@xenova/transformers` (from `package.json`).
- **Model:** "It runs a live GPT-2 model right in your browser" (README). GPT-2 small (124M) was converted to ONNX and runs through ONNX Runtime Web. The built-in examples use cached data.
- **Papers:**
  - [arXiv 2408.04619](https://arxiv.org/abs/2408.04619) v1 (Aug 2024): a 2-page paper at IEEE VIS 2024 that won Best Poster (arXiv comment).
  - v2: "Transformer Explainer: Learning LLM Transformers with Interactive Visual Explanation and Experimentation", by Cho, Kim, Karpekov, Lee, Helbling, Hoover, Wang, Kahng and Chau. CHI 2026 full paper, DOI [10.1145/3772318.3791725](https://doi.org/10.1145/3772318.3791725).
- **User study (CHI version):** 90 Prolific participants, between subjects, comparing the tool, a blog and a 3Blue1Brown video. Quiz accuracy was 73.3% vs 59.5% vs 61.9% (p = 0.021 for both comparisons). These are planned one-sided contrasts from a GLMM controlling for prior math and AI knowledge, Holm-corrected. The paper reports p-values; the phrase "effect size" does not appear. The paper also reports more than 490,000 users.
- **Shows well:**
  - the full pipeline from embedding through attention and MLP to sampling, with temperature, top-k and top-p controls;
  - per-head attention broken into steps (raw, scaled, masked, softmax);
  - switching between architecture and math views;
  - text typed by the user.
- **Axes:**
  - **A1 Partial:** residual connections are drawn as dashed lines ("Adds layer input to output to help preserve information"), with no running-sum framing.
  - **A2 No:** Q/K/V and attention patterns only.
  - **A3 Partial:** the paper says users can hover to inspect numerical values, but the source exports only attention tensors and logits from the model (`data.ts`).
  - **A4 Partial:** repeated "Generate" clicks; no KV cache found.
  - **A5 No:** "only one selected block and one attention head at a time".

### bbycroft LLM Visualization
- **URL:** [bbycroft.net/llm](https://bbycroft.net/llm)
- **Repo:** [bbycroft/llm-viz](https://github.com/bbycroft/llm-viz), **MIT** (the README excludes the personal homepage and third-party assets).
- **Stack:** TypeScript, Next.js, React, WebGL2, plus an Odin→WASM module.
- **Model:** in-browser GPU inference of a minGPT-based "nano-gpt" with about 85k parameters (3 blocks, 3 heads, $C=48$, vocab 3) that sorts letters. Its real weights are bundled. GPT-2 small, GPT-2 XL and GPT-3 appear as layouts only: "the weights aren't downloaded".
- **Shows well:**
  - a 3D walkthrough of every operation, with each cell colored by its value;
  - element-level dataflow through matmul, LayerNorm, softmax and the residual add;
  - a side-by-side sense of model scale.
- **Axes:**
  - **A1 Yes (layout):** the residual pathway runs down one plane, with "off-residual pathways" branching to the side and added back.
  - **A2 No.**
  - **A3 Yes:** hover shows values (`toFixed(2)`) from the real nano-gpt weights.
  - **A4 Partial:** stepping through time uses the last column's probabilities; no KV cache found.
  - **A5 No.**
- **Citation:** software, Brendan Bycroft, 2023 (no paper).

### Unfolded
- **URL:** [unfolded-gpt2.vercel.app](https://unfolded-gpt2.vercel.app)
- **Repo:** [isaacbitran/unfolded](https://github.com/isaacbitran/unfolded), **MIT**, created 2026-10-26.
- **Stack:** TypeScript, React 19, React Three Fiber/three.js, WebGPU WGSL kernels with a CPU fallback, Vite, Vitest, KaTeX.
- **Model:** GPT-2 small runs in the browser. It opens on a precomputed trace; "Run GPT-2" streams 498 MB of weights from Hugging Face. The README says the outputs are verified against PyTorch in tests.
- **Shows well:**
  - a 17-step scroll-driven walkthrough plus a 3D "Explore" mode;
  - every tensor labelled with its shape;
  - "every number on screen is an actual activation from that forward pass" (README);
  - "Generation uses a KV cache".
- **Axes:**
  - **A1 Yes:** "every block reads from it (a branch peels off) and writes back into it (an add)" (`DESIGN.md`).
  - **A2 No:** per-head Q/K/V and $W_O$, but no QK/OV circuits.
  - **A3 Yes.**
  - **A4 Yes:** step 15 is "Autoregression and the KV cache", with old K and V vectors in "glass trays (the cache)".
  - **A5 No:** heads are labelled by pattern (e.g. previous-token), but composition is not shown.
- **Citation:** software, Isaac Bitran, 2026 (no paper; claims are self-reported in the README and `DESIGN.md`).

### AnimatedLLM
- **URL:** [animatedllm.github.io](https://animatedllm.github.io)
- **Repo:** source in [kasnerz/animated-llm](https://github.com/kasnerz/animated-llm), **MIT**.
- **Stack:** "a static React web application" (React, D3, GSAP, three.js, Vite). Traces are generated in Python with HF Transformers.
- **Model:** "runs entirely in the browser, using pre-computed traces of open LLMs". The paper names Olmo 3, Aya Expanse, Llama 3.2, Qwen 3 and GPT-2; the current repo's model list differs.
- **Paper:** Kasner & Dušek, "AnimatedLLM: Explaining LLMs with Interactive Visualizations", TeachNLP @ EACL 2026, [arXiv 2601.04213](https://arxiv.org/abs/2601.04213). There is no formal user study.
- **Shows well:**
  - animated decoding loops;
  - simple and detailed views of generation and pre-training;
  - five UI languages.
- **Axes:**
  - **A1 No.**
  - **A2 No.**
  - **A3 Partial:** the top-k token probabilities are real, but the internal vectors are synthetic (`seededVector`).
  - **A4 Partial:** autoregressive steps, no KV cache.
  - **A5 No:** attention lines are schematic.

### LLM Inference Explorer (Oliver Steele)
- **URL:** [viz.osteele.com/llm-visualizations](https://viz.osteele.com/llm-visualizations/index.html) ("Built by Oliver Steele").
- **Repo and license:** not found. The pages are vanilla JS compiled from TypeScript.
- **Model:** none. It uses configuration tables (GPT-2 124M, LLaMA 7B) and GPU specifications. The attention page "uses random projections… not weights learned by a model".
- **Shows well:**
  - prefill vs decode;
  - KV-cache growth ("Each new token adds one column across all layers");
  - KV memory for MHA, GQA and MQA;
  - FlashAttention, batching, speculative decoding and cost.
- **Axes:**
  - **A1 Partial:** a "Residual Add" node.
  - **A2 No.**
  - **A3 No:** the numbers are configuration and hardware arithmetic, not model tensors.
  - **A4 Yes.**
  - **A5 No.**

### Inside the Matrix / `mm` (Basil Hosmer, PyTorch blog)
- **Post:** [pytorch.org/blog/inside-the-matrix](https://pytorch.org/blog/inside-the-matrix/), 2023-09-25.
- **Tool:** [bhosmer.github.io/mm](https://bhosmer.github.io/mm/); repo [bhosmer/mm](https://github.com/bhosmer/mm), **MIT**.
- **Stack:** JavaScript, three.js.
- **Model:** GPT-2 small heads (e.g. layer 5 head 4) "using OpenAI weights via HuggingFace", with activations from a 256-token OpenWebText sample. The data are loaded as CSVs.
- **Shows well:**
  - matrix multiplication as a 3D cube;
  - a whole attention head as one chain of matmuls, from `(input@wQ)@(wK_t@input_t)` to `attn@V@wO`;
  - parallelization and LoRA.
- **Axes:**
  - **A1 No.**
  - **A2 Partial:** the full per-head QK and OV chains with real weights, but no fused $W_{QK}$/$W_{OV}$.
  - **A3 Yes:** "long-clicking or control-clicking will reveal the actual numeric values".
  - **A4 Partial:** a token-at-a-time decoding example, with no cache growth.
  - **A5 No.**

---

## B. Interpretability research UIs

### HeadVis (Anthropic, 2026)
- **URL:** [transformer-circuits.pub/2026/headvis](https://transformer-circuits.pub/2026/headvis/index.html). Luger, Kamath, Finkbeiner, Goel, Jermyn, Zimmerman, Batson and Conerly, "HeadVis: An Interactive Tool For Investigating Attention Heads", Transformer Circuits Thread, May 4, 2026. Demos cover a subset of Claude Haiku 3.5 heads and all heads of Gemma 3 1B.
- **Repo:** [anthropics/headvis](https://github.com/anthropics/headvis), **Apache-2.0**, "Reference implementation. This repository is not maintained".
- **Stack:** Svelte 5, Vite, D3, Plotly. The Python data pipeline and server are provided as specified skeletons.
- **How it runs:** a static frontend over precomputed data. An optional server computes live QK/OV attributions with a weakly causal crosscoder. Custom prompts, head ranking and head-composition heatmaps are not in the open-source release.
- **Shows well:**
  - a scatter of all heads by metrics such as induction score, previous-token score and entropy;
  - top-activating examples;
  - PCA/UMAP of each head's Q/K/V/O activations;
  - feature-pair attributions: "QK attribution writes the attention score as a sum of (query feature, key feature) interactions".
- **Axes:**
  - **A1 No:** head-centric.
  - **A2 Yes (feature level):** QK and OV attributions, not raw $W_{QK}$/$W_{OV}$.
  - **A3 Yes.**
  - **A4 No.**
  - **A5 Partial:** the paper traces K-composition, but the composition heatmaps are excluded from the released tool.

### Neuronpedia
- **URL:** [neuronpedia.org](https://www.neuronpedia.org)
- **Repo:** [hijohnnylin/neuronpedia](https://github.com/hijohnnylin/neuronpedia), **Apache-2.0**.
- **Stack:** Next.js/React, Postgres with pgvector, a Python/PyTorch inference server, and a graph server built on circuit-tracer.
- **Models and how it runs:** a hosted server (self-hostable). Models include GPT-2 small, Pythia-70M and the Gemma, Qwen and Llama families.
- **Shows well:**
  - sparse-autoencoder feature dashboards (top activations, logits, density, live testing);
  - attribution graphs;
  - steering;
  - search over a very large set of latents;
  - integrated HeadVis pages.
- **Axes:**
  - **A1 Partial:** graphs are laid out by layer and token, with no additive-vector view (our inference).
  - **A2 Partial:** the graph server offers optional QK tracing for certain attention heads, but there is no per-head $W_{QK}$/$W_{OV}$ view.
  - **A3 Partial:** feature activations and logits, not raw tensors.
  - **A4 No.**
  - **A5 Partial:** cross-layer feature→feature edges.

### LM Transparency Tool (LLM-TT, Meta)
- **Repo:** [facebookresearch/llm-transparency-tool](https://github.com/facebookresearch/llm-transparency-tool), **archived**. GitHub reports NOASSERTION; the LICENSE file is **CC BY-NC 4.0** (non-commercial).
- **Paper:** Tufanov, Hambardzumyan, Ferrando, Voita, [arXiv 2404.07004](https://arxiv.org/abs/2404.07004). It builds on Ferrando & Voita, [arXiv 2403.00824](https://arxiv.org/abs/2403.00824).
- **Stack:** Streamlit with a D3/React component. Activations come from HF Transformers and TransformerLens.
- **Models and how it runs:** GPT-2, OPT and Llama-2 in the paper; run on a server or in Docker. The hosted HF Space was in a build-error state when checked.
- **Shows well:**
  - the important information-flow subgraph, with an adjustable threshold;
  - per-head attention and contribution maps;
  - top FFN neurons;
  - logit lens and promoted/suppressed tokens per block or head.
- **Axes:**
  - **A1 Yes:** "circles correspond to residual stream representations after applying each model block", with additive updates.
  - **A2 Partial:** attention and contribution maps, and head output projected to the vocabulary, but no weight-level circuits.
  - **A3 Partial:** top-token scores, not raw vectors.
  - **A4 No.**
  - **A5 Partial:** routes span layers, but Q/K/V composition is not labelled.

### PatchLens
- **Paper:** Lincroft, Chan, Belfki, Bortz, Bell (Northeastern), "PatchLens: Adapting Mechanistic Interpretability Techniques for Non-Expert Audiences", [arXiv 2611.28487](https://arxiv.org/abs/2611.28487), 21 Nov 2026. No venue stated.
- **Repo:** the link is withheld for anonymous review; no public repo was found.
- **How it runs:** a browser frontend over remotely served models (NDIF), from GPT-2 to Llama-3.1-405B; the paper uses Llama-3.1-70B-Instruct.
- **Shows well:**
  - a logit-lens grid (positions × layers);
  - drag-one-cell-onto-another activation patching;
  - guided activities for non-experts.
- **User study (N = 61, PatchLens vs Transformer Explainer):**
  - The knowledge difference was −1.22 items (95% CI −2.78 to 0.34), which is inconclusive; the point estimate favors Transformer Explainer.
  - Lower mental demand (Cliff's δ = −0.38, p = .009).
  - Far more self-written prompts (21 of 32 vs 1 of 29).
- **Axes:**
  - **A1 Partial:** the logit lens "renders the residual stream as readable tokens", with no additive decomposition.
  - **A2 No.**
  - **A3 Partial:** token probabilities.
  - **A4 No:** one token per run.
  - **A5 No:** a patch covers a single layer and position.

### Transpector
- **Repo:** [R0bk/Transpector](https://github.com/R0bk/Transpector), Rob Kopel, 2023. **No license file.** PyPI `transpector` 0.1.6. No paper.
- **Stack:** Next.js, React Flow, D3, TensorFlow.js; a FastAPI backend with an embedded Jupyter kernel; TransformerLens and CircuitsVis.
- **How it runs:** a local server, for "any model supported by Transformer Lens".
- **Shows well:**
  - a node graph that can "Analyse, ablate and freeze attention heads";
  - patching by drawing edges between nodes;
  - loss on repeated random sequences.
- **Axes:**
  - **A1 Partial:** there is a residual-stream node, but "residual stream analysis visualisation" is unchecked in the README.
  - **A2 Partial:** basic KQV visualization; the OV and QK weight analysis items are unchecked.
  - **A3 Yes:** a heatmap with values.
  - **A4 No.**
  - **A5 Partial:** cross-layer patching, with no composition view.

---

## C. Attention-visualization libraries

### CircuitsVis
- **Repo:** [TransformerLensOrg/CircuitsVis](https://github.com/TransformerLensOrg/CircuitsVis) (`alan-cooney/CircuitsVis` redirects there), **MIT**. Cooney & Nanda.
- **Stack:** React/TypeScript components plus a Python package. Works "both in Python (e.g. with Jupyter Lab) and JavaScript".
- **Shows well:**
  - attention heads and patterns, with a causal mask option;
  - colored tokens, text neuron activations, token log-probs, top-k tokens;
  - values on hover.
- **Relation to other tools:** it is the default visualizer in TransformerLens demos, and the TransformerLens Main_Demo describes it as based on Anthropic's PySvelte.
- **Axes:**
  - **A1 No.**
  - **A2 No:** attention patterns only.
  - **A3 Yes.**
  - **A4 No.**
  - **A5 No.**

### PySvelte (Anthropic)
- **Repo:** [anthropics/PySvelte](https://github.com/anthropics/PySvelte), **Apache-2.0**, archived. Created 2021-12-18; last commit 2021-12-22.
- **What it is:** "A library for bridging Python and HTML/Javascript (via Svelte)". Its README says "THIS LIBRARY IS TOTALLY UNSUPPORTED". Its `AttentionMulti` component is the kind of attention view embedded in the Framework paper.
- **Axes:**
  - **A1 No.**
  - **A2 No.**
  - **A3 Partial:** it renders whatever arrays the user passes in.
  - **A4 No.**
  - **A5 No.**

### BertViz
- **Repo:** [jessevig/bertviz](https://github.com/jessevig/bertviz), **Apache-2.0**.
- **Paper:** Vig 2019, ACL System Demos, [arXiv 1906.05714](https://arxiv.org/abs/1906.05714).
- **Stack:** Python with JS/D3 views, used in Jupyter or Colab with most Hugging Face models.
- **Shows well:**
  - head view and model view (all layers × heads);
  - a neuron view that "visualizes individual neurons in the query and key vectors" (q, k, q×k elementwise, q·k, softmax), available only for the bundled BERT, GPT-2 and RoBERTa.
- **Axes:**
  - **A1 No.**
  - **A2 Partial:** an activation-level decomposition of QK, with no OV.
  - **A3 Partial:** values are shown as color saturation.
  - **A4 No.**
  - **A5 No.**

### Dodrio
- **Repo:** [poloclub/dodrio](https://github.com/poloclub/dodrio), **MIT**; demo at [poloclub.github.io/dodrio](https://poloclub.github.io/dodrio/).
- **Paper:** Wang, Turko, Chau, ACL 2021 System Demos, [arXiv 2103.14625](https://arxiv.org/abs/2103.14625).
- **Stack:** Svelte 3, D3. Data is generated offline; the default model is BERT-base fine-tuned on SST-2.
- **Shows well:**
  - attention heads colored by semantic or syntactic alignment;
  - a dependency view;
  - a semantic attention graph.
- **Axes:**
  - **A1 No.**
  - **A2 No.**
  - **A3 Partial:** saliency values.
  - **A4 No.**
  - **A5 No.**

### AttentionViz
- **Repo:** [catherinesyeh/attention-viz](https://github.com/catherinesyeh/attention-viz), **MIT**; demo at [attentionviz.com](http://attentionviz.com).
- **Paper:** Yeh, Chen, Wu, Chen, Viégas, Wattenberg, IEEE VIS 2023 / TVCG, [arXiv 2305.03210](https://arxiv.org/abs/2305.03210).
- **Stack:** Flask backend; Vue/TypeScript frontend with Deck.gl.
- **Models:** BERT, GPT-2 small and ViT. The data is precomputed ("hours to preprocess each BERT/GPT-2 dataset on a NVIDIA A100").
- **Shows well:** a joint query–key embedding (t-SNE, UMAP or PCA) across many inputs.
- **Axes:**
  - **A1 No.**
  - **A2 Partial:** QK only. Value vectors are future work ("explore how to incorporate information from value vectors").
  - **A3 No:** projected coordinates.
  - **A4 No.**
  - **A5 No:** induction-head pairs are listed as future work.

---

## D. Explanatory articles and videos

### Jay Alammar, The Illustrated Transformer (2018) and The Illustrated GPT-2 (2019)
- **URLs:** [illustrated-transformer](https://jalammar.github.io/illustrated-transformer/) ("Written on June 27, 2018") and [illustrated-gpt2](https://jalammar.github.io/illustrated-gpt2/) ("Written on August 12, 2019"). Both are licensed **CC BY-NC-SA 4.0**.
- **Format:** static diagrams and GIFs. No model is run.
- **Shows well:**
  - Q/K/V step by step, with toy scores;
  - multi-head attention concatenated and multiplied by $W^O$;
  - GPT-2 masked self-attention, including that "GPT-2 holds on to the key and value vectors" (KV caching, without using that name).
- **Axes:**
  - **A1:** Transformer Partial (residual connection around each sub-layer); GPT-2 No.
  - **A2 No** (both).
  - **A3 No:** illustrative numbers.
  - **A4:** Transformer Partial; GPT-2 Yes.
  - **A5 No** (both).

### 3Blue1Brown, Deep Learning chapters 5–7 (Grant Sanderson)
- **Chapters:**
  - Ch. 5 "Transformers, the tech behind LLMs" ([lesson](https://www.3blue1brown.com/lessons/gpt), Apr 1, 2024; originally titled "But what is a GPT? Visual intro to transformers");
  - Ch. 6 "Attention in transformers, step-by-step" ([lesson](https://www.3blue1brown.com/lessons/attention), Apr 7, 2024);
  - Ch. 7 "How might LLMs store facts" ([lesson](https://www.3blue1brown.com/lessons/mlp), Aug 31, 2024).
- **Tooling:** [3b1b/manim](https://github.com/3b1b/manim) (**MIT**). The scene code in [3b1b/videos](https://github.com/3b1b/videos) is CC BY-NC-SA 4.0 and uses HF GPT-2 and GloVe vectors.
- **Shows well:**
  - embedding and unembedding;
  - attention as Q/K/V with the value map split into "value down / value up" and an output matrix;
  - causal masking;
  - MLPs as fact storage;
  - superposition.
- **Axes:**
  - **A1 Partial:** "the result is added to the original embedding", but the lesson text does not use the term "residual stream".
  - **A2 Partial:** the value-down/value-up factorization is conceptually a low-rank OV.
  - **A3 Partial:** some real GPT-2/GloVe outputs, illustrative internals.
  - **A4 Partial:** sampling; no KV cache in the lesson texts.
  - **A5 No.**

### Zack Proser, "The Attention Head" (2026)
- **URL:** [zackproser.com/blog/the-attention-head](https://zackproser.com/blog/the-attention-head), July 2026.
- **Repo and license:** not stated.
- **Format:** a blueprint-style essay with one widget over precomputed zero-ablation runs of GPT-2 small (HF Transformers, CPU).
- **Shows well:**
  - "Its QK circuit decides where to read. Its OV circuit decides what to write.";
  - a measured previous-token head (L4H11) feeding an induction head (L5H1), with ablation effects on a copy score.
  - The author notes composition is not isolated: a stricter study would patch L4H11's output into L5H1's key input.
- **Axes:**
  - **A1 Yes:** "one matrix X that every layer reads from and adds back into".
  - **A2 Partial:** conceptual QK/OV plus an OV-derived copying score; drawn matrices were not confirmed.
  - **A3 Yes:** real exported values.
  - **A4 No.**
  - **A5 Yes:** shown with real numbers, but not causally isolated.

### Taras Tsugrii, *First Principles of Mechanistic Interpretability*, ch. 13 "Induction Heads"
- **URL:** [ttsugriy.github.io/mechinterp-first-principles/chapters/13-induction-heads.html](https://ttsugriy.github.io/mechinterp-first-principles/chapters/13-induction-heads.html)
- **Repo:** [ttsugriy/mechinterp-first-principles](https://github.com/ttsugriy/mechinterp-first-principles), **no license file**.
- **Format:** a Quarto book with an Observable step-through widget and a Colab notebook (TransformerLens, GPT-2 small).
- **Shows well:** the previous-token head writing "B follows A" into the residual stream, the K-composition mechanism, the induction score, ablation and patching.
- **Caveats:**
  - The chapter's worked numbers are not attributed to a model run.
  - A code comment places GPT-2's induction heads in "layer 2". That conflicts with measured GPT-2 candidates in later layers, e.g. Proser's L5H1.
- **Axes:**
  - **A1 Partial.**
  - **A2 No.**
  - **A3 Partial:** real values only when the notebook is run.
  - **A4 No.**
  - **A5 Partial:** conceptual, without attributed real numbers.

---

## Coverage table

Y = Yes, P = Partial, N = No (not found). **Y count** = number of axes rated Yes.

| Tool | Type | A1 residual | A2 QK/OV | A3 real numbers | A4 autoregr./KV | A5 composition | Y count |
|---|---|---|---|---|---|---|---|
| Transformer Explainer | in-browser GPT-2 | P | N | P | P | N | 0 |
| bbycroft LLM Viz | in-browser nano-gpt | Y | N | Y | P | N | 2 |
| Unfolded | in-browser GPT-2 | Y | N | Y | Y | N | **3** |
| AnimatedLLM | precomputed traces | N | N | P | P | N | 0 |
| LLM Inference Explorer | systems explainer | P | N | N | Y | N | 1 |
| Inside the Matrix (mm) | matmul 3D | N | P | Y | P | N | 1 |
| HeadVis | research UI | N | Y (feature-level) | Y | N | P | 2 |
| Neuronpedia | research platform | P | P | P | N | P | 0 |
| LM Transparency Tool | research UI | Y | P | P | N | P | 1 |
| PatchLens | research/education UI | P | N | P | N | N | 0 |
| Transpector | research UI | P | P | Y | N | P | 1 |
| CircuitsVis | library | N | N | Y | N | N | 1 |
| PySvelte | library | N | N | P | N | N | 0 |
| BertViz | library | N | P | P | N | N | 0 |
| Dodrio | research UI | N | N | P | N | N | 0 |
| AttentionViz | research UI | N | P | N | N | N | 0 |
| Illustrated Transformer | article | P | N | N | P | N | 0 |
| Illustrated GPT-2 | article | N | N | N | Y | N | 1 |
| 3Blue1Brown ch. 5–7 | video | P | P | P | P | N | 0 |
| Zack Proser, The Attention Head | essay + widget | Y | P | Y | N | Y | **3** |
| ttsugriy ch. 13 | book chapter | P | N | P | N | P | 0 |
| **transformer-visualized (ratings were design goals when this review was written; the page is now built, see README)** | in-browser tiny model | Y | Y | Y | Y | Y | 5 (goal) |

## The gap this project fills

Among the 21 tools and explainers reviewed:
- **None rates Yes on all five axes.**
- **The maximum is three Yes ratings:**
  - Unfolded (A1, A3, A4): its per-head views have no QK/OV circuits, and it does not show composition.
  - Proser's essay (A1, A3, A5): a static article with one ablation widget, no generation view, and composition not isolated.
- **Per-head QK/OV (A2 = Yes) appears only in HeadVis,** and there only as feature-level attributions on large models. Its composition views are not released.
- **No tool shows the residual stream as an additive channel together with per-head QK/OV circuits for the same forward pass.**

The project's specific contribution follows from its design. These were written as claims about the plan; the built page implements them (README, Features).
1. **Full circuits in full.** With 26 tokens, every full QK and OV circuit ($W_E^\top W_{QK}^h W_E$, $W_U W_{OV}^h W_E$) is a 26×26 matrix that fits on screen. For GPT-2's vocabulary of 50,257 tokens ([HF config](https://huggingface.co/openai-community/gpt2/blob/main/config.json)) each such matrix has about 2.5 billion entries. Our inference is that this is one reason GPT-2-based tools stop at attention patterns.
2. **An exact additive residual stream.** With no LayerNorm, the stacked "embedding + head writes + MLP writes" view is an exact decomposition. Every tool rated A1 = Yes here (bbycroft's nano-gpt, Unfolded's GPT-2, LM-TT's GPT-2/OPT/Llama-2, Proser's GPT-2) visualizes a model with LayerNorm or RMSNorm. For such models the Framework notes that LayerNorm folds into adjacent weights only "up to a variable scaling" ([#model-simplifications](https://transformer-circuits.pub/2021/framework/index.html#model-simplifications)), so component writes are rescaled before they are read.
3. **Composition as a first-class animated view.** Previous-token head → K-composition → induction head, with composition scores against a random baseline and path ablations, on the same screen as the forward pass.
4. **A trained model paired with a hand-crafted ground-truth model of identical shape.** We found no reviewed tool that offers this. It lets viewers compare a known circuit with a learned one using the same views and metrics.
5. **Autoregression with a KV cache on the same model,** linking A4 to A1, A2 and A5, which Unfolded does for GPT-2 without QK/OV or composition.

## How this project builds on existing tools

- **Stack and interaction patterns:**
  - Svelte + D3, as used by Transformer Explainer, Dodrio and HeadVis; all three are MIT- or Apache-licensed, so patterns can be reused with attribution;
  - Transformer Explainer's architecture ↔ math toggling;
  - bbycroft's and Unfolded's residual "rail" with branches that peel off and add back;
  - Unfolded's KV-cache trays and its rule that every number on screen comes from the real forward pass;
  - mm's matmul-chain view of a head;
  - HeadVis's head scatter by induction and previous-token score;
  - LLM-TT's contribution graph;
  - CircuitsVis' attention heatmap conventions.
- **Licenses constrain reuse:**
  - LLM-TT (CC BY-NC 4.0), Alammar's articles and 3b1b/videos (CC BY-NC-SA 4.0), and Transpector and ttsugriy (no license file) can be cited but not copied into this MIT project.
- **Evaluation design:**
  - Transformer Explainer's CHI 2026 study (tool vs blog vs video, a quiz outcome, mixed-effects model, Holm correction) and PatchLens's study (confidence intervals, effect sizes, an inconclusive knowledge result) show how explainers are evaluated and how often "better learning" claims are inconclusive. Any user-facing claim this project makes needs a comparable controlled study; none is planned yet.

---

## Verification notes

**How it was checked.**
- Every entry was opened on 2026-12-02 through WebFetch, `curl`, the GitHub API, PyPI and arXiv.
- Three research subagents extracted each tool's facts with verbatim quotes from sites, papers and source code.
- I then independently re-checked:
  - the arXiv IDs 2408.04619, 2601.04213, 2611.28487, 2404.07004, 2305.03210, 2103.14625 and 1906.05714 (2403.00824, cited above, was not in this check): titles, first authors, dates and comments, from the abs-page metadata, including the Transformer Explainer CHI 2026 / VIS 2024 Best Poster comment;
  - the license, archive status and dates of all 17 GitHub repos cited, via `gh api repos/...` (for 3b1b/videos, where GitHub reports NOASSERTION, the `LICENSE.txt` is CC BY-NC-SA 4.0);
  - GPT-2's vocabulary size, from its Hugging Face `config.json`;
  - README/DESIGN quotes for Unfolded (KV cache, "every number on screen…", "a branch peels off", "glass trays"), Transformer Explainer ("live GPT-2 model right in your browser", CHI 2026 citation), bbycroft (minGPT, layouts without weights) and HeadVis ("not maintained");
  - the HeadVis page title and date.

**Verified only indirectly or with caveats.**
- **Live UIs not driven:** bbycroft, AttentionViz and Dodrio render client-side and were not driven in a browser; their ratings rest on source code and papers. The HeadVis demos were confirmed to load but were not clicked through.
- **"No" ratings for A4** (KV cache) in Transformer Explainer, bbycroft and AnimatedLLM mean nothing was found in their papers or code.
- **Transformer Explainer A3:** whether its non-attention vectors show model values is uncertain; the source suggests only attention tensors and logits come from the model.
- **Unfolded** has no paper; its claims are self-reported in the README and `DESIGN.md`, and the live demo was not tested beyond loading.
- **Neuronpedia:** A1 and A5 are partly our inference. QK tracing is documented in the graph-server README, but its exposure on the public site was not confirmed.
- **Study statistics** for Transformer Explainer (73.3/59.5/61.9%, p = 0.021, GLMM, Holm, 90 participants, more than 490,000 users) and PatchLens (−1.22 items, CI [−2.78, 0.34], Cliff's δ = −0.38, p = .009, 21/32 vs 1/29, 61 participants) were re-verified against the arXiv HTML full text.
- **ACM DOI:** [10.1145/3772318.3791725](https://doi.org/10.1145/3772318.3791725) redirects (HTTP 302) to dl.acm.org, which returns 403 to automated clients, so the ACM page itself was not read. The CHI 2026 claim rests on the arXiv comment and the repo's BibTeX.
- **Links:** on 2026-12-02 all 71 distinct URLs then in both reports returned HTTP 200 except the ACM page above (now covered by `scripts/check_links.py`). All in-page anchors (Framework, Olsson, ARENA) were matched against the pages' HTML `id`s.
- **3Blue1Brown:** the lesson texts, not the video transcripts, were checked for "residual stream" and KV-cache wording.

**Left unverified or not found.**
- Repo, license and date for the LLM Inference Explorer; repo and license for Proser's post.
- The PatchLens repo, stack and venue: the link is anonymized for review.
- The live AnimatedLLM model list, which differs between the paper and the repo.
- **Correction to the brief:** Transpector is a 2023 open-source tool by Rob Kopel with no paper. We found no 2025 paper of that name.
