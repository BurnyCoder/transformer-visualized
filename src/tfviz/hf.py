"""Publish models and data to the Hugging Face Hub, grouped in one collection.

Global context: every trained run (final weights, 38 checkpoints, config, metrics, evaluations), the
hand-crafted model and the untrained controls go to one model repo under runs/<run_id>/; the registered
data splits go to a dataset repo; both are added to the "transformer-visualized" collection. Uses the
huggingface_hub HfApi (https://huggingface.co/docs/huggingface_hub/guides/upload,
https://huggingface.co/docs/huggingface_hub/guides/collections). Uploads are idempotent: unchanged files
are not re-committed. Authentication: HF_TOKEN in .env or a cached `hf auth login`.
"""

from __future__ import annotations

import json
import logging
import os

from tfviz.paths import DATA, RESULTS, RUNS

log = logging.getLogger("tfviz.hf")

SITE = "https://burnycoder.github.io/transformer-visualized/"
CODE = "https://github.com/BurnyCoder/transformer-visualized"


def _ns() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    return os.environ.get("HF_NAMESPACE") or "BurnyCoder"


def model_card(numbers: dict) -> str:
    """Model-card README for the model repo (numbers from results/numbers.json)."""
    g = lambda k: numbers.get(k, "pending")  # noqa: E731
    return f"""---
license: mit
library_name: transformer-lens
tags: [mechanistic-interpretability, induction-heads, toy-model, transformer-circuits, visualization]
---

# transformer-visualized: tiny 2-layer transformers (trained, hand-crafted, controls)

Weights for **[transformer-visualized]({CODE})**, an interactive, animated visualization of a two-layer
transformer (live site: {SITE}; paper: {CODE}/blob/main/reports/paper.pdf). Every run of the study is here under
`runs/<run_id>/`: the preregistered runs, the preregistration-addendum-1 control runs (`ind_spans*`, `gram_*`), the
sensitivity runs (`sens_*`) and the pilot runs (`pilot_*`).

- `final.safetensors`: final weights (TransformerLens 3.9.0 `HookedTransformer` names; biases are zero and omitted)
- `checkpoints/step_*.safetensors`: 38 log-spaced training checkpoints (40 requested; steps that coincide after rounding are kept once)
- `config.json`: architecture and training spec
- `metrics.jsonl`: validation metrics logged during training
- `eval_val.json` / `eval_test.json`: full evaluation on the grammar (losses with bootstrap CIs, G, head scores, circuits,
  ablations); `eval_meta.json` records the device of evaluations re-run on the CPU
- `eval_induction.json`: textbook-circuit measurements on held-out repeated random spans (addendum 1)

**Architecture.** 2 layers, 2 heads × 8 dims, ReLU MLP of width 64, d_model = 32, n_ctx = 24, vocabulary of 26
tokens (24 words, the full stop and `<bos>`); no LayerNorm, zero biases (the analytical simplifications of *A Mathematical Framework for Transformer
Circuits*, built into the model). Other runs differ as recorded in their `config.json`.

**Data.** A toy word grammar (exact bigram chain) in which each later sentence repeats an earlier one with
probability 0.5. The splits are in the companion dataset repo.

**Key results (test set).** Gain fraction G (share of the achievable in-context gain; 0 = bigram oracle,
1 = Bayes-optimal): main 2-layer model {g('main_G_ci')} over {g('main_n')} seeds; 1-word induction oracle
{g('test_G_ih')}; hand-crafted {g('handcrafted_G')}. The hand-crafted model implements the textbook previous-token →
induction circuit; the trained models mostly do not on the grammar (H1 {g('H1_status')}, H4 {g('H4_status')}), but
the same architecture forms it on repeated random spans in {g('a1_textbook_k')}/5 seeds (addendum A1 {g('A1_status')}).
Two independent audits (CPU only) recomputed every decision from these weights: `reports/reviews/review-3.md` and
`reports/reviews/review-4.md` of the code repository.

**Load.**
```python
from transformer_lens import HookedTransformer, HookedTransformerConfig
from safetensors.torch import load_file
cfg = HookedTransformerConfig(n_layers=2, d_model=32, n_ctx=24, d_head=8, n_heads=2, d_mlp=64, d_vocab=26,
                              act_fn="relu", normalization_type=None)
model = HookedTransformer(cfg)
model.load_state_dict(load_file("runs/main_s0/final.safetensors"), strict=False)  # biases stay zero
```
Token ids: see `src/tfviz/grammar.py` in the code repository (0 = `<bos>`, 1 = `.`).

Author: Libor "Burny" Burian. License: MIT.
"""


def data_card() -> str:
    return f"""---
license: mit
tags: [synthetic, induction-heads, toy-grammar]
---

# transformer-visualized: registered data splits

Seeded held-out splits used by **[transformer-visualized]({CODE})** ({SITE}). Each `.npz` holds `tokens`
(int64, [n, 24]) and the latent labels `sent_idx`, `pos_in_sent`, `is_copy`, `copy_src`. `manifest.json` lists the
SHA-256 hashes that were registered in the preregistration (git tag `prereg-v1`). Training data are generated on
the fly by `src/tfviz/data.py` from disjoint seeds and are therefore not stored.

| split | sequences | description |
|---|---|---|
| val | 10,000 | model selection, pilot, hand-crafted dials |
| test | 10,000 | confirmatory evaluation (used once per model) |
| ood_rand | 2,000 | BOS + 11 distinct random words, repeated |
| ood_shuffled | 2,000 | sentences with shuffled words; copies repeat the shuffled sentence |
| examples | 64 | samples for the web app |
"""


def phase_publish_hf(force: bool = False, **_) -> None:
    """Upload runs and data, write cards, and add both repos to the collection."""
    from huggingface_hub import HfApi

    api = HfApi()
    ns = _ns()
    model_repo, data_repo = f"{ns}/transformer-visualized-models", f"{ns}/transformer-visualized-data"
    numbers = json.loads((RESULTS / "numbers.json").read_text(encoding="utf-8")) if (RESULTS / "numbers.json").exists() else {}
    api.create_repo(model_repo, repo_type="model", exist_ok=True)
    api.create_repo(data_repo, repo_type="dataset", exist_ok=True)
    api.upload_file(path_or_fileobj=model_card(numbers).encode(), path_in_repo="README.md", repo_id=model_repo)
    api.upload_folder(repo_id=model_repo, folder_path=str(RUNS), path_in_repo="runs",
                      allow_patterns=["*/final.safetensors", "*/checkpoints/*.safetensors", "*/config.json", "*/metrics.jsonl",
                                      "*/eval_val.json", "*/eval_test.json", "*/eval_meta.json", "*/eval_induction.json"],
                      commit_message="Upload runs (weights, checkpoints, metrics, evaluations)")
    api.upload_file(path_or_fileobj=data_card().encode(), path_in_repo="README.md", repo_id=data_repo, repo_type="dataset")
    api.upload_folder(repo_id=data_repo, repo_type="dataset", folder_path=str(DATA), allow_patterns=["*.npz", "manifest.json"],
                      commit_message="Upload registered splits")
    coll = api.create_collection(title="transformer-visualized", namespace=ns, exists_ok=True,
                                 description=f"Tiny 2-layer transformers and data behind an interactive transformer visualization. Site: {SITE}")
    api.add_collection_item(coll.slug, item_id=model_repo, item_type="model", exists_ok=True)
    api.add_collection_item(coll.slug, item_id=data_repo, item_type="dataset", exists_ok=True)
    log.info("published %s and %s to collection %s", model_repo, data_repo, coll.slug)
