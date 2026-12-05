"""Configuration dataclasses and the preregistered run matrix.

Global context: every training/evaluation run is a `RunSpec` (architecture + data + training
settings + seed). `RUN_MATRIX` lists all planned runs; its contents are mirrored in
reports/planned-runs.md and reports/preregistration.yaml. `spec_hash` gives each run a content hash
so outputs are cached and a changed spec can never silently reuse stale results.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace

# Held-out split sizes (sequences). Fixed in the preregistration.
SPLIT_SIZES: dict[str, int] = {"val": 10_000, "test": 10_000, "ood_rand": 2_000, "ood_shuffled": 2_000, "examples": 64}

MAIN_SEEDS = (0, 1, 2, 3, 4)  # confirmatory seeds; seed 0 is the model shown in the UI
SENS_SEEDS = (0, 1, 2)  # sensitivity runs use 3 seeds
PILOT_SEEDS = (100, 101, 102)  # pilot runs only choose lr / positional type (preregistered rule)


@dataclass(frozen=True)
class ArchCfg:
    """Transformer shape. Defaults are the shared architecture of trained, hand-crafted and random models.

    No LayerNorm and zero (frozen) biases follow the analytical simplifications of Elhage et al. 2021
    (https://transformer-circuits.pub/2021/framework/index.html#model-simplifications; the paper's own trained models
    used LayerNorm, see #handling-layer-normalization). Building them into the model makes W_QK = W_Q^T W_K,
    W_OV = W_O W_V, direct logit attribution and path expansion exact.
    """

    n_layers: int = 2
    d_model: int = 32
    n_heads: int = 2
    d_head: int = 8
    d_mlp: int = 64
    n_ctx: int = 24
    d_vocab: int = 26
    act_fn: str = "relu"
    positional_embedding_type: str = "standard"  # or "shortformer" (positions only enter Q/K)
    attn_only: bool = False  # ablation: no MLP blocks
    mlp_only: bool = False  # baseline: attention outputs frozen at zero (W_O = 0), MLPs only


@dataclass(frozen=True)
class DataCfg:
    """Training-data distribution (evaluation always uses the main p_rep = 0.5 splits).

    kind: "grammar" (main toy grammar) or "random_spans" (control task: repeated spans of random words, a training
    task built from the standard *evaluation* probe for induction heads of Olsson et al. 2022 and ARENA ch. 1.2;
    preregistration addendum 1)."""

    p_rep: float = 0.5
    kind: str = "grammar"


@dataclass(frozen=True)
class TrainCfg:
    """Optimiser and schedule. AdamW (Loshchilov & Hutter 2019, https://arxiv.org/abs/1711.05101),
    linear warmup then cosine decay to 10% (as in nanoGPT, https://github.com/karpathy/nanoGPT)."""

    steps: int = 20_000
    batch_size: int = 256
    lr: float = 1e-3
    warmup: int = 500
    min_lr_frac: float = 0.1
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.98)
    grad_clip: float = 1.0
    eval_every: int = 250  # validation metrics (on a 1,000-sequence val subset) every N steps
    n_checkpoints: int = 40  # log-spaced checkpoints for the training time-lapse


@dataclass(frozen=True)
class RunSpec:
    """One run: identifier, group (main/baseline/control/ablation/sensitivity/pilot), and settings."""

    run_id: str
    group: str
    seed: int
    arch: ArchCfg = field(default_factory=ArchCfg)
    data: DataCfg = field(default_factory=DataCfg)
    train: TrainCfg = field(default_factory=TrainCfg)

    def to_dict(self) -> dict:
        return asdict(self)


def spec_hash(spec: RunSpec) -> str:
    """Short content hash of a run spec (sorted JSON), used to detect stale cached outputs.

    Fields added after runs were trained are dropped from the hash when they hold their default value, so adding
    an option never invalidates (and silently retrains) existing runs.
    """
    d = spec.to_dict()
    if d["data"].get("kind") == "grammar":
        d["data"].pop("kind")
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]


def build_run_matrix(lr: float = 1e-3, pos: str = "standard") -> dict[str, RunSpec]:
    """All preregistered trained runs, given the pilot-selected learning rate and positional type.

    Groups (plan section 6): main (5 seeds), baselines (1-layer, MLP-only; 5 seeds each),
    ablation (attention-only 2L; 5 seeds), control (p_rep = 0 data; 5 seeds), sensitivity
    (lr x1/3 and x3, d_model 16 and 64, other positional type, p_rep 0.25 and 0.75; 3 seeds each).
    """
    a = ArchCfg(positional_embedding_type=pos)
    t = TrainCfg(lr=lr)
    other_pos = "shortformer" if pos == "standard" else "standard"
    runs: list[RunSpec] = []
    for s in MAIN_SEEDS:
        runs += [
            RunSpec(f"main_s{s}", "main", s, a, DataCfg(), t),
            RunSpec(f"base_1layer_s{s}", "baseline", s, replace(a, n_layers=1), DataCfg(), t),
            RunSpec(f"base_mlponly_s{s}", "baseline", s, replace(a, mlp_only=True), DataCfg(), t),
            RunSpec(f"abl_attnonly_s{s}", "ablation", s, replace(a, attn_only=True), DataCfg(), t),
            RunSpec(f"ctrl_norep_s{s}", "control", s, a, DataCfg(p_rep=0.0), t),
        ]
    for s in SENS_SEEDS:
        runs += [
            RunSpec(f"sens_lrlow_s{s}", "sensitivity", s, a, DataCfg(), replace(t, lr=lr / 3)),
            RunSpec(f"sens_lrhigh_s{s}", "sensitivity", s, a, DataCfg(), replace(t, lr=lr * 3)),
            RunSpec(f"sens_d16_s{s}", "sensitivity", s, replace(a, d_model=16, d_mlp=32), DataCfg(), t),
            RunSpec(f"sens_d64_s{s}", "sensitivity", s, replace(a, d_model=64, d_mlp=128), DataCfg(), t),
            RunSpec(f"sens_{other_pos}_s{s}", "sensitivity", s, replace(a, positional_embedding_type=other_pos),
                    DataCfg(), t),
            RunSpec(f"sens_prep025_s{s}", "sensitivity", s, a, DataCfg(p_rep=0.25), t),
            RunSpec(f"sens_prep075_s{s}", "sensitivity", s, a, DataCfg(p_rep=0.75), t),
        ]
    return {r.run_id: r for r in runs}


def pilot_specs(pos: str) -> dict[str, RunSpec]:
    """Pilot grid: lr in {3e-4, 1e-3, 3e-3} x pilot seeds, for one positional-embedding type."""
    out = {}
    for lr in (3e-4, 1e-3, 3e-3):
        for s in PILOT_SEEDS:
            rid = f"pilot_{pos}_lr{lr:g}_s{s}"
            out[rid] = RunSpec(rid, "pilot", s, ArchCfg(positional_embedding_type=pos), DataCfg(), TrainCfg(lr=lr))
    return out


def addendum1_specs(lr: float = 1e-3, pos: str = "standard") -> dict[str, RunSpec]:
    """Preregistration addendum 1: a 2x2 control {grammar, random spans} x {main architecture, attention-only with
    shortformer positions (the positional scheme of Olsson et al. 2022's small models and ARENA ch. 1.2's model)},
    plus a wider variant on the grammar (d_model 64, d_head 32, d_mlp 128: model width and head width both change).

    The (grammar, main) cell is the main runs. random spans = data.sample_random_spans (repeated runs of distinct
    random words; our training task, built from the standard repeated-random-token evaluation probe).
    """
    a, t = ArchCfg(positional_embedding_type=pos), TrainCfg(lr=lr)
    canon = replace(a, attn_only=True, positional_embedding_type="shortformer")
    wide = replace(a, d_model=64, d_head=32, d_mlp=128)
    spans = DataCfg(kind="random_spans")
    runs = []
    for s in (0, 1, 2, 3, 4):
        runs += [RunSpec(f"ind_spans_s{s}", "addendum1", s, a, spans, t),
                 RunSpec(f"ind_spans_attnonly_sf_s{s}", "addendum1", s, canon, spans, t)]
    for s in (0, 1, 2):
        runs += [RunSpec(f"gram_attnonly_sf_s{s}", "addendum1", s, canon, DataCfg(), t),
                 RunSpec(f"gram_wide_s{s}", "addendum1", s, wide, DataCfg(), t)]
    return {r.run_id: r for r in runs}
