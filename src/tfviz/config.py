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

    No LayerNorm and zero (frozen) biases follow the simplifications of Elhage et al. 2021
    (https://transformer-circuits.pub/2021/framework/index.html#model-simplifications), which make
    W_QK = W_Q^T W_K, W_OV = W_O W_V, direct logit attribution and path expansion exact.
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
    """Training-data distribution (evaluation always uses the main p_rep = 0.5 splits)."""

    p_rep: float = 0.5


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
    """Short content hash of a run spec (sorted JSON), used to detect stale cached outputs."""
    return hashlib.sha256(json.dumps(spec.to_dict(), sort_keys=True).encode()).hexdigest()[:12]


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
