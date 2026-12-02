"""Pipeline phases: thin orchestration (I/O, caching, logging) around the pure modules.

Global context: cli.py calls these functions by name (`uv run tfviz data`, `uv run tfviz all`, ...).
Each phase reads its inputs from results/, writes its outputs to results/, and skips work whose
outputs already exist unless `force=True`. Pure computation lives in grammar.py, data.py,
oracles.py, metrics.py, etc., so it can be unit-tested without touching the filesystem.
"""

from __future__ import annotations

import json
import logging
import platform
import sys
from datetime import datetime, timezone

import numpy as np

from tfviz import config, data, metrics, oracles
from tfviz import grammar as g
from tfviz.paths import DATA, ORACLES, RESULTS

log = logging.getLogger("tfviz.pipeline")


def clean_json(obj):
    """Recursively convert numpy scalars/arrays to Python types and NaN/inf to None (valid JSON)."""
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean_json(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _write_json(path, obj) -> None:
    """Write pretty JSON (UTF-8, sorted keys for stable diffs, NaN -> null) and log the path."""
    obj = clean_json(obj)
    path.parent.mkdir(parents=True, exist_ok=True)
    # newline="\n" keeps LF line endings on Windows (matches .gitattributes eol=lf).
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    log.info("wrote %s", path)


def phase_env(force: bool = False, **_) -> dict:
    """Record the software/hardware environment (results/env.json) for reproducibility."""
    import torch  # local import: env phase is the only one that must not fail without CUDA

    info = {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    try:
        from importlib.metadata import version

        info["transformer_lens"] = version("transformer-lens")
    except Exception:  # pragma: no cover - metadata lookup is best-effort
        info["transformer_lens"] = None
    _write_json(RESULTS / "env.json", info)
    return info


def phase_data(force: bool = False, **_) -> dict:
    """Build the seeded held-out splits and a manifest of their SHA-256 hashes.

    Splits are regenerated deterministically on every call and compared with the files on disk, so
    a silent change to the generator (which would invalidate the preregistered hashes) fails loudly.
    """
    DATA.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, n in config.SPLIT_SIZES.items():
        batch = data.make_split(name, n)
        h = data.tokens_hash(batch.tokens)
        path = DATA / f"{name}.npz"
        if path.exists() and not force:
            on_disk = data.load_batch(path)
            if data.tokens_hash(on_disk.tokens) != h:
                raise RuntimeError(f"{path} differs from the deterministic generator; rerun with --force")
            log.info("split %-12s n=%-6d sha256=%s (verified)", name, n, h[:16])
        else:
            data.save_batch(path, batch)
            log.info("split %-12s n=%-6d sha256=%s (written)", name, n, h[:16])
        manifest[name] = {
            "file": f"results/data/{name}.npz",
            "n": n,
            "n_ctx": data.N_CTX,
            "p_rep": None if name == "ood_rand" else data.P_REP,
            "sha256": h,
            "spawn_key": list(data.SPLIT_KEYS[name]),
        }
    manifest["_root_entropy"] = data.ROOT_ENTROPY
    _write_json(DATA / "manifest.json", manifest)
    return manifest


def load_split(name: str) -> data.Batch:
    """Load a split and verify its hash against the manifest (guards against drift and leakage)."""
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    return data.load_batch(DATA / f"{name}.npz", expected_hash=manifest[name]["sha256"])


def oracle_arrays(split: str, lam_ih: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Per-position oracle quantities on a split: nll of bigram/Bayes/IH, copy belief pi and masks."""
    b = load_split(split)
    p_bayes, pi = oracles.bayes_probs(b.tokens, p_rep=data.P_REP)
    lam = oracles.fit_ih_lambda(b.tokens) if lam_ih is None else lam_ih
    out = {
        "nll_bigram": oracles.token_nll(oracles.bigram_probs(b.tokens), b.tokens),
        "nll_bayes": oracles.token_nll(p_bayes, b.tokens),
        "nll_ih": oracles.token_nll(oracles.ih_probs(b.tokens, lam), b.tokens),
        "pi": pi,
        "lam_ih": lam,
    }
    for k, m in oracles.masks(b.tokens, pi).items():
        out[f"mask_{k}"] = m
    return out


def summarize_oracles(arr: dict[str, np.ndarray], B: int = metrics.BOOTSTRAP_B) -> dict:
    """Loss table (oracle x mask, with cluster-bootstrap CIs), G_IH and the IH false-positive penalty."""
    masks_ = {k[5:]: v for k, v in arr.items() if k.startswith("mask_")}
    losses = {
        name: {m: metrics.loss_stat(arr[f"nll_{name}"], mk, B) for m, mk in masks_.items()}
        for name in ("bigram", "bayes", "ih")
    }
    g_ih = metrics.gain_stat(arr["nll_ih"], arr["nll_bigram"], arr["nll_bayes"], masks_["E"], B)
    f_pen = metrics.cluster_bootstrap(
        {k: metrics.per_sequence_sums(arr[f"nll_{k}"], masks_["F"]) for k in ("ih", "bigram")},
        lambda d: d["ih"] - d["bigram"], B,
    )
    return {
        "uniform_nll": oracles.uniform_nll(),
        "losses": losses,
        "G_ih": g_ih,
        "F_penalty_ih_minus_bigram": {"mean": f_pen[0], "ci95": [f_pen[1], f_pen[2]]},
        "lam_ih_by_class": {c: float(v) for c, v in zip(g.CLASSES, arr["lam_ih"])},
        "mask_positions_per_seq": {m: float(mk.sum(1).mean()) for m, mk in masks_.items()},
    }


def phase_oracles(force: bool = False, **_) -> dict:
    """Compute data-only reference numbers on the validation split (frozen in the preregistration)."""
    out_path = ORACLES / "val.json"
    if out_path.exists() and not force:
        log.info("oracles already computed: %s", out_path)
        return json.loads(out_path.read_text(encoding="utf-8"))
    arr = oracle_arrays("val")
    ORACLES.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ORACLES / "val_arrays.npz", **arr)  # gitignored, regenerable cache
    summary = summarize_oracles(arr)
    log.info("val oracle L_E: bigram=%.4f bayes=%.4f ih=%.4f | G_ih=%.4f",
             summary["losses"]["bigram"]["E"]["mean"], summary["losses"]["bayes"]["E"]["mean"],
             summary["losses"]["ih"]["E"]["mean"], summary["G_ih"]["mean"])
    _write_json(out_path, summary)
    return summary
