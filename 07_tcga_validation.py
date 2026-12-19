#!/usr/bin/env python3
"""TCGA external validation: score TCGA V600E tiles with frozen development cohort heads.

No TCGA label participates in fitting. The five development cohort out-of-fold
linear heads are applied as a frozen ensemble: every head z-scores the embedding
with its own training-fold statistics and contributes one logit; the tile score
is the sigmoid of the mean logit, i.e. a mean-logit ensemble. Every row stays
one independent tile and is then pooled for ROC-AUC, PR-AUC, Brier score and
10-bin expected calibration error.

Input
-----
``--embedding-dir`` HDF5 shards of GigaPath TCGA embeddings: ``embeddings`` (n, 1536)
float32/float16 plus ``field_index``, ``group`` ("MU"/"WT"), ``field_uid``, ``slide``,
``patient_root`` and ``v600e_analysis_label``. ``--head-dir`` holds the five
``fold_<k>.pt`` files written by 05_train_linear_head.py.

Output
------
``--out-dir/<shard>.h5`` per input shard::

    fold_logits       (n, 5) float32
    ensemble_mu_logit (n,)   float32   mean logit over the five heads
    ensemble_mu_score (n,)   float32   sigmoid of the mean logit
    + identity columns copied from the input

``--summary`` JSON with the pooled external metrics (ROC-AUC, PR-AUC, Brier, ECE).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

EMBED_DIM = 1536
EXPECTED_HEADS = 5
CALIBRATION_BINS = 10
COPY_COLUMNS = ("field_index", "source_rgb_row", "level0_bounds", "polygon_coverage")
TEXT_COLUMNS = ("field_uid", "group", "slide", "patient_root", "v600e_analysis_label")


def text(value: Any) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("utf-8")
    return str(value)


@dataclass(frozen=True)
class LinearHead:
    """One frozen fold head: linear weights plus that fold's standardiser."""

    fold: int
    weight: np.ndarray
    bias: np.ndarray
    mean: np.ndarray
    std: np.ndarray


def load_heads(directory: Path) -> list[LinearHead]:
    """Load the five development cohort OOF heads in fold order."""
    heads: list[LinearHead] = []
    for expected_fold, path in enumerate(sorted(directory.glob("fold_*.pt"))):
        value = torch.load(path, map_location="cpu", weights_only=False)
        heads.append(LinearHead(
            expected_fold,
            value["model_state_dict"]["weight"].detach().cpu().numpy().astype(np.float32),
            value["model_state_dict"]["bias"].detach().cpu().numpy().astype(np.float32),
            np.asarray(value["standardizer_mean"], dtype=np.float32),
            np.asarray(value["standardizer_std"], dtype=np.float32),
        ))
    return heads


def score_shard(source: Path, output: Path, heads: list[LinearHead], device: torch.device) -> int:
    """Score one embedding shard with the frozen mean-logit ensemble."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(source, "r") as input_handle, h5py.File(output, "w") as target:
        embeddings = np.asarray(input_handle["embeddings"][:], dtype=np.float32)
        values = torch.as_tensor(embeddings, dtype=torch.float32, device=device)
        logits: list[torch.Tensor] = []
        with torch.inference_mode():
            for head in heads:
                mean = torch.as_tensor(head.mean, device=device)
                std = torch.as_tensor(head.std, device=device)
                weight = torch.as_tensor(head.weight[0], device=device)
                bias = torch.as_tensor(head.bias[0], device=device)
                logits.append(((values - mean) / std).matmul(weight) + bias)
            fold_logits = torch.stack(logits, dim=1).detach().cpu().numpy().astype(np.float32)
        ensemble_logit = fold_logits.mean(axis=1)
        ensemble_score = 1.0 / (1.0 + np.exp(-ensemble_logit))

        target.create_dataset("fold_logits", data=fold_logits, dtype="f4", compression="lzf")
        target.create_dataset("ensemble_mu_logit", data=ensemble_logit, dtype="f4", compression="lzf")
        target.create_dataset("ensemble_mu_score", data=ensemble_score, dtype="f4", compression="lzf")
        for name in COPY_COLUMNS:
            if name in input_handle:
                target.create_dataset(name, data=input_handle[name][:], compression="lzf")
        strings = h5py.string_dtype(encoding="utf-8")
        for name in TEXT_COLUMNS:
            target.create_dataset(name, data=input_handle[name][:], dtype=strings)
    return len(embeddings)


def calibration(labels: np.ndarray, scores: np.ndarray, bins: int = CALIBRATION_BINS) -> tuple[float, float]:
    """Brier score and the 10-bin expected calibration error."""
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        selected = (scores >= lower) & (scores < upper if index < bins - 1 else scores <= upper)
        count = int(selected.sum())
        if count == 0:
            continue
        ece += count / len(scores) * abs(float(labels[selected].mean()) - float(scores[selected].mean()))
    return float(brier_score_loss(labels, scores)), float(ece)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embedding-dir", type=Path, required=True, help="TCGA tile embedding shards")
    parser.add_argument("--head-dir", type=Path, required=True, help="directory with fold_<k>.pt heads")
    parser.add_argument("--out-dir", type=Path, required=True, help="directory for per-shard scores")
    parser.add_argument("--summary", type=Path, required=True, help="pooled metrics JSON")
    parser.add_argument("--pattern", default="*.h5", help="embedding shard glob")
    parser.add_argument("--gpu", type=int, default=0, help="CUDA device index")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for external scoring")
    device = torch.device(f"cuda:{args.gpu}")

    heads = load_heads(args.head_dir.resolve())
    if len(heads) != EXPECTED_HEADS:
        raise ValueError(f"expected {EXPECTED_HEADS} fold heads, found {len(heads)}")
    input_paths = sorted(args.embedding_dir.resolve().glob(args.pattern))
    labels: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    for index, source in enumerate(input_paths, start=1):
        out = args.out_dir.resolve() / source.name
        n = score_shard(source, out, heads, device)
        with h5py.File(out, "r") as handle:
            group = np.asarray([text(value) for value in handle["group"][:]], dtype="U2")
            labels.append((group == "MU").astype(np.int8))
            scores.append(np.asarray(handle["ensemble_mu_score"][:], dtype=np.float32))
        print(f"scored {index}/{len(input_paths)} {source.name} tiles={n}", flush=True)

    y_true = np.concatenate(labels)
    y_score = np.concatenate(scores)
    brier, ece = calibration(y_true, y_score)
    summary = {
        "analysis_unit": "independent_tile",
        "frozen_model": "mean-logit ensemble of the development cohort OOF linear tile heads",
        "heads": len(heads),
        "tiles": int(len(y_true)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "brier_score": brier,
        "expected_calibration_error_10bin": ece,
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
