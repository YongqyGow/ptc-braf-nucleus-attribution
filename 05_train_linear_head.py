#!/usr/bin/env python3
"""Five-fold out-of-fold training of a linear head on tile embeddings.

One tile is one model input and one OOF prediction row: there is no ROI or WSI
bagging and no aggregation. Fold membership is inherited from the manifest
(``held_out_fold``); the five-fold split was made at the patient level, so all
tiles from a patient fall in the same fold. The head is a single
``torch.nn.Linear(1536, 1)`` on per-fold z-scored embeddings,
trained with AdamW and BCE-with-logits (30 epochs, batch 512, lr 3e-3, weight
decay 1e-4, gradient clipping 5.0, seed 20260806).

This one script covers both encoders (``--encoder gigapath|uni2h``); only the
embedding matrix and the recorded encoder name differ, the training recipe is
identical.

Input
-----
``--cache``         HDF5 embedding matrix: ``embeddings`` (N, 1536) and ``field_index`` (N,)
``--tile-manifest`` CSV, one row per tile, columns::

    field_index, tile_cache_row, group ("MU"/"WT"), held_out_fold, patient_root

Embedding rows are matched to manifest rows by ``field_index`` only;
``tile_cache_row`` just orders the manifest and the output table, and is not
assumed to agree with ``field_index`` ordering.

Output
------
``--out-dir``::

    checkpoints/fold_<k>.pt    linear weights + that fold's standardiser
    tile_oof.csv               every tile with its out-of-fold logit/score

Usage
-----
    python 05_train_linear_head.py --encoder gigapath \
        --cache /path/to/embeddings.h5 \
        --tile-manifest /path/to/tile_manifest.csv \
        --out-dir /path/to/oof_gigapath
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

EPOCHS = 30
BATCH_SIZE = 512
LEARNING_RATE = 3e-3
WEIGHT_DECAY = 1e-4
SEED = 20260806
GRAD_CLIP = 5.0
STD_FLOOR = 1e-6
EMBED_DIM = 1536
ENCODERS = ("gigapath", "uni2h")
ENCODER_NOTES = {"gigapath": "Prov-GigaPath ViT-g/14 tile encoder",
                 "uni2h": "UNI2-h ViT-g/14 tile encoder"}


def stable_seed(*parts: object) -> int:
    """Deterministic 32-bit seed from arbitrary parts, independent of PYTHONHASHSEED."""
    raw = "|".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") % (2**32 - 1)


def read_inputs(cache_path: Path, manifest_path: Path) -> tuple[np.ndarray, pd.DataFrame]:
    """Load the embedding matrix and align it with the tile manifest by ``field_index``.

    The manifest is kept in ``tile_cache_row`` order for the output table, while
    embedding rows are matched through ``field_index`` alone; no assumption is
    made that the two keys sort the tiles identically.
    """
    tiles = pd.read_csv(manifest_path).sort_values("tile_cache_row").reset_index(drop=True)
    if tiles.field_index.duplicated().any():
        raise ValueError("manifest has duplicate field_index")
    with h5py.File(cache_path, "r") as cache:
        fields = np.asarray(cache["field_index"][:], dtype=np.int64)
        embeddings = np.asarray(cache["embeddings"][:], dtype=np.float16)
    if embeddings.shape != (len(fields), EMBED_DIM):
        raise ValueError(f"embedding matrix shape {embeddings.shape}")
    cache_position = {int(field): position for position, field in enumerate(fields)}
    if len(cache_position) != len(fields):
        raise ValueError("embedding cache has duplicate field_index")
    manifest_fields = tiles.field_index.to_numpy(np.int64)
    missing = sorted(set(manifest_fields.tolist()) - cache_position.keys())
    if missing:
        raise ValueError(f"manifest field_index absent from embedding cache: {missing[:5]}")
    rows = np.asarray([cache_position[int(field)] for field in manifest_fields], dtype=np.int64)
    return embeddings[rows], tiles


def patient_fold_guard(tiles: pd.DataFrame) -> None:
    """Raise if one ``patient_root`` appears in more than one ``held_out_fold``."""
    spans = tiles.groupby("patient_root").held_out_fold.nunique()
    if int(spans.max()) > 1:
        offenders = spans[spans > 1].index.tolist()
        raise ValueError(f"patient_root spans more than one fold: {offenders}")


def fit_fold(embeddings: np.ndarray, labels: np.ndarray, train: np.ndarray, test: np.ndarray,
             fold: int, device: torch.device) -> tuple[np.ndarray, dict[str, object]]:
    """Train one fold on standardized embeddings and return held-out logits."""
    mean = embeddings[train].astype(np.float32).mean(axis=0)
    std = embeddings[train].astype(np.float32).std(axis=0)
    std[std < STD_FLOOR] = 1.0
    torch.manual_seed(stable_seed(SEED, fold, "linear_tile_model"))
    model = torch.nn.Linear(EMBED_DIM, 1, bias=True, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    mean_t = torch.as_tensor(mean, device=device)
    std_t = torch.as_tensor(std, device=device)
    rng = np.random.default_rng(stable_seed(SEED, fold, "tile_epoch_order"))
    for _ in range(EPOCHS):
        model.train()
        order = rng.permutation(train)
        for start in range(0, len(order), BATCH_SIZE):
            take = order[start:start + BATCH_SIZE]
            values = torch.as_tensor(embeddings[take], dtype=torch.float32, device=device)
            targets = torch.as_tensor(labels[take], dtype=torch.float32, device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model((values - mean_t) / std_t).squeeze(1), targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
    model.eval()
    values = torch.as_tensor(embeddings[test], dtype=torch.float32, device=device)
    with torch.inference_mode():
        logits = model((values - mean_t) / std_t).squeeze(1).detach().cpu().numpy().astype(np.float32)
    checkpoint = {
        "model_state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
        "standardizer_mean": mean,
        "standardizer_std": std,
    }
    del model
    torch.cuda.empty_cache()
    return logits, checkpoint


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encoder", choices=ENCODERS, required=True,
                        help="which embedding cache is being trained")
    parser.add_argument("--cache", type=Path, required=True, help="HDF5 embedding matrix")
    parser.add_argument("--tile-manifest", type=Path, required=True, help="CSV with labels and folds")
    parser.add_argument("--out-dir", type=Path, required=True, help="directory for checkpoints and OOF logits")
    parser.add_argument("--gpu", type=int, default=0, help="CUDA device index")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for tile-level training")
    device = torch.device(f"cuda:{args.gpu}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "checkpoints").mkdir(exist_ok=True)

    embeddings, tiles = read_inputs(args.cache, args.tile_manifest)
    patient_fold_guard(tiles)
    labels = (tiles.group.to_numpy(dtype="U2") == "MU").astype(np.int8)
    folds = tiles.held_out_fold.to_numpy(dtype=np.int8)

    logits = np.full(len(tiles), np.nan, dtype=np.float32)
    for fold in sorted(np.unique(folds)):
        train = np.flatnonzero(folds != fold)
        test = np.flatnonzero(folds == fold)
        prediction, checkpoint = fit_fold(embeddings, labels, train, test, int(fold), device)
        logits[test] = prediction
        checkpoint.update({"encoder": args.encoder, "encoder_notes": ENCODER_NOTES[args.encoder],
                           "fold": int(fold)})
        torch.save(checkpoint, args.out_dir / "checkpoints" / f"fold_{int(fold)}.pt")
        print(f"fold={fold} train_tiles={len(train)} test_tiles={len(test)}", flush=True)

    tiles["tile_oof_mu_logit"] = logits
    tiles["tile_oof_mu_score"] = (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
    tiles.to_csv(args.out_dir / "tile_oof.csv", index=False)
    print(json.dumps({"encoder": args.encoder, "tiles": int(len(tiles))}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
