#!/usr/bin/env python3
"""Prov-GigaPath tile embeddings from original-RGB HDF5 shards.

Input: HDF5 shards of 224 px RGB tiles -- images (N, 224, 224, 3) uint8 NHWC, field_uid (N,).
Output: one HDF5 file per shard, same name -- embeddings (N, 1536) float16, field_uid (N,).
Use: python 01_extract_gigapath.py --rgb-dir RGB_DIR --out-dir OUT_DIR --model-dir MODEL_DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import timm
import torch

EMBED_DIM = 1536                # Prov-GigaPath ViT-g/14 head width
IMAGE_SIZE = 224                # tile px, network input
MEAN = (0.485, 0.456, 0.406)    # ImageNet RGB statistics
STD = (0.229, 0.224, 0.225)
STORAGE_DTYPE = np.float16
DEFAULT_BATCH_SIZE = 8


def decode(value: object) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def shard_paths(input_dir: Path, pattern: str) -> list[Path]:
    """Sorted list of input RGB shards matching the glob pattern."""
    return sorted(input_dir.glob(pattern))


def read_metadata(path: Path) -> tuple[int, list[str]]:
    """Return tile count and field UIDs for one input shard."""
    with h5py.File(path, "r") as source:
        count = int(source["images"].shape[0])
        field_uid = [decode(value) for value in source["field_uid"][:]]
    return count, field_uid


def load_model(model_dir: Path, device: torch.device):
    """Build the timm architecture from the checkpoint config and load its weights."""
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    model = timm.create_model(
        model_name=config["architecture"],
        pretrained=False,
        checkpoint_path=str(model_dir / "pytorch_model.bin"),
        **config.get("model_args", {}),
    )
    return model.eval().to(device=device, dtype=torch.float16)


def tensor_from_rgb(images: np.ndarray, device: torch.device, mean: torch.Tensor,
                    std: torch.Tensor) -> torch.Tensor:
    """NHWC uint8 RGB -> NCHW fp16, normalised in fp32 before the cast."""
    inputs = torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2)
    inputs = inputs.to(device=device, dtype=torch.float32)
    inputs.div_(255.0).sub_(mean).div_(std)
    return inputs.to(dtype=torch.float16)


def extract_shard(source_path: Path, output_path: Path, model, device: torch.device,
                  batch_size: int, mean: torch.Tensor, std: torch.Tensor) -> int:
    """Encode every tile of one shard and write the embedding HDF5 file."""
    count, field_uid = read_metadata(source_path)
    with h5py.File(source_path, "r") as source, h5py.File(output_path, "w") as output:
        embeddings = output.create_dataset("embeddings", shape=(count, EMBED_DIM),
                                           dtype=STORAGE_DTYPE,
                                           chunks=(min(batch_size, count), EMBED_DIM))
        output.create_dataset("field_uid", data=field_uid,
                              dtype=h5py.string_dtype(encoding="utf-8"))
        with torch.inference_mode():
            for start in range(0, count, batch_size):
                stop = min(start + batch_size, count)
                features = model(tensor_from_rgb(source["images"][start:stop], device, mean, std))
                embeddings[start:stop] = features.float().cpu().numpy().astype(STORAGE_DTYPE)
        output.attrs.update({"embedding_dim": EMBED_DIM, "image_size": IMAGE_SIZE})
    return count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rgb-dir", type=Path, required=True, help="input RGB HDF5 shards")
    parser.add_argument("--out-dir", type=Path, required=True, help="embedding HDF5 shards")
    parser.add_argument("--model-dir", type=Path, required=True,
                        help="/path/to/prov-gigapath (config.json + pytorch_model.bin)")
    parser.add_argument("--pattern", default="*.h5", help="input shard glob")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--gpu", type=int, default=0, help="CUDA device index")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(args.model_dir, device)
    mean = torch.tensor(MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    paths = shard_paths(args.rgb_dir, args.pattern)
    if not paths:
        raise RuntimeError(
            f"no input shards matched --pattern {args.pattern!r} in {args.rgb_dir}; "
            "check --pattern or the input directory")
    total = 0
    for ordinal, source_path in enumerate(paths, start=1):
        count = extract_shard(source_path, args.out_dir / source_path.name, model, device,
                              args.batch_size, mean, std)
        total += count
        print(f"shard={ordinal}/{len(paths)} {source_path.name} tiles={count}", flush=True)
    print(f"done tiles={total}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
