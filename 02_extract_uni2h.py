#!/usr/bin/env python3
"""UNI2-h tile embeddings from original-RGB HDF5 shards.

Input: HDF5 shards of 224 px RGB tiles at 0.5 um/px -- images (N, 224, 224, 3) uint8 NHWC.
Output: one HDF5 file per shard, same name -- embeddings (N, 1536) float16, field_uid (N,).
Use: python 02_extract_uni2h.py --rgb-dir RGB_DIR --out-dir OUT_DIR --model-dir MODEL_DIR
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import timm
import torch
from PIL import Image
from torchvision import transforms

# UNI2-h: ViT-g/14, 24 blocks, 24 heads, 8 register tokens, SwiGLUPacked MLP.
EMBED_DIM = 1536
IMAGE_SIZE = 224
PATCH_SIZE = 14
DEPTH = 24
NUM_HEADS = 24
INIT_VALUES = 1e-5
MLP_RATIO = 2.66667 * 2
NUM_REG_TOKENS = 8
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
TORCH_DTYPE = torch.float16
STORAGE_DTYPE = np.float16
DEFAULT_BATCH_SIZE = 2


def decode(value: object) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def build_transform() -> transforms.Compose:
    return transforms.Compose((
        transforms.Resize(IMAGE_SIZE),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ))


def read_metadata(path: Path) -> tuple[int, list[str]]:
    """Return tile count and field UIDs for one input shard."""
    with h5py.File(path, "r") as source:
        return int(source["images"].shape[0]), [decode(v) for v in source["field_uid"][:]]


def load_model(model_dir: Path, device: torch.device):
    """Rebuild vit_giant_patch14 + UNI2-h head and load the released weights."""
    model = timm.create_model(
        "vit_giant_patch14_224",
        pretrained=False,
        img_size=IMAGE_SIZE,
        patch_size=PATCH_SIZE,
        depth=DEPTH,
        num_heads=NUM_HEADS,
        init_values=INIT_VALUES,
        embed_dim=EMBED_DIM,
        mlp_ratio=MLP_RATIO,
        num_classes=0,
        no_embed_class=True,
        mlp_layer=timm.layers.SwiGLUPacked,
        act_layer=torch.nn.SiLU,
        reg_tokens=NUM_REG_TOKENS,
        dynamic_img_size=True,
    )
    state = torch.load(model_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


def encode(batch: list[np.ndarray], model, transform, device: torch.device) -> np.ndarray:
    """Encode RGB uint8 tiles into an (len(batch), EMBED_DIM) fp16 array."""
    tensors = [transform(Image.fromarray(image, mode="RGB")) for image in batch]
    tensor = torch.stack(tensors).to(device)
    with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=TORCH_DTYPE):
        result = model(tensor)
    if isinstance(result, (list, tuple)):
        result = result[0]
    return result.float().cpu().numpy().astype(STORAGE_DTYPE)


def extract_shard(source_path: Path, output_path: Path, model, transform, device: torch.device,
                  batch_size: int) -> int:
    """Encode every tile of one shard and write the embedding HDF5 file."""
    count, field_uid = read_metadata(source_path)
    with h5py.File(source_path, "r") as source, h5py.File(output_path, "w") as output:
        embeddings = output.create_dataset("embeddings", shape=(count, EMBED_DIM),
                                           dtype=STORAGE_DTYPE, compression="lzf")
        output.create_dataset("field_uid", data=field_uid,
                              dtype=h5py.string_dtype(encoding="utf-8"))
        for start in range(0, count, batch_size):
            stop = min(start + batch_size, count)
            batch = [np.asarray(image, dtype=np.uint8) for image in source["images"][start:stop]]
            embeddings[start:stop] = encode(batch, model, transform, device)
        output.attrs.update({"embedding_dim": EMBED_DIM, "image_size": IMAGE_SIZE})
    return count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rgb-dir", type=Path, required=True, help="input RGB HDF5 shards")
    parser.add_argument("--out-dir", type=Path, required=True, help="embedding HDF5 shards")
    parser.add_argument("--model-dir", type=Path, required=True,
                        help="/path/to/uni2h_weights containing pytorch_model.bin")
    parser.add_argument("--pattern", default="*.h5", help="input shard glob")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                        help="tiles per forward pass (ViT-g at 224 px: keep this small)")
    parser.add_argument("--gpu", type=int, default=0, help="CUDA device index")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    model, transform = load_model(args.model_dir, device), build_transform()
    paths = sorted(args.rgb_dir.glob(args.pattern))
    if not paths:
        raise RuntimeError(
            f"no input shards matched --pattern {args.pattern!r} in {args.rgb_dir}; "
            "check --pattern or the input directory")
    for source_path in paths:
        count = extract_shard(source_path, args.out_dir / source_path.name, model, transform,
                              device, args.batch_size)
        print(f"{source_path.name} tiles={count}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
