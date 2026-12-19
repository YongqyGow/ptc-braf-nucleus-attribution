#!/usr/bin/env python3
"""LEMON nuclear representations: fixed-scale overlapping windows per nucleus.

Each nucleus gets 40 x 40 px windows on a fixed 0.25 um/px lattice aligned to its centroid: the
centroid feature plus an area-weighted fusion where every mask pixel counts exactly once
(sum_w window_embedding_w * weight_w, sum_w weight_w = 1). Input: nucleus CSV (wsi_path, slide,
group, inst_id, centroid, level0 geometry). Output: one slide_<id>.h5 per slide in --out-dir.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import openslide
import pandas as pd
from PIL import Image

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "4")

TILE, TARGET_MPP, WINDOW, STRIDE = 224, 0.25, 40, 20   # px, um/px, px (10 um), px (50% overlap)
EMBED_DIM = 384                                          # LEMON ViT-S/8 output width

def read_window(slide, top_left: np.ndarray, mpp: np.ndarray):
    """Read one 10 um window at level 0 and resample it to WINDOW x WINDOW."""
    extent = WINDOW * TARGET_MPP / mpp
    low, high = np.floor(top_left).astype(int) - 3, np.ceil(top_left + extent).astype(int) + 3
    rgba = slide.read_region(tuple(low), 0, tuple(high - low))
    white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    rgb = Image.alpha_composite(white, rgba)
    ext = ((WINDOW, WINDOW), Image.Transform.EXTENT,
           (*tuple(top_left - low), *tuple(top_left + extent - low)), Image.Resampling.BICUBIC)
    array = np.asarray(rgb.convert("RGB").transform(*ext), np.uint8)
    alpha = np.asarray(rgba.getchannel("A").transform(*ext))
    edge = int(np.any(top_left < 0) or np.any(top_left + extent > slide.dimensions))
    return array, (int(np.sum(alpha < 255)), int(np.sum(alpha == 0)), edge)

def raster_plan(mask: np.ndarray, origin: np.ndarray, pitch: np.ndarray, mpp: np.ndarray,
                centroid: np.ndarray) -> dict[str, np.ndarray]:
    """Map a 224 px nucleus mask onto the fixed 0.25 um/px lattice; returns windows + weights."""
    yy, xx = np.nonzero(mask)
    origin, step = np.asarray(origin, float), TARGET_MPP / np.asarray(mpp, float)
    centre = origin + (np.asarray(centroid, float) + 0.5) * np.asarray(pitch, float)
    primary = centre - (WINDOW / 2.0) / np.asarray(mpp, float)
    low = origin + np.asarray([xx.min(), yy.min()], float) * pitch
    high = origin + np.asarray([xx.max() + 1, yy.max() + 1], float) * pitch
    gmin = np.floor((low - primary) / step).astype(int)
    gmax = np.ceil((high - primary) / step).astype(int)
    gx, gy = np.arange(gmin[0], gmax[0]), np.arange(gmin[1], gmax[1])
    sx = np.floor((primary[0] + (gx + 0.5) * step[0] - origin[0]) / pitch[0]).astype(int)
    sy = np.floor((primary[1] + (gy + 0.5) * step[1] - origin[1]) / pitch[1]).astype(int)
    valid_x, valid_y = (sx >= 0) & (sx < TILE), (sy >= 0) & (sy < TILE)
    raster = mask[np.clip(sy, 0, TILE - 1)[:, None], np.clip(sx, 0, TILE - 1)[None, :]]
    raster &= valid_y[:, None] & valid_x[None, :]
    py, px = np.nonzero(raster)
    mx, my = gx[px], gy[py]
    kmin = np.minimum(0, np.floor(gmin / STRIDE).astype(int))
    kmax = np.maximum(0, np.ceil((gmax - WINDOW) / STRIDE).astype(int))
    offsets = [(0, 0)] + [(kx * STRIDE, ky * STRIDE) for ky in range(kmin[1], kmax[1] + 1)
                          for kx in range(kmin[0], kmax[0] + 1) if kx or ky]
    membership = [(mx >= ox) & (mx < ox + WINDOW) & (my >= oy) & (my < oy + WINDOW)
                  for ox, oy in offsets]
    keep = [bool(inside.any()) or offset == (0, 0) for offset, inside in zip(offsets, membership)]
    kept, membership = [o for o, k in zip(offsets, keep) if k], np.asarray(
        [m for m, k in zip(membership, keep) if k])
    # Each pixel is split over the windows containing it, so every pixel counts once.
    weights = (membership / membership.sum(0)).sum(1) / len(mx)
    offsets = np.asarray(kept, dtype=np.int16)
    return {"centre": centre, "primary": primary, "step": step, "offsets": offsets,
            "top_left": primary[None, :] + offsets * step, "weights": weights,
            "mask_pixels": int(len(mx))}

def torch_setup():
    """Deterministic fp32 inference: LEMON features must be bit-reproducible."""
    import torch
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    return torch

def load_model(lemon_dir: Path, gpu: int):
    """Build LEMON (ViT-S/8, 384-d) from the official repo helpers and load the weights."""
    torch = torch_setup()
    sys.path.insert(0, str(lemon_dir))
    import model as official
    import vits

    net = vits.vits8(img_size=WINDOW, num_classes=0)
    state = torch.load(lemon_dir / "lemon.pth.tar", map_location="cpu", weights_only=True)
    net.load_state_dict(official._clean_moco_state_dict(state["state_dict"], "head"), strict=True)
    net = net.eval().float().to(f"cuda:{gpu}")
    stats = json.loads((lemon_dir / "mean_std.json").read_text())
    mean, std = (torch.tensor(stats[k], dtype=torch.float32, device=f"cuda:{gpu}")[None, :, None, None]
                 for k in ("mean", "std"))
    return net, mean, std

def infer(arrays: np.ndarray, net, mean, std, batch: int) -> np.ndarray:
    """Encode (N, 40, 40, 3) uint8 windows to (N, 384) float32."""
    import torch
    with torch.inference_mode():
        out = []
        for start in range(0, len(arrays), batch):
            x = torch.from_numpy(np.ascontiguousarray(arrays[start:start + batch].transpose(0, 3, 1, 2)))
            out.append(net((x.to(mean.device, dtype=torch.float32) / 255.0 - mean) / std))
    return torch.cat(out).float().cpu().numpy().astype(np.float32)

def write_slide(path: Path, rows, slide_name: str, slide_id: int, plans: list[dict],
                starts: np.ndarray, counts: np.ndarray, tops: np.ndarray, weights: np.ndarray,
                embeddings: np.ndarray, padding: np.ndarray) -> None:
    """Fuse window features per nucleus and write one slide."""
    blocks = [embeddings[int(s):int(s + c)].astype(np.float64) for s, c in zip(starts, counts)]
    centroid = np.stack([block[0] for block in blocks]).astype(np.float32)
    fused = np.stack([(b * weights[int(s):int(s + c), None]).sum(0) for b, s, c in
                      zip(blocks, starts, counts)]).astype(np.float32)  # pixels counted once
    arrays = {"source_index": rows.source_index.to_numpy(np.int64), "window_start": starts,
              "field_uid": rows.field_uid.to_numpy(), "group": rows.group.to_numpy(),
              "window_count": counts, "window_weight": weights, "window_embeddings": embeddings,
              "window_top_left_level0_xy": tops, "centroid_embeddings": centroid,
              "window_padding_counts": padding, "fused_embeddings": fused}
    with h5py.File(path, "w") as output:
        for name, data in arrays.items():
            output.create_dataset(name, data=data, compression="gzip",
                                  dtype=h5py.string_dtype() if name in ("field_uid", "group") else None)
        output.attrs.update({"slide": slide_name, "slide_id": slide_id,
                             "n_instances": len(plans), "n_windows": len(tops),
                             "target_mpp_um": TARGET_MPP, "window_px": WINDOW,
                             "stride_px": STRIDE, "embedding_dim": EMBED_DIM})

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--instance-manifest", type=Path, required=True, help="nucleus CSV")
    parser.add_argument("--lemon-dir", type=Path, required=True,
                        help="/path/to/lemon_repo (lemon.pth.tar + model.py + vits.py)")
    parser.add_argument("--out-dir", type=Path, required=True, help="per-slide HDF5 output")
    parser.add_argument("--gpu", type=int, default=0, help="CUDA device index")
    parser.add_argument("--batch", type=int, default=256, help="windows per forward pass")
    parser.add_argument("--threads", type=int, default=6, help="window reader threads")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    instances = pd.read_csv(args.instance_manifest)
    net, mean, std = load_model(args.lemon_dir, args.gpu)
    pool = ThreadPoolExecutor(max_workers=args.threads)
    for slide_id, slide_name in enumerate(sorted(instances.slide.unique())):
        rows = instances[instances.slide == slide_name].reset_index(drop=True)
        slide = openslide.OpenSlide(str(rows.wsi_path.iloc[0]))
        mpp = np.array([float(slide.properties["openslide.mpp-" + axis]) for axis in "xy"])
        plans: list[dict[str, np.ndarray]] = []
        for row in rows.itertuples():
            with h5py.File(str(row.hovernet_shard), "r") as hovernet:
                inst_map = np.asarray(hovernet["inst_map"][int(row.hovernet_row)], dtype=np.uint32)
            mask = inst_map == int(row.inst_id)
            origin = np.array([float(row.level0_x1), float(row.level0_y1)])
            pitch = float(slide.level_downsamples[int(row.level0_read_level)]) / TILE * np.array(
                [int(row.level0_read_w), int(row.level0_read_h)], float)
            centre = np.array([np.nonzero(mask)[1].mean(), np.nonzero(mask)[0].mean()])
            plans.append(raster_plan(mask, origin, pitch, mpp, centre))
        counts = np.array([len(plan["weights"]) for plan in plans], np.int64)
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        tops = np.concatenate([plan["top_left"] for plan in plans])
        weights = np.concatenate([plan["weights"] for plan in plans])
        arrays, padding = zip(*pool.map(lambda t: read_window(slide, t, mpp), tops))
        z = infer(np.stack(arrays), net, mean, std, args.batch)
        write_slide(args.out_dir / f"slide_{slide_id:03d}.h5", rows, slide_name, slide_id, plans,
                    starts, counts, tops, weights, z, np.asarray(padding, np.uint16))
        slide.close()
    pool.shutdown()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
