#!/usr/bin/env python3
"""HoVer-Net nuclear instance maps for every 224 px RGB tile.

Four overlapping 164 px valid windows per tile are fused inside that tile only; HV-energy
watershed turns the fused NP/HV maps into a uint32 instance map and a per-nucleus table.
Input: RGB shards (images N x 224 x 224 x 3 uint8). Output: one HDF5 per shard holding
inst_map (N, 224, 224) uint32 plus that table.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import cv2
import h5py
import numpy as np
import scipy.ndimage as ndi
import torch
from scipy.special import softmax
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

TILE, WINDOW, VALID = 224, 256, 164     # tile px, network input px, valid region px
PAD = (WINDOW - VALID) // 2
ORIGINS = ((0, 0), (0, TILE - VALID), (TILE - VALID, 0), (TILE - VALID, TILE - VALID))
NP_THRESHOLD, PEAK_MIN_DISTANCE, DEFAULT_TILE_BATCH = 0.5, 4, 8   # prob, spacing px, tiles/pass
ENERGY_SOBEL_KSIZE, ENERGY_MEDIAN_SIZE, ENERGY_WEIGHT = 13, 21, 3.0  # HV border energy
TYPE_NAMES = ("background", "tumor", "inflammatory", "connective", "necrotic", "non_neoplastic")
META_COLUMNS = ("field_uid", "group", "patient_root", "slide", "wsi_path",
                "level0_bounds", "polygon_coverage")

def load_model(source: Path, checkpoint: Path, device: torch.device):
    """Import the HoVer-Net definition from a local file and load its weights."""
    module = importlib.util.module_from_spec(
        importlib.util.spec_from_file_location("hovernet_architecture", source))
    module.__spec__.loader.exec_module(module)
    model = module.HoVerNet(num_types=len(TYPE_NAMES), mode="fast")
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=True)
    torch.nn.Module.to(model, device=device)   # stays un-wrapped on the assigned GPU
    return model.eval()

def crop_patch(image: np.ndarray, y0: int, x0: int) -> np.ndarray:
    """Cut a 256 px window around a 164 px valid region, padding with white."""
    patch, left, top = np.full((WINDOW, WINDOW, 3), 255, np.uint8), x0 - PAD, y0 - PAD
    x1, y1, x2, y2 = max(0, left), max(0, top), min(TILE, left + WINDOW), min(TILE, top + WINDOW)
    patch[y1 - top:y2 - top, x1 - left:x2 - left] = image[y1:y2, x1:x2]
    return patch

def label_instances(np_logits: np.ndarray, hv_map: np.ndarray, min_size: int) -> np.ndarray:
    """Turn NP/HV maps into a uint32 instance map with watershed on HV energy."""
    mask = softmax(np_logits.astype(np.float32), axis=-1)[..., 1] >= NP_THRESHOLD
    sh = cv2.Sobel(hv_map[..., 0], cv2.CV_64F, 1, 0, ksize=ENERGY_SOBEL_KSIZE)
    sv = cv2.Sobel(hv_map[..., 1], cv2.CV_64F, 0, 1, ksize=ENERGY_SOBEL_KSIZE)
    for arr in (sh, sv):
        p999 = np.percentile(np.abs(arr), 99.9)
        arr[:] = 1 - (np.clip(arr / p999, -1, 1) + 1) / 2 if p999 > 0 else arr
    energy = 0.5 * (sh + sv)
    energy = np.clip(energy - ndi.median_filter(energy, size=ENERGY_MEDIAN_SIZE), 0.0, None)
    distance = ndi.distance_transform_edt(mask)
    distance[energy > 0] *= 1 + energy[energy > 0] * ENERGY_WEIGHT
    coords = peak_local_max(distance, min_distance=PEAK_MIN_DISTANCE, exclude_border=False)
    if len(coords) > 0:
        markers = np.zeros(distance.shape, dtype=np.int32)
        markers[coords[:, 0], coords[:, 1]] = np.arange(1, len(coords) + 1, dtype=np.int32)
        labels = watershed(-distance, markers, mask=mask)
    else:
        labels, _ = ndi.label(mask)
    keep = np.bincount(labels.ravel()) >= max(min_size, 1)
    keep[0] = False                             # background is never an instance
    remap = np.zeros(keep.size, dtype=np.uint32)
    remap[keep] = np.arange(1, int(keep.sum()) + 1, dtype=np.uint32)
    return remap[labels]

def summarize_instances(inst_map, np_logits, tp_logits) -> dict[str, np.ndarray]:
    """Per-nucleus table: bounding box, centroid, area and mean class probabilities."""
    objects = ndi.find_objects(inst_map)
    present = np.asarray([key + 1 for key, obj in enumerate(objects) if obj is not None], np.int64)
    flat = inst_map.ravel()
    areas = np.bincount(flat)[present].astype(np.float64)
    # mean TP logits over each nucleus, then softmax across the six classes
    totals = np.stack([np.bincount(flat, weights=tp_logits[..., k].ravel())
                       for k in range(len(TYPE_NAMES))], axis=1)
    logits = (totals[present] / areas[:, None]).astype(np.float32)
    probs = softmax(logits, axis=-1).astype(np.float32)
    np_prob = softmax(np_logits.astype(np.float32), axis=-1)[..., 1]
    np_means = np.bincount(flat, weights=np_prob.ravel())[present] / areas
    boxes = np.asarray([[o[0].start, o[0].stop, o[1].start, o[1].stop]
                        for o in (objects[i - 1] for i in present)], np.int32).reshape(-1, 4)
    centres = np.asarray(ndi.center_of_mass(inst_map > 0, inst_map, present), np.float32)
    return {"inst_ids": present.astype(np.uint32), "bboxes": boxes,
            "areas": areas.astype(np.uint32), "centroids": centres.reshape(-1, 2),
            "pred_type": probs.argmax(axis=1).astype(np.uint8), "pred_type_prob": probs.max(axis=1),
            "tumor_prob": probs[:, 1], "type_probs": probs, "type_logits": logits,
            "nucleus_prob_mean": np_means.astype(np.float32)}

def infer_batch(model, images: np.ndarray, device: torch.device, min_size: int):
    """Run the four per-tile windows, fuse them per tile, return maps and tables."""
    patches = np.stack([crop_patch(image, y, x) for image in images for y, x in ORIGINS])
    tensor = torch.from_numpy(patches).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
    with torch.inference_mode():
        prediction = model(tensor)
    # (batch * 4, C, VALID, VALID) -> (batch * 4, VALID, VALID, C)
    outputs = {key: prediction[key].detach().cpu().numpy().transpose(0, 2, 3, 1)
               for key in ("np", "hv", "tp")}
    maps, tables = [], []
    for tile in range(len(images)):
        full = {key: np.zeros((TILE, TILE, w))
                for key, w in (("np", 2), ("hv", 2), ("tp", len(TYPE_NAMES)))}
        count = np.zeros((TILE, TILE, 1))
        for window, (y, x) in enumerate(ORIGINS):
            region, index = (slice(y, y + VALID), slice(x, x + VALID)), tile * 4 + window
            for key in full:
                full[key][region] += outputs[key][index]
            count[region] += 1
        full = {key: value.astype(np.float32) / count for key, value in full.items()}
        inst_map = label_instances(full["np"], full["hv"], min_size)
        maps.append(inst_map)
        tables.append(summarize_instances(inst_map, full["np"], full["tp"]))
    return maps, tables

def read_shard(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Read one RGB shard and the per-tile metadata the output carries along."""
    with h5py.File(path, "r") as source:
        images = np.asarray(source["images"][:], dtype=np.uint8)
        start = int(source.attrs["field_start"])
        meta = {"field_index": np.arange(start, start + len(images)),
                "source_row": np.arange(len(images))}
        meta.update({name: np.asarray(source[name][:]) for name in META_COLUMNS})
    return images, meta

def write_shard(path: Path, source_path: Path, meta: dict, maps, tables) -> None:
    """Write one instance-map shard: maps, tile index and the per-nucleus table."""
    with h5py.File(path, "w") as output:
        output.attrs.update({"source_rgb_shard": source_path.name, "tile_size": TILE,
                             "window_size": WINDOW, "valid_region": VALID,
                             "valid_region_origins": str(ORIGINS)})
        output.create_dataset("inst_map", data=np.stack(maps).astype(np.uint32),
                              chunks=(1, TILE, TILE), compression="lzf")
        for name, values in meta.items():
            output.create_dataset(name, data=values)
        output.create_dataset("n_instances", data=np.asarray([len(t["areas"]) for t in tables]))
        tile_rows = np.repeat(np.arange(len(tables)), [len(t["areas"]) for t in tables])
        output.create_dataset("instance_tile_row", data=tile_rows.astype(np.uint32))
        for name in tables[0]:
            output.create_dataset(name, data=np.concatenate([t[name] for t in tables]))

def process_shard(source_path: Path, destination: Path, model, device, tile_batch, min_size):
    """Run every tile of one shard in batches and write its instance-map shard."""
    images, meta = read_shard(source_path)
    results = [infer_batch(model, images[s:s + tile_batch], device, min_size)
               for s in range(0, len(images), tile_batch)]
    write_shard(destination, source_path, meta, [m for batch, _ in results for m in batch],
                [t for _, batch_tables in results for t in batch_tables])

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rgb-dir", type=Path, required=True, help="RGB HDF5 shards")
    parser.add_argument("--out-dir", type=Path, required=True, help="instance-map shards")
    parser.add_argument("--checkpoint", type=Path, required=True, help="HoVer-Net .pth")
    parser.add_argument("--hovernet-source", type=Path, required=True, help="/path/to/hovernet.py")
    parser.add_argument("--pattern", default="*.h5", help="input shard glob")
    parser.add_argument("--gpu", type=int, default=0, help="CUDA device index")
    parser.add_argument("--tile-batch", type=int, default=DEFAULT_TILE_BATCH)
    parser.add_argument("--min-size", type=int, default=1, help="minimum area, px")
    args = parser.parse_args()
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(args.hovernet_source, args.checkpoint, device)
    paths = sorted(args.rgb_dir.glob(args.pattern))
    if not paths:
        raise RuntimeError(
            f"no input shards matched --pattern {args.pattern!r} in {args.rgb_dir}; "
            "check --pattern or the input directory")
    for index, source in enumerate(paths, start=1):
        process_shard(source, args.out_dir / source.name, model, device, args.tile_batch,
                      args.min_size)
        print(f"shard={index} {source.name} done", flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
