#!/usr/bin/env python3
"""Development cohort: does the tile MU-logit effect concentrate in tumour nuclei?

This script reads the ``label_aligned_effect_map`` already produced upstream by
``run_formal_p995_dense_occlusion.py``; it performs no occlusion or blurring
itself. Those maps already hold the label-aligned per-window effect
(``original_logit - perturbed_logit`` for MU, negated for WT), with NaN marking
ineligible windows. This script only takes the absolute value of each eligible
window effect::

    |effect_w| = abs(label_aligned_effect_map[w])

Regions are HoVer-Net nucleus pixels and the remaining tissue pixels (nucleus and
non-nuclear tissue); background windows are never scored. For compartment c with
per-window area fraction f_wc over the eligible windows::

    raw_c        = sum_w(|effect_w| * f_wc)
    normalized_c = raw_c / sum_w(f_wc)

Raw is the total absolute compartment contribution, normalized the contribution
per unit compartment area. The two compartments sit on the same tiles, so they
are compared within tile: for each metric the per-tile tumor-nucleus and
outside-tumor-nucleus values are paired and tested with a paired two-sided
Wilcoxon signed-rank test, with Holm correction across the two planned metrics
(raw and area-normalized contribution); the W statistic is the smaller of the
positive and negative signed-rank sums.

Inputs are ``shard_*/dense_maps.h5`` (``field_index``, ``label_aligned_effect_map``
(n, 53, 53), NaN = ineligible), ``shard_*/spatial_maps.h5`` (``nucleus_fraction_map``,
``non_nuclear_tissue_fraction_map``) and ``shard_*/tiles.csv`` below ``--dense-dir``
/ ``--spatial-dir``; outputs below ``--out-dir``::

    compartment_discrimination_by_tile.csv     per-tile raw/normalized metrics
    compartment_discrimination_statistics.csv  the two planned paired tests
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from scipy import stats

COMPARTMENTS = ("nucleus", "non_nuclear_tissue")
METRICS = ("absolute_raw", "absolute_area_normalized")
TUMOR = "tumor_nuclei"
OUTSIDE = "outside_tumor_nuclei"
COLUMNS = ("metric", "n_tiles", "median_tumor_nuclei", "median_outside_tumor_nuclei",
           "median_difference_tumor_minus_outside", "wilcoxon_w", "p_raw", "p_holm_2",
           "significance")


def read_tile_rows(spatial_dir: Path) -> list[dict[str, str]]:
    """Concatenate per-shard tile tables into one list of tile rows."""
    rows: list[dict[str, str]] = []
    for path in sorted((spatial_dir / "chunks").glob("shard_*/tiles.csv")):
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def holm(values: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjustment, monotone and capped at 1."""
    order = np.argsort(np.asarray(values, dtype=np.float64))
    adjusted = np.zeros(len(values), dtype=np.float64)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, float(values[index]) * (len(values) - rank))
        adjusted[index] = min(running, 1.0)
    return adjusted.tolist()


def significance(values: list[float]) -> list[str]:
    """HTEST star notation on the input order: **** <1e-4, *** <1e-3, ** <1e-2, * <0.05."""
    return ["****" if value < 1e-4 else "***" if value < 1e-3 else "**" if value < 1e-2
            else "*" if value < 0.05 else "ns" for value in values]


def collect(dense_dir: Path, spatial_dir: Path, rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Sum absolute window effects weighted by compartment area, per tile and compartment."""
    by_field = {int(row["field_index"]): row for row in rows}
    output: list[dict[str, Any]] = []
    for spatial_path in sorted((spatial_dir.resolve() / "chunks").glob("shard_*/spatial_maps.h5")):
        dense_path = dense_dir.resolve() / "chunks" / spatial_path.parent.name / "dense_maps.h5"
        with h5py.File(dense_path, "r") as dense, h5py.File(spatial_path, "r") as spatial:
            fields = np.asarray(dense["field_index"][:], dtype=np.int64)
            effects = np.asarray(dense["label_aligned_effect_map"][:], dtype=np.float32)
            fractions = {name: np.asarray(spatial[f"{name}_fraction_map"][:], dtype=np.float32)
                         for name in COMPARTMENTS}
            for position, field_value in enumerate(fields):
                row = by_field[int(field_value)]
                eligible = np.isfinite(effects[position])
                delta = np.abs(effects[position][eligible]).astype(np.float64)
                values: dict[str, Any] = {
                    "field_index": int(field_value), "tile_cache_row": int(row["tile_cache_row"]),
                    "field_uid": row["field_uid"], "group": row["group"],
                    "held_out_fold": int(row["held_out_fold"]), "eligible_regions": int(eligible.sum()),
                }
                for name in COMPARTMENTS:
                    area = fractions[name][position][eligible].astype(np.float64)
                    raw = float(np.sum(delta * area, dtype=np.float64))
                    values[f"{name}_area_sum"] = float(area.sum(dtype=np.float64))
                    values[f"{name}_absolute_raw"] = raw
                    values[f"{name}_absolute_area_normalized"] = raw / values[f"{name}_area_sum"]
                output.append(values)
    output.sort(key=lambda row: int(row["tile_cache_row"]))
    return output


def statistic_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run the two planned paired within-tile signed-rank tests and Holm-correct them."""
    result: list[dict[str, Any]] = []
    raw_p: list[float] = []
    for metric in METRICS:
        tumor_column, outside_column = (f"{name}_{metric}" for name in COMPARTMENTS)
        tumor = np.asarray([float(row[tumor_column]) for row in rows], dtype=np.float64)
        outside = np.asarray([float(row[outside_column]) for row in rows], dtype=np.float64)
        test = stats.wilcoxon(tumor, outside, alternative="two-sided", method="auto")
        result.append({"metric": metric, "n_tiles": len(rows),
                       "median_tumor_nuclei": float(np.median(tumor)),
                       "median_outside_tumor_nuclei": float(np.median(outside)),
                       "median_difference_tumor_minus_outside": float(np.median(tumor - outside)),
                       "wilcoxon_w": float(test.statistic), "p_raw": float(test.pvalue)})
        raw_p.append(float(test.pvalue))
    for record, p_value in zip(result, holm(raw_p)):
        record["p_holm_2"] = p_value
    for record, stars in zip(result, significance([record["p_holm_2"] for record in result])):
        record["significance"] = stars
    return [{key: record[key] for key in COLUMNS} for record in result]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dense-dir", type=Path, required=True, help="perturbation effect maps")
    parser.add_argument("--spatial-dir", type=Path, required=True, help="compartment fraction maps + tiles.csv")
    parser.add_argument("--out-dir", type=Path, required=True, help="directory for the two CSV files")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    values = collect(args.dense_dir, args.spatial_dir, read_tile_rows(args.spatial_dir.resolve()))
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    for name, records in (("compartment_discrimination_by_tile.csv", values),
                          ("compartment_discrimination_statistics.csv", statistic_rows(values))):
        with (out / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]), extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records)
    print(f"tiles={len(values)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
