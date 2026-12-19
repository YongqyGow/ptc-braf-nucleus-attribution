# Deep Learning Localizes BRAF V600E-Associated Information to Tumor-Nucleus Regions in Papillary Thyroid Carcinoma

Prov-GigaPath and UNI2-h encode 224×224 px H&E tiles at 0.5 μm/px (112 × 112 μm) as 1536-dimensional vectors; a linear head gives tile-level BRAF V600E predictions, and occlusion attribution compares tumor nuclei with extranuclear tissue.

## Requirements

Python 3.9+ and a CUDA-capable GPU; install with `pip install -r requirements.txt`. Model weights (Prov-GigaPath, UNI2-h, HoVer-Net, LEMON) are not included; obtain them from their official sources.

## Pipeline

Run in order.

- `01_extract_gigapath.py` — Prov-GigaPath embeddings (N × 1536) from RGB tile HDF5 shards.
- `02_extract_uni2h.py` — UNI2-h embeddings (N × 1536) from the same shards.
- `03_run_hovernet.py` — HoVer-Net nuclear instance maps and a per-nucleus table per tile.
- `04_extract_lemon.py` — LEMON per-nucleus representations from the nucleus manifest.
- `05_train_linear_head.py` — five-fold out-of-fold linear head on frozen embeddings (AdamW, lr 0.003, weight decay 1e-4, 30 epochs, batch 512), split at the tile level.
- `06_hospital_attribution.py` — compartment contributions from precomputed occlusion effect maps and tissue-fraction maps; paired two-sided Wilcoxon signed-rank tests, Holm correction across the two metrics.
- `07_tcga_validation.py` — frozen five-fold classifier applied without refitting to TCGA-THCA tile embeddings; tile-level ROC-AUC and PR-AUC.

## Configuration

Paths and weight directories are command-line arguments (`python <script> --help`); `config.example.yaml` records the expected inputs and fixed analysis constants for reference.

## Notes

- Analysis unit is the tile. The five-fold split was made at the tile level, so a patient could contribute to both training and held-out folds; out-of-fold estimates are tile-level, not patient-level.
- Tiles were retained when at least one nucleus was classified as tumor with probability ≥0.995.
- Occlusion: 16×16 px window (8×8 μm) at stride 4 px (2 μm), tissue coverage ≥0.70, Gaussian blur radius 4 px; contribution is the absolute change in the mutant logit (raw and area-normalized). Compartments are tumor nuclei and extranuclear tissue.
- LEMON: 40×40 px patches at 0.25 μm/px (10×10 μm), stride 20 px; masks anchored at each tumor-nucleus centroid, additional windows where the mask exceeds the field.
- Scores are model outputs, not genotype measurements; regional tests describe within-tile contrast, not patient-level inference.
