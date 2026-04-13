# Pulse of Gulf — Coastal Species Detection

Object detection pipeline for coastal waterbird species monitoring using drone imagery.
Detection is performed with [Ultralytics YOLOv10](https://github.com/THU-MIG/yolov10) and
[SAHI](https://github.com/obss/sahi) (Slicing Aided Hyper Inference) for handling high-altitude imagery.

## Species

| ID | Code | Description |
|----|------|-------------|
| 0 | `MYLTEN` | Myllyttens |
| 1 | `CYGATR_WIN` | Cygnus atricapilla (winter) |
| 2 | `HIMLEU_WIN` | Himantopus leucocephalus (winter) |
| 3 | `EGRSPP_WIN` | Egretta spp. (winter) |
| 4 | `PLAREG_WIN` | Platalea regia (winter) |
| 5 | `LARDOM_WIN` | Larus dominicanus (winter) |
| 6 | `PHASPP_SUB` | Phalacrocorax spp. (submerged) |
| 7 | `PHASPP_SUR` | Phalacrocorax spp. (surface) |
| 8 | `SPYZYG` | Spilopelia zeylonica |
| 9 | `CARBRA` | Carduelis brasiliensis |

## Repository Structure

```
pulse_of_gulf/
├── data/                            # Dataset YAML config files
│   ├── coastal_data_2024_06_11.yaml
│   ├── coastal_data_2024_10_31.yaml
│   ├── coastal_data_2025_01_14.yaml
│   └── coastal_data_2025_06_17.yaml
├── utils/                           # Dataset preparation utilities
│   ├── 20250114_dataset.py          # Dataset construction for Jan 2025 split
│   ├── class_counter.py             # Count class distribution in annotations
│   ├── check_intersection.py        # Check train/val overlap
│   ├── extract_custom_data.py       # Extract single-class subsets
│   ├── new_dataset_add_files.py     # Augment existing dataset splits
│   ├── file_counter.py              # File counting utilities
│   ├── preds_dir.py                 # Organise prediction outputs by folder
│   └── preds_files_move.py         # Move prediction files by confidence
├── train_yolov10n_2024_10_31.py     # Train from scratch (8-class, Oct 2024 data)
├── train_yolov10n_2024_11_06.py     # Fine-tune train11 checkpoint (8-class)
├── train_yolov10n_2025_01_14.py     # Fine-tune train12 checkpoint (8-class)
├── train_yolov10n_2025_06_17.py     # Two-phase fine-tune (10-class, Jun 2025 data)
├── val_yolov10n.py                  # Single-run validation
├── val_yolov10n_several_files.py    # Batch validation across altitude folders
├── sahi_yolov10.py                  # SAHI single-image inference
├── sahi_yolov10_batch.py            # SAHI batch inference with slicing
├── yolov10n_predict_video.py        # Video inference
├── evaluation_txt_files.py          # IoU-based evaluation against ground truth
├── read_pickles.py                  # Convert SAHI pickle outputs to YOLO txt
├── count_classes.py                 # Script to count class distribution
├── merge_datasets.py                # Merge dataset splits (filters classes 1 & 7)
└── new_dataset_construction.py      # Stratified dataset construction utility
```

## Setup

```bash
pip install ultralytics sahi
```

## Dataset Configuration

Edit the `train` and `val` paths in the relevant `data/coastal_data_*.yaml` file to point to your dataset:

```yaml
train: /path/to/your/datasets/<split>/train/images
val:   /path/to/your/datasets/<split>/val/images
```

## Training

**Training from scratch:**
```bash
python train_yolov10n_2024_10_31.py
```

**Two-phase fine-tuning (frozen backbone → full unfreeze):**
```bash
python train_yolov10n_2025_06_17.py
```

## Inference

**Standard prediction on video:**
```bash
python yolov10n_predict_video.py
```

**SAHI sliced inference (for high-altitude imagery):**
```bash
python sahi_yolov10_batch.py
```

The SAHI slice dimensions are calculated proportionally to the altitude difference from the training set.
For example, at 60m altitude (approx. 2× smaller objects than at 30m):
```
slice_height = int((1/2) * image_height)
slice_width  = int((1/2) * image_width)
```

## Requirements

- Python 3.10+
- ultralytics
- sahi
- PyYAML
