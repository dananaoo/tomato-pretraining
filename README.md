# Does Pretraining Help? Transfer Learning vs. Training from Scratch for Tomato Leaf Disease Classification

Code, data splits and result tables for the CSCI 494 Deep Learning course project (Nazarbayev University, Fall 2026).

Zhaina Zakirkhan, Dana Zhaksylyk, Sherkhan Kozhakhmetov, Tanat Aldiyarov, Ayaulym Zhumagul

The project was developed and run in Google Colab on a shared Google Drive folder: https://drive.google.com/drive/folders/1BaghToBWZ4quf6CKNNnRI_t3RdTsxwPz?usp=drive_link. The Drive folder contains the full working project, including trained checkpoints, training logs and per-image predictions. The code, configurations, data splits and result tables were then copied to this repository.

## Overview

We compare a ResNet18 trained from ImageNet weights with the same network trained from random initialization, and with a small CNN baseline, on nested subsets (1%, 5%, 10%, 25%, 100%) of the 10-class tomato subset of PlantVillage. Every setting is trained with three seeds under one fixed protocol. Models are evaluated on the PlantVillage test set, on two field test sets (PlantDoc and a cleaned subset of a field dataset from Pakistan, reported separately) and on synthetic corruptions. Follow-up experiments cover a longer training budget for the small CNN, training with randomized backgrounds, and an analysis of errors shared across models.

## Repository structure

| Path | Contents |
|---|---|
| `train.py`, `data.py`, `models.py` | Training protocol, data loading, model definitions |
| `configs/` | Shared protocol (`common.yaml`) and per-model settings |
| `select_lr.py` | Learning-rate selection from the tuning runs |
| `evaluate.py` | Evaluation of checkpoints on any image list; writes metrics and per-image predictions |
| `bootstrap_test.py` | Paired bootstrap on the clean test set |
| `build_plantdoc.py`, `plantdoc/` | Construction of the cleaned PlantDoc test set and the manual exclusion list |
| `corruptions.py`, `build_bg_masks.py`, `bg_masks.npz` | Synthetic corruptions and leaf masks |
| `robustness.py` | Robustness tables and bootstrap CIs on PlantDoc and corrupted test images |
| `bg_random.py`, `train_bgrand.py`, `compare_bgrand.py` | Training with randomized backgrounds and its comparison with normal training |
| `shared_errors.py`, `shared_errors_figure.py` | Errors shared across models on a field test set |
| `field2_prepare.py`, `field2_analysis.py`, `field2/` | Cleaning and analysis of the second field test set (Field-2) |
| `notebooks/data_preparation.ipynb` | Deduplication, same-leaf grouping, splits, training fractions and class weights |
| `confusions.py`, `gradcam.py` | Most frequent test-set confusions and Grad-CAM of the best model |
| `make_*.py`, `dynamics_resnet.py` | Report figures |
| `splits/` | Train/validation/test splits, training fractions, class weights, PlantDoc and Field-2 test lists |
| `results/` | Result tables used in the report |
| `long20k/`, `bgrand/` | Configuration and results of the longer-budget and background-randomization runs |

Images, checkpoints and per-image prediction files are not included because of their size; they are available in the Google Drive folder linked above.

## Setup

```bash
pip install -r requirements.txt
```

The experiments were run on Google Colab with a T4 GPU. All scripts are run from the repository root.

## Data

```bash
# PlantVillage (tomato classes only)
git clone --depth 1 --filter=blob:none --sparse https://github.com/spMohanty/PlantVillage-Dataset.git PlantVillage
cd PlantVillage && git sparse-checkout set --no-cone '/raw/color/Tomato*' && cd ..

# PlantDoc (tomato classes only)
git clone --depth 1 --filter=blob:none --sparse https://github.com/pratikkayal/PlantDoc-Dataset.git PlantDoc
cd PlantDoc && git sparse-checkout set --no-cone '/train/Tomato*' '/test/Tomato*' && cd ..
```

Field-2: Tomato Leaf Disease Classification Dataset in Pakistan, Mendeley Data, doi:10.17632/3mbnb82mxd.2 (CC BY 4.0). Only the original photographs in `Dataset (raw)` are used; the augmented copies are not.

Paths in `splits/*.csv` are relative to `PlantVillage/raw/color`, `PlantDoc` and `Dataset (raw)` respectively.

## Reproducing the experiments

**Learning-rate tuning and final runs**

```bash
python train.py --model resnet_pre --fraction 10 --lr 1e-4 --mode tune --image_root PlantVillage/raw/color
python select_lr.py --project .
python train.py --model resnet_pre --fraction 5 --seed 0 --mode final --image_root PlantVillage/raw/color
python train.py collect
```

Models: `small_cnn`, `resnet_scratch`, `resnet_pre`; fractions: 1, 5, 10, 25, 100; seeds: 0, 1, 2.

**Evaluation**

`evaluate.py` skips runs already listed in its output file; to recompute metrics next to the stored `results/eval_results.csv`, pass a new file with `--out` (for example `--out results/eval_check.csv`).

```bash
python evaluate.py --csv splits/test.csv --test_set pv_test --image_root PlantVillage/raw/color
python evaluate.py --csv splits/plantdoc_test.csv --test_set plantdoc --image_root PlantDoc
python evaluate.py --csv splits/test.csv --test_set pv_test --corruption blur --severity 2 --image_root PlantVillage/raw/color
python bootstrap_test.py --project . --test_set pv_test
python robustness.py
python confusions.py --preds preds
python gradcam.py --checkpoint checkpoints/resnet_pre_frac100_seed2.pt --preds preds/resnet_pre_frac100_seed2__pv_test.npz --image_root PlantVillage/raw/color
```

**Small CNN with a 20,000-step budget**

`long20k/` contains the same protocol with `max_steps: 20000`; copy `splits/` and `results/chosen_lr.json` into it, then:

```bash
python train.py --model small_cnn --fraction 100 --seed 0 --mode final --project long20k --image_root PlantVillage/raw/color
```

**Background randomization**

```bash
python bg_random.py index --project bgrand --image_root PlantVillage/raw/color
python train_bgrand.py --model resnet_pre --fraction 100 --seed 0 --mode final --project bgrand --image_root PlantVillage/raw/color
python evaluate.py --project bgrand --csv splits/plantdoc_test.csv --test_set plantdoc --image_root PlantDoc
python compare_bgrand.py --model resnet_pre --fraction 100
```

**Shared errors**

```bash
python shared_errors.py --test_set plantdoc --csv splits/plantdoc_test.csv --out results/shared_errors
```

**Second field test set (Field-2)**

```bash
python field2_prepare.py --raw "Dataset (raw)" --pv_root PlantVillage/raw/color --plantdoc_root PlantDoc --out field2 --cache field2_cache
python evaluate.py --csv splits/field2_test.csv --test_set field2 --image_root field2_cache
python field2_analysis.py --test_set field2 --compare plantdoc --out results/field2
python shared_errors.py --test_set field2 --csv splits/field2_test.csv --out results/shared_errors_field2
```

## Reproducibility

* Analyses of saved predictions (`bootstrap_test.py`, `robustness.py`, `shared_errors.py`, `field2_analysis.py`, `compare_bgrand.py`, `confusions.py`) are deterministic and reproduce the reported numbers exactly.
* With the checkpoints from the Google Drive folder, `evaluate.py` reproduces `results/eval_results.csv`; with the stored predictions, the analysis scripts reproduce the remaining tables.
* The data splits used in all experiments are provided in `splits/`; `notebooks/data_preparation.ipynb` documents how they were created.
* Seeds are fixed, but GPU training with mixed precision is not bit-wise deterministic; retraining gives results close to, but not identical with, the reported ones.

## Results

Main result tables are in `results/` (`main_results.csv`, `eval_results.csv`, `robustness/`, `field2/`, `shared_errors*/`, `updates_table.csv`) and in `bgrand/results/` and `long20k/results/`. The report describes the protocol and discusses all results.
