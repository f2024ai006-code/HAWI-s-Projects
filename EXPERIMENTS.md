# Paddy & Mango Variety Classification (Deep Learning Semester Project)

[Week 3 notebook](02_proposed_model.ipynb) · [Python program](02_proposed_model.py) · [Results](#week-3-experiments) · [How to run](#how-to-run)

| | |
|---|---|
| **Course** | Deep Learning Lab (AI335L / CS455L) |
| **Institute** | NASTP Institute of Information Technology |
| **Section** | Fall 2024, BSAI |
| **Instructor** | Muhammad Haseeb |
| **Project** | Original-image classification of paddy and mango varieties, with label-efficiency analysis, Grad-CAM and a web demo |

---

[Current demo and deployment guide](README.md#live-demo) · [Verify the scores](check_results.py) · [Reference files](reference/)

## Table of Contents
1. [Problem Statement](#problem-statement)
2. [Objectives](#objectives)
3. [Datasets](#datasets)
4. [Project Roadmap](#project-roadmap)
5. [Week 2: Data, Pre-processing and Baseline Model](#week-2-data-pre-processing-and-baseline-model)
6. [Week 3 experiments](#week-3-experiments)
7. [Repository Structure](#repository-structure)
8. [How to Run](#how-to-run)
9. [Evaluation Metrics](#evaluation-metrics)
10. [Group Members](#group-members)
11. [References](#references)

---

## Problem Statement
Identifying crop varieties from images supports sorting, grading and seed-purity checks, but variety datasets are small and many classes look alike. Tabassum et al. compared a custom CNN with ResNet-18 and VGG-16 on five Bangladeshi datasets and obtained at best 0.85 accuracy on MangoImageBD and 0.76 on PaddyVarietyBD [1]. Their pipeline merged original and augmented images before a random 80/20 split, so copies of one image can land in both training and validation sets, and their transfer models trained only a new classification layer for five epochs.

This project studies the two variety datasets in depth, using **splits checked for exact duplicate files**, **full fine-tuning**, **label-fraction experiments** and **Grad-CAM**.

## Objectives
1. Build two baselines, a random forest and a small CNN, on PaddyVarietyBD (35 classes) and MangoImageBD (15 classes), with splits made on original images before any augmentation, and record accuracy and macro-F1 on a held-out test set.
2. Fine-tune pretrained backbones and compare with the same test images used for both baselines. Target at least **0.90 macro-F1 on MangoImageBD** and **0.80 on PaddyVarietyBD**, and keep at least 90% of that macro-F1 when only 25% of the training labels are used.
3. Deploy the final model as an interactive web application that returns the predicted variety, confidence score and Grad-CAM heatmap in under 3 seconds per image on a CPU.

---

## Datasets

| | PaddyVarietyBD [5] | MangoImageBD [6] |
|---|---|---|
| Source | [Mendeley Data](https://data.mendeley.com/datasets/tx277syzhm/1) | [Mendeley Data](https://data.mendeley.com/datasets/hp2cdckpdr/2) |
| Original images | 14,000 | 5,703 |
| Image size | 640 x 480 (JPG) | 504 x 1120 (JPEG) |
| Classes | 35 varieties | 15 varieties |
| Class balance | Balanced (400 per class) | Imbalanced (74 to 1,286 per class) |
| Extra copies (not used for EDA or splitting) | 56,000 augmented | 5,703 background-processed, 17,109 augmented |
| Files used | `Original.zip` (1.39 GB) | `MangoOriginal.zip` (136 MB) |

> The images are **not stored in this repo**. Download `Original.zip` and `MangoOriginal.zip` from the links above. We generate augmentations only during training. The pre-augmented archives are excluded.

**PaddyVarietyBD classes (35):** Bd30, Bd33, Bd34, Bd49, Bd51, Bd52, Bd56, Bd57, BD70, Bd72, Bd75, Bd76, Bd79, Bd85, Bd87, Bd91, Bd93, Bd95, Binadhan07, Binadhan08, Binadhan10, Binadhan11, Binadhan12, Binadhan14, Binadhan16, Binadhan17, Binadhan19, Binadhan20, Binadhan21, Binadhan23, Binadhan24, Binadhan25, Binadhan26, Br22, Br23 (400 images each).

**MangoImageBD classes (15), original images per class:**

| Class | Images | Class | Images |
|---|---|---|---|
| Ashshina Zhinuk | 1,286 | Fazli Classic | 171 |
| Bari-11 | 1,244 | Shada | 163 |
| Gourmoti | 630 | Amrapali | 135 |
| Ashshina Classic | 571 | Langra | 120 |
| Katimon | 424 | Himsagor | 106 |
| Harivanga | 265 | Banana Mango | 83 |
| Fazli Shurmai | 247 | Bari-4 | 74 |
| Rupali | 184 | **Total** | **5,703** |

---

## Project Roadmap

| Week | Work | Output | Status |
|---|---|---|---|
| 1 | Find a problem, read papers, write a proposal, create GitHub repo | Proposal + literature table + repo | Done (proposal accepted) |
| 2 | Prepare data and build baseline models | Notebook + baseline results | Completed |
| 3 | Build the improved model and run experiments | Results, graphs, saved model | Completed |
| 4 | Deploy and prepare the presentation | [Live app](https://huggingface.co/spaces/IBBI-chouhan/HAWI), [v1.0](https://github.com/f2024ai006-code/HAWI-s-Projects/releases/tag/v1.0), report and slides | Deployed, presentation prepared |

---

## Week 2: Data, Pre-processing and Baseline Model

### 1. Exploratory Data Analysis and Pre-processing
**Notebook:** [`01_eda_baseline (week2).ipynb`](01_eda_baseline%20%28week2%29.ipynb) (Google Colab, GPU runtime, seed 42) | **Done by:** Abdul Wahab (F2024AI016)

#### 1.1 Data quality (original images only)

| Check | PaddyVarietyBD | MangoImageBD |
|---|---|---|
| Images loaded | 14,000 | 5,703 |
| Classes | 35 | 15 |
| Missing / corrupt files | 0 | 0 |
| Exact duplicates (MD5 hash) | 10 | 2 |
| Images after cleaning | **13,990** | **5,701** |
| Image size | 640 x 480 (all images) | 504 x 1120 (all images) |
| Imbalance ratio (max / min) | 1.0 | 17.4 (1,286 / 74) |

#### 1.2 EDA plots (`figures/`)

| Plot | File |
|---|---|
| Class distribution (both datasets) | `figures/class_distribution.png` |
| 8 labelled paddy samples | `figures/paddy_samples.png` |
| 8 labelled mango samples | `figures/mango_samples.png` |
| Image width vs height | `figures/image_sizes.png` |

![Class distribution](figures/class_distribution.png)
![Paddy samples](figures/paddy_samples.png)
![Mango samples](figures/mango_samples.png)
![Image sizes](figures/image_sizes.png)

#### 1.3 Key observations
- **The original paddy collection is balanced** at 400 images per variety. After deduplication the counts vary slightly.
- **Mango is strongly imbalanced.** Ashshina Zhinuk (1,286) and Bari-11 (1,244) dominate, while Bari-4 has only 74 images (ratio 17.4). Mango must be evaluated with **macro-F1** and trained with **class weights** (or oversampling).
- **Different image shapes.** Mango images are tall (504 x 1120) and paddy images are 640 x 480, so all images are resized to 128 x 128 with aspect ratio preserved and black padding before training.
- **Data quality is good.** No missing or corrupt files. Exact duplicates (10 paddy, 2 mango) were removed before splitting, so the same image cannot appear in two sets.
- **Small test classes for mango.** The smallest test classes are Bari-4 (11 images), Banana Mango (12) and Himsagor (16), so per-class mango metrics will be noisy.

#### 1.4 Pre-processing
| Step | Details |
|---|---|
| Cleaning | Drop missing/corrupt files and exact duplicates (MD5 hash) |
| Resize | 128 x 128 with aspect ratio preserved and black padding |
| Normalisation | ImageNet mean (0.485, 0.456, 0.406) and std (0.229, 0.224, 0.225) |
| Train augmentation (train only) | Random horizontal flip, rotation up to 15 degrees, colour jitter (0.2, 0.2) |
| Validation / test | Resize and normalisation only, no augmentation |
| Random seed | 42 (Python, NumPy) |

The saved manifests identify the original photographs and their partitions. Multiple photographs of the same physical specimen may still occur across partitions.

#### 1.5 Train / validation / test split
Stratified 70 / 15 / 15 split on **original images only** (`random_state=42`, `stratify=label`), done before any augmentation so no augmented copy of a test image can leak into training.

| Dataset | Train (70%) | Validation (15%) | Test (15%) | Total |
|---|---|---|---|---|
| PaddyVarietyBD | 9,793 | 2,098 | 2,099 | 13,990 |
| MangoImageBD | 3,990 | 855 | 856 | 5,701 |

[The reference files](reference/) match the Week 2 experiment run `run_20261225_120141_523867`. The original `splits/` directory differs on 6,509 paddy and 2,670 mango assignments. The training script checks both split files and the baseline table against the recorded hashes before it starts.

### 2. Baselines

We selected a 300-tree random forest over logistic regression using validation macro F1. The three-block CNN used Adam for 25 epochs and retained its best validation checkpoint. The two Week 2 rows below are single test runs. The time column includes fitting and validation.

## Week 3 experiments

We fine-tuned ImageNet models on the Week 2 partitions to test how much labelled data is needed to identify visually similar varieties.

- **Tuning.** Four Optuna trials per crop used seed 0 to compare ResNet-18 and MobileNetV3-Small at two learning rates. The training pipeline applies random horizontal and vertical flips and changes brightness. The validation and test images use deterministic preprocessing.
- **Checkpointing.** AdamW used training-only inverse-frequency class weights and a plateau scheduler. Training stopped after three epochs without a lower validation loss or after 12 epochs. We selected the highest validation macro F1 at the lowest-loss checkpoints, with lower loss and then earlier trial as tie-breakers.
- **Evaluation.** The selected configuration was trained again at seeds 1, 2 and 3. The main tables report held-out accuracy, macro precision, macro recall and macro F1. Proposed scores show means and sample SDs. The model for Grad-CAM, the test confusion matrix and TorchScript was selected on validation before testing.
- **Additional experiments.** Paired ablations change one component at seed 1. Nested, stratified subsets preserve all classes and use only training images. The 100% condition reuses the three final fits.

### Paddy

#### Held-out results

| Model | Accuracy | Precision | Recall | F1 | Params | Time (s) |
| --- | --- | --- | --- | --- | --- | --- |
| Week 2 forest | 0.7499 | 0.7528 | 0.7499 | 0.7470 | n/a | 23.1 |
| Week 2 CNN | 0.3645 | 0.4852 | 0.3645 | 0.3432 | 97987 | 374.5 |
| resnet18 | 0.9117 ± 0.0057 | 0.9153 ± 0.0062 | 0.9117 ± 0.0057 | 0.9119 ± 0.0058 | 11194467 | 210.5928 ± 0.5032 |

Mean macro F1 rose by 16.49 percentage points over the forest. The model exceeded the 0.80 target. Validation selected seed 2. The exported model was 42.89 MiB. Its median CPU forward time was 21.96 ms per image over ten measurements after warm-up. This excludes decoding, Grad-CAM and network time.

#### Hyperparameters for all 20 fits

| Run | Seed | Backbone | LR | Batch | Optimizer | Dropout | Epochs | Saved | Val F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Trial 1 | 0 | resnet18 | 0.0001 | 128 | AdamW | 0.3 | 12 | 10 | 0.895184 |
| Trial 2 (best) | 0 | resnet18 | 0.0003 | 128 | AdamW | 0.3 | 12 | 11 | 0.909842 |
| Trial 3 | 0 | mobilenet_v3_small | 0.0001 | 128 | AdamW | 0.3 | 12 | 12 | 0.726055 |
| Trial 4 | 0 | mobilenet_v3_small | 0.0003 | 128 | AdamW | 0.3 | 11 | 8 | 0.764164 |
| Final 1 | 1 | resnet18 | 0.0003 | 128 | AdamW | 0.3 | 12 | 10 | 0.901558 |
| Final 2 | 2 | resnet18 | 0.0003 | 128 | AdamW | 0.3 | 12 | 12 | 0.913887 |
| Final 3 | 3 | resnet18 | 0.0003 | 128 | AdamW | 0.3 | 12 | 12 | 0.910059 |
| From scratch | 1 | resnet18 | 0.0003 | 128 | AdamW | 0.3 | 12 | 12 | 0.737964 |
| No augmentation | 1 | resnet18 | 0.0003 | 128 | AdamW | 0.3 | 12 | 9 | 0.913647 |
| No dropout | 1 | resnet18 | 0.0003 | 128 | AdamW | 0.0 | 12 | 12 | 0.914728 |
| Frozen features | 1 | resnet18 | 0.0003 | 128 | AdamW | 0.3 | 12 | 12 | 0.54008 |
| 10% labels | 1 | resnet18 | 0.0003 | 128 | AdamW | 0.3 | 12 | 11 | 0.72027 |
| 10% labels | 2 | resnet18 | 0.0003 | 128 | AdamW | 0.3 | 12 | 12 | 0.71227 |
| 10% labels | 3 | resnet18 | 0.0003 | 128 | AdamW | 0.3 | 12 | 10 | 0.623793 |
| 25% labels | 1 | resnet18 | 0.0003 | 128 | AdamW | 0.3 | 12 | 12 | 0.799166 |
| 25% labels | 2 | resnet18 | 0.0003 | 128 | AdamW | 0.3 | 12 | 12 | 0.820632 |
| 25% labels | 3 | resnet18 | 0.0003 | 128 | AdamW | 0.3 | 12 | 10 | 0.742124 |
| 50% labels | 1 | resnet18 | 0.0003 | 128 | AdamW | 0.3 | 12 | 12 | 0.865774 |
| 50% labels | 2 | resnet18 | 0.0003 | 128 | AdamW | 0.3 | 12 | 12 | 0.880548 |
| 50% labels | 3 | resnet18 | 0.0003 | 128 | AdamW | 0.3 | 12 | 12 | 0.864611 |

#### Individual test scores

| Seed | Saved epoch | Val F1 | Correct | Accuracy | Macro P | Macro R | Macro F1 | Time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 10 | 0.901558 | 1904 | 0.907099 | 0.910540 | 0.907111 | 0.907320 | 210.07 |
| 2 | 12 | 0.913887 | 1910 | 0.909957 | 0.913017 | 0.909992 | 0.909867 | 210.64 |
| 3 | 12 | 0.910059 | 1927 | 0.918056 | 0.922236 | 0.918071 | 0.918416 | 211.07 |

#### Paired validation ablations

| Configuration | Transfer | Augment | Dropout | Tune body | Val F1 | Delta (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| Full | Yes | Yes | Yes | Yes | 0.90156 | 0.0 |
| From scratch | No | Yes | Yes | Yes | 0.73796 | -16.359 |
| No augmentation | Yes | No | Yes | Yes | 0.91365 | 1.209 |
| No dropout | Yes | Yes | No | Yes | 0.91473 | 1.317 |
| Frozen features | Yes | Yes | Yes | No | 0.54008 | -36.148 |

Training from scratch cost 16.36 points. Removing augmentation gained 1.21 points. Removing dropout gained 1.32 points. Freezing the backbone cost 36.15 points. These differences are relative to the full model for seed 1. The single-seed gains need replication.

#### Validation macro F1 by label budget

| Labels (%) | Images | Seed 1 | Seed 2 | Seed 3 | Mean | SD |
| --- | --- | --- | --- | --- | --- | --- |
| 10 | 979 | 0.72027 | 0.71227 | 0.62379 | 0.68544 | 0.05354 |
| 25 | 2448 | 0.79917 | 0.82063 | 0.74212 | 0.78731 | 0.04058 |
| 50 | 4896 | 0.86577 | 0.88055 | 0.86461 | 0.87031 | 0.00888 |
| 100 | 9793 | 0.90156 | 0.91389 | 0.91006 | 0.9085 | 0.00631 |

With 2,448 labelled training images the mean retained 86.7% of the full score, below the 90% goal. At 50% of labels the ratio was 95.8%.

### Mango

#### Held-out results

| Model | Accuracy | Precision | Recall | F1 | Params | Time (s) |
| --- | --- | --- | --- | --- | --- | --- |
| Week 2 forest | 0.9591 | 0.9353 | 0.9043 | 0.9162 | n/a | 6.6 |
| Week 2 CNN | 0.8154 | 0.7041 | 0.7180 | 0.6743 | 95407 | 156.1 |
| resnet18 | 0.9821 ± 0.0029 | 0.9693 ± 0.0080 | 0.9691 ± 0.0109 | 0.9685 ± 0.0097 | 11184207 | 86.2358 ± 0.2557 |

Mean macro F1 rose by 5.23 percentage points over the forest. The model exceeded the 0.90 target. Validation selected seed 1. The exported model was 42.85 MiB. Its median CPU forward time was 21.07 ms per image over ten measurements after warm-up. This excludes decoding, Grad-CAM and network time.

#### Hyperparameters for all 20 fits

| Run | Seed | Backbone | LR | Batch | Optimizer | Dropout | Epochs | Saved | Val F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Trial 1 | 0 | resnet18 | 0.0001 | 128 | AdamW | 0.3 | 12 | 12 | 0.966437 |
| Trial 2 (best) | 0 | resnet18 | 0.0003 | 128 | AdamW | 0.3 | 11 | 8 | 0.978478 |
| Trial 3 | 0 | mobilenet_v3_small | 0.0001 | 128 | AdamW | 0.3 | 12 | 12 | 0.870497 |
| Trial 4 | 0 | mobilenet_v3_small | 0.0003 | 128 | AdamW | 0.3 | 12 | 12 | 0.900876 |
| Final 1 | 1 | resnet18 | 0.0003 | 128 | AdamW | 0.3 | 12 | 10 | 0.971706 |
| Final 2 | 2 | resnet18 | 0.0003 | 128 | AdamW | 0.3 | 12 | 9 | 0.967065 |
| Final 3 | 3 | resnet18 | 0.0003 | 128 | AdamW | 0.3 | 12 | 12 | 0.967194 |
| From scratch | 1 | resnet18 | 0.0003 | 128 | AdamW | 0.3 | 12 | 11 | 0.888991 |
| No augmentation | 1 | resnet18 | 0.0003 | 128 | AdamW | 0.3 | 12 | 12 | 0.975518 |
| No dropout | 1 | resnet18 | 0.0003 | 128 | AdamW | 0.0 | 12 | 10 | 0.987824 |
| Frozen features | 1 | resnet18 | 0.0003 | 128 | AdamW | 0.3 | 12 | 12 | 0.670258 |
| 10% labels | 1 | resnet18 | 0.0003 | 128 | AdamW | 0.3 | 12 | 9 | 0.760108 |
| 10% labels | 2 | resnet18 | 0.0003 | 128 | AdamW | 0.3 | 10 | 7 | 0.678487 |
| 10% labels | 3 | resnet18 | 0.0003 | 128 | AdamW | 0.3 | 10 | 7 | 0.716609 |
| 25% labels | 1 | resnet18 | 0.0003 | 128 | AdamW | 0.3 | 12 | 12 | 0.923746 |
| 25% labels | 2 | resnet18 | 0.0003 | 128 | AdamW | 0.3 | 12 | 12 | 0.915448 |
| 25% labels | 3 | resnet18 | 0.0003 | 128 | AdamW | 0.3 | 12 | 10 | 0.89811 |
| 50% labels | 1 | resnet18 | 0.0003 | 128 | AdamW | 0.3 | 12 | 12 | 0.958744 |
| 50% labels | 2 | resnet18 | 0.0003 | 128 | AdamW | 0.3 | 12 | 12 | 0.93427 |
| 50% labels | 3 | resnet18 | 0.0003 | 128 | AdamW | 0.3 | 12 | 12 | 0.943276 |

#### Individual test scores

| Seed | Saved epoch | Val F1 | Correct | Accuracy | Macro P | Macro R | Macro F1 | Time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 10 | 0.971706 | 841 | 0.982477 | 0.967722 | 0.972591 | 0.969697 | 86.37 |
| 2 | 9 | 0.967065 | 838 | 0.978972 | 0.962186 | 0.956888 | 0.958238 | 85.94 |
| 3 | 12 | 0.967194 | 843 | 0.984813 | 0.977881 | 0.977814 | 0.977540 | 86.40 |

#### Paired validation ablations

| Configuration | Transfer | Augment | Dropout | Tune body | Val F1 | Delta (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| Full | Yes | Yes | Yes | Yes | 0.97171 | 0.0 |
| From scratch | No | Yes | Yes | Yes | 0.88899 | -8.272 |
| No augmentation | Yes | No | Yes | Yes | 0.97552 | 0.381 |
| No dropout | Yes | Yes | No | Yes | 0.98782 | 1.612 |
| Frozen features | Yes | Yes | Yes | No | 0.67026 | -30.145 |

Training from scratch cost 8.27 points. Removing augmentation gained 0.38 points. Removing dropout gained 1.61 points. Freezing the backbone cost 30.15 points. These differences are relative to the full model for seed 1. The single-seed gains need replication.

#### Validation macro F1 by label budget

| Labels (%) | Images | Seed 1 | Seed 2 | Seed 3 | Mean | SD |
| --- | --- | --- | --- | --- | --- | --- |
| 10 | 399 | 0.76011 | 0.67849 | 0.71661 | 0.7184 | 0.04084 |
| 25 | 998 | 0.92375 | 0.91545 | 0.89811 | 0.91243 | 0.01308 |
| 50 | 1995 | 0.95874 | 0.93427 | 0.94328 | 0.94543 | 0.01238 |
| 100 | 3990 | 0.97171 | 0.96706 | 0.96719 | 0.96865 | 0.00264 |

With 998 labelled training images the mean retained 94.2% of the full score, meeting the 90% goal. The score fell to 0.7184 at 10% of labels.

### Interpretation

Both backbones were screened with the same optimiser settings. Trial 2 selected ResNet-18 at 0.0003 for both crops. Fine-tuning the backbone had the largest effect in the paired comparisons. The 12-epoch budget may favour transfer learning over starting from random weights. The label study used hyperparameters selected on the full training condition.

The paper by Tabassum et al. [1] uses a different partition protocol. Its reported accuracies provide context. We calculated all improvements against our own matched test results. Three seeds measure training variation on one split. New specimens, cameras and lighting conditions still require testing.

Grad-CAM examples include five errors and five correct predictions per crop. Broad responses sometimes extended into the black border. A useful control is to vary padding colour while keeping each object unchanged. The repository includes aggregate scores and confusion matrices. Individual predictions, Grad-CAM examples, TensorBoard logs, private reports and intermediate checkpoints stay in the course folder.

---

## Repository Structure

| Path | Purpose |
|---|---|
| [01_eda_baseline.ipynb](01_eda_baseline.ipynb) | Baseline source for Colab or Jupyter |
| [01_eda_baseline (week2).ipynb](01_eda_baseline%20%28week2%29.ipynb) | Same cells with saved output |
| [02_proposed_model.py](02_proposed_model.py) and [notebook](02_proposed_model.ipynb) | Model selection, test evaluation, ablations, label budgets and Grad-CAM |
| [03_deployment_check.ipynb](03_deployment_check.ipynb) | Reload exported models and compare saved predictions |
| [reference/](reference/) | Matched split lists, baseline counts and aggregate experiment results |
| [app/](app/) and [web/](web/) | Python and static browser deployments |
| [figures/](figures/) | Data exploration and performance plots |
| [splits/](splits/) and [DL_Project_SSS.py](DL_Project_SSS.py) | Earlier work, retained for comparison |

## How to Run

**Week 2.** For a local notebook, install [the recorded packages](requirements-week2.txt) in a separate environment with a Jupyter kernel. Put `Original.zip` and `MangoOriginal.zip` in the notebook working directory. In Colab use `MyDrive/DL_Project/`. In the setup cell, set `PRIOR` to the folder containing both [reference split lists](reference/splits/), for example `PROJECT / "reference" / "splits"` after copying that folder. Verify the split summary says `saved` for both crops. Each run writes a new timestamped folder.

**Week 3.** The recorded baseline table includes timings, so a new run will have a different checksum. Keep the reference tables intact for the matched comparison. From the repository root, use a separate training environment and place the two archives in `DL_Project/`.

```sh
python check_results.py
python -m pip install -r requirements-training.txt
python test_week3.py
python 02_proposed_model.py --project DL_Project --week2 reference --audit
python 02_proposed_model.py --project DL_Project --week2 reference
```

The audit works without the image archives. Full training writes a fresh `Week3_outputs/run_*` folder. To resume with the same hardware and software, add `--resume` followed by the original run directory. Each crop folder includes a TorchScript export and its label map.

In Colab, copy the **contents** of [reference/](reference/) into `MyDrive/DL_Project/Week2_outputs/run_20261225_120141_523867/` if that run is absent. Preserve existing runs. Use a GPU runtime and run [the notebook](02_proposed_model.ipynb) in order. Setup mounts Drive, installs missing helpers and downloads pretrained weights on first use.

**Week 4.** See the [application setup](README.md#run-the-application) for Gradio, local CPU and Docker instructions. Browser inference uses the [public Space](https://huggingface.co/spaces/IBBI-chouhan/HAWI).

The measured run used a Tesla T4, Python 3.13.18, torch 2.14.1+cu130, torchvision 0.29.1+cu130, Optuna 5.1.0, TensorBoard 2.22.0, NumPy 2.4.6, pandas 2.2.3 and Pillow 13.0.0. Repeated runs can vary with hardware and library versions.

## Evaluation Metrics
Accuracy, **macro-F1 (primary, because of the mango imbalance)**, per-class precision and recall, and confusion matrices on held-out original images. Test scores and label-fraction scores show mean and sample standard deviation over three seeds. The model size and median CPU forward time refer to the export selected on validation.

---

## Group Members

| Name | Registration ID |
|---|---|
| Muhammad Ibrahim Naveed | F2024AI006 |
| M. Aliyan | F2024AI043 |
| Abdul Wahab | F2024AI016 |
| Hussain Afroz Khan | F2024AI035 |

## References
1. A. Tabassum, T. M. Tuba and N. Naznin, "Training a custom CNN on five heterogeneous image datasets," arXiv:2601.04727, 2026.
2. A. Suny, M. S. U. Islam and M. I. Hossain, "Reliable deep learning for small-scale classifications: Experiments on real-world image datasets from Bangladesh," arXiv:2601.11911, 2026.
3. J. G. A. Barbedo, "Impact of dataset size and variety on the effectiveness of deep learning and transfer learning for plant disease classification," Comput. Electron. Agric., vol. 153, pp. 46-53, 2018.
4. A. Upadhyay et al., "Deep learning and computer vision in plant disease detection: A comprehensive review," Artif. Intell. Rev., vol. 58, no. 3, Art. 92, 2025.
5. M. Tahsin et al., "PaddyVarietyBD: Classifying paddy variations of Bangladesh with a novel image dataset," Data Brief, vol. 60, Art. 111514, 2025.
6. M. H. Ferdaus et al., "MangoImageBD: An extensive mango image dataset for identification and classification of various mango varieties in Bangladesh," Data Brief, vol. 62, Art. 111908, 2025.
7. K. He, X. Zhang, S. Ren and J. Sun, "Deep residual learning for image recognition," CVPR, 2016.
8. A. Howard et al., "Searching for MobileNetV3," ICCV, 2019.
9. X. Bouthillier et al., "Accounting for variance in machine learning benchmarks," MLSys, vol. 3, 2021.
10. R. R. Selvaraju et al., "Grad-CAM: Visual explanations from deep networks via gradient-based localization," ICCV, 2017.
