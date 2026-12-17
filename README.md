# Paddy & Mango Variety Classification (Deep Learning Semester Project)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/f2024ai006-code/HAWI-s-Projects/blob/main/01_eda_baseline.ipynb)

| | |
|---|---|
| **Course** | Deep Learning Lab (AI335L / CS455L) |
| **Institute** | NASTP Institute of Information Technology |
| **Section** | Fall 2024, BSAI |
| **Instructor** | Muhammad Haseeb |
| **Project** | Leakage-free classification of Bangladeshi paddy and mango varieties, with label-efficiency analysis, Grad-CAM and a web demo |

---

## Table of Contents
1. [Problem Statement](#problem-statement)
2. [Objectives](#objectives)
3. [Datasets](#datasets)
4. [Project Roadmap](#project-roadmap)
5. [Week 2: Data, Pre-processing and Baseline Model](#week-2-data-pre-processing-and-baseline-model)
6. [Repository Structure](#repository-structure)
7. [How to Run](#how-to-run)
8. [Evaluation Metrics](#evaluation-metrics)
9. [Group Members](#group-members)
10. [References](#references)

---

## Problem Statement
Identifying crop varieties from images supports sorting, grading and seed-purity checks, but variety datasets are small and many classes look alike. Tabassum et al. compared a custom CNN with ResNet-18 and VGG-16 on five Bangladeshi datasets and obtained at best 0.85 accuracy on MangoImageBD and 0.76 on PaddyVarietyBD [1]. Their pipeline merged original and augmented images before a random 80/20 split, so copies of one image can land in both training and validation sets, and their transfer models trained only a new classification layer for five epochs.

This project studies the two variety datasets in depth, using **leakage-free splits**, **full fine-tuning**, **label-fraction experiments** and **Grad-CAM**.

## Objectives
1. Build leakage-free baselines, a custom CNN and a ResNet-18 trained from scratch, on PaddyVarietyBD (35 classes) and MangoImageBD (15 classes), with splits made on original images before any augmentation, and record accuracy and macro-F1 on a held-out test set.
2. Improve on the best results reported in [1] (0.85 on mango, 0.76 on paddy) by fully fine-tuning pretrained backbones, targeting at least **0.90 macro-F1 on MangoImageBD** and **0.80 on PaddyVarietyBD**, and keep at least 90% of that macro-F1 when only 25% of the training labels are used.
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

> The images are **not stored in this repo**. Download `Original.zip` and `MangoOriginal.zip` from the links above. Augmented copies are for the **training split only** and are never used for validation or testing.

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
| 2 | Prepare data and build baseline models | Notebook + baseline results | In progress (EDA and pre-processing done) |
| 3 | Build the improved model and run experiments | Results, graphs, saved model | Pending |
| 4 | Deploy online, write final report, present | Live app + report + slides | Pending |

---

## Week 2: Data, Pre-processing and Baseline Model

### 1. Exploratory Data Analysis and Pre-processing
**Notebook:** [`01_eda_baseline.ipynb`](01_eda_baseline.ipynb) (Google Colab, GPU runtime, seed 42) | **Done by:** Abdul Wahab (F2024AI016)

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
- **Paddy is perfectly balanced** (400 images x 35 classes), so accuracy is a fair metric for paddy.
- **Mango is strongly imbalanced.** Ashshina Zhinuk (1,286) and Bari-11 (1,244) dominate, while Bari-4 has only 74 images (ratio 17.4). Mango must be evaluated with **macro-F1** and trained with **class weights** (or oversampling).
- **Different image shapes.** Mango images are tall (504 x 1120) and paddy images are 640 x 480, so all images are resized to 224 x 224 before training.
- **Data quality is good.** No missing or corrupt files. Exact duplicates (10 paddy, 2 mango) were removed before splitting, so the same image cannot appear in two sets.
- **Small test classes for mango.** The smallest test classes are Bari-4 (11 images), Banana Mango (12) and Himsagor (16), so per-class mango metrics will be noisy.

#### 1.4 Pre-processing
| Step | Details |
|---|---|
| Cleaning | Drop missing/corrupt files and exact duplicates (MD5 hash) |
| Resize | 224 x 224 |
| Normalisation | ImageNet mean (0.485, 0.456, 0.406) and std (0.229, 0.224, 0.225) |
| Train augmentation (train only) | Random horizontal flip, rotation up to 15 degrees, colour jitter (0.2, 0.2) |
| Validation / test | Resize and normalisation only, no augmentation |
| Random seed | 42 (Python, NumPy) |

A PyTorch `ImgDS` dataset class is included in the notebook for loading the split files.

#### 1.5 Train / validation / test split
Stratified 70 / 15 / 15 split on **original images only** (`random_state=42`, `stratify=label`), done before any augmentation so no augmented copy of a test image can leak into training.

| Dataset | Train (70%) | Validation (15%) | Test (15%) | Total |
|---|---|---|---|---|
| PaddyVarietyBD | 9,793 | 2,098 | 2,099 | 13,990 |
| MangoImageBD | 3,990 | 855 | 856 | 5,701 |

Split files: `splits/paddy_split.csv` and `splits/mango_split.csv` with columns `path, label, w, h, md5, split` (`split` is `train`, `val` or `test`).

> **All team members must use these split files and must not re-split.** Tune on the validation set only. The test set is used **once**, at the end.

Load the splits in any notebook:
```python
!git clone https://github.com/f2024ai006-code/HAWI-s-Projects.git
import pandas as pd
paddy = pd.read_csv('/content/HAWI-s-Projects/splits/paddy_split.csv')
mango = pd.read_csv('/content/HAWI-s-Projects/splits/mango_split.csv')
train, val, test = [mango[mango.split == s] for s in ('train', 'val', 'test')]
```

### 2. Baseline Models
Two baselines per dataset, as required by the Week 2 brief.

| Baseline | Model | Framework | Status |
|---|---|---|---|
| 1 | Classical ML (Logistic Regression or Random Forest on simple features) | scikit-learn | In progress |
| 2 | Small deep model (custom CNN, 2 to 3 conv layers; ResNet-18 from scratch) | PyTorch | In progress |

Training logs (loss and accuracy per epoch) are tracked in TensorBoard.

### 3. Baseline Results
Test set, used once. Numbers will be added when the baselines finish.

| Model | Dataset | Accuracy | Precision | Recall | Macro-F1 | Training time |
|---|---|---|---|---|---|---|
| Baseline 1: classical ML | Paddy | TBD | TBD | TBD | TBD | TBD |
| Baseline 1: classical ML | Mango | TBD | TBD | TBD | TBD | TBD |
| Baseline 2: simple CNN | Paddy | TBD | TBD | TBD | TBD | TBD |
| Baseline 2: simple CNN | Mango | TBD | TBD | TBD | TBD | TBD |

Reference to beat (from [1]): 0.76 accuracy on PaddyVarietyBD and 0.85 on MangoImageBD.

---

## Repository Structure
```
HAWI-s-Projects/
├── README.md
├── requirements.txt
├── .gitignore
├── 01_eda_baseline.ipynb     # EDA, cleaning, pre-processing, splits
├── figures/                  # EDA plots
│   ├── class_distribution.png
│   ├── paddy_samples.png
│   ├── mango_samples.png
│   └── image_sizes.png
└── splits/                   # shared train/val/test split files
    ├── paddy_split.csv
    └── mango_split.csv
```

## How to Run
1. **Get the data.** Download `Original.zip` (paddy) and `MangoOriginal.zip` (mango) from the Mendeley links above and upload both to a Google Drive folder named `DL_Project` (`My Drive/DL_Project`).
2. **Open the notebook** in Google Colab with the Open in Colab badge at the top, then choose Runtime, Change runtime type, **GPU**.
3. **Run all cells in order.** The first cell mounts Drive and unzips the data to `/content/paddy` and `/content/mango`. The split files use these paths, so keep them unchanged.
4. **After a Colab reset**, re-run the first cell. The unzipped data is deleted when the session ends.

Install dependencies locally with `pip install -r requirements.txt`.

## Evaluation Metrics
Accuracy, **macro-F1 (primary, because of the mango imbalance)**, per-class precision and recall, and confusion matrices on held-out original images. Later weeks also report macro-F1 against label fraction (10%, 25%, 50%, 100%), parameter count, model size and CPU latency, with mean and standard deviation over three random seeds.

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
