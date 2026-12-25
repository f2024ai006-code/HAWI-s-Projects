# Paddy & Mango Variety Classification (Deep Learning Semester Project)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/f2024ai006-code/HAWI-s-Projects/blob/main/01_eda_baseline.ipynb)

| | |
|---|---|
| **Course** | Deep Learning Lab (AI335L / CS455L) |
| **Institute** | NASTP Institute of Information Technology |
| **Section** | Fall 2024, BSAI |
| **Instructor** | Muhammad Haseeb |
| **Project** | Leakage-free classification of paddy and mango varieties, with label-efficiency analysis, Grad-CAM and a web demo |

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
| 2 | Prepare data and build baseline models | Notebook + baseline results | Baselines evaluated on both held-out sets |
| 3 | Build the improved model and run experiments | Results, graphs, saved model | Pending |
| 4 | Deploy online, write final report, present | Live app + report + slides | Pending |

---

## Week 2: Data, Pre-processing and Baseline Model

### 1. Exploratory Data Analysis and Pre-processing
**Notebook:** [`01_eda_baseline.ipynb`](01_eda_baseline.ipynb) (Google Colab, GPU runtime, seed 42) | **Original EDA by:** Abdul Wahab (F2024AI016)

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

#### 1.3 Observations and preprocessing

The original paddy images are balanced at 400 per variety. The mango archive ranges from 74 to 1,286 images per variety. Inverse-frequency weights calculated on the training subset give rarer classes more influence. We report macro F1 so that each variety has equal weight.

The notebook reads both archives directly, decodes RGB images, corrects orientation and fits them to a 128 × 128 square with padding to preserve their shape. It excludes unreadable images, exact duplicates and conflicting labels. Only CNN training examples receive horizontal flips, rotations up to 15° and mild brightness and contrast changes. Fixed channel normalization applies to all CNN inputs. Python, NumPy and PyTorch use seed 42.

#### 1.4 Data partitions

| Dataset | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| PaddyVarietyBD | 9,793 | 2,098 | 2,099 | 13,990 |
| MangoImageBD | 3,990 | 855 | 856 | 5,701 |

**Reproduction note.** The submitted run used the saved split files in the submission package. The public `splits/` files contain the same images and counts but different assignments. Point `PRIOR` to the submission's split folder to reproduce the reported partition. Keep that partition fixed for comparisons. A fresh stratified split is a new experiment. Exact file checks cannot rule out different photos of the same physical specimen.

### 2. Baseline models

- **Classical.** Compare standardized logistic regression and a 300-tree random forest on 113 colour and edge features. Random Forest won on validation macro F1 for both paddy (0.7557) and mango (0.9146).
- **CNN.** Train three convolutional blocks from scratch with weighted cross-entropy, Adam at 0.001 and a batch size of 64. Over 25 epochs, validation macro F1 selected epoch 11 for paddy and epoch 20 for mango.
- **Tracking.** TensorBoard records loss, accuracy and macro F1 for both splits. Each classical candidate contributes one point per fit and the CNN contributes one per epoch.

### 3. Held-out baseline results

| Model | Dataset | Accuracy | Precision | Recall | F1-score | Training time (s) |
|---|---|---:|---:|---:|---:|---:|
| Random Forest | Paddy | 0.7499 | 0.7528 | 0.7499 | 0.7470 | 23.05 |
| Simple CNN | Paddy | 0.3645 | 0.4852 | 0.3645 | 0.3432 | 374.53 |
| Random Forest | Mango | 0.9591 | 0.9353 | 0.9043 | 0.9162 | 6.55 |
| Simple CNN | Mango | 0.8154 | 0.7041 | 0.7180 | 0.6743 | 156.06 |

Precision, recall and F1 are macro averages. Time includes fitting and monitoring, excluding initial feature extraction and final testing. Random Forest correctly classified 1,574 of 2,099 paddy images and 821 of 856 mango images. The largest paddy CNN error involved 49 of 60 Binadhan10 images predicted as Binadhan14.

## Repository Structure

- `01_eda_baseline.ipynb` contains the Week 2 workflow.
- `requirements.txt` records the main runtime dependencies and the plotting dependency used by the wider project.
- `figures/` contains the team's original exploratory plots.
- `splits/` contains the original team manifests. See the reproduction note above.
- `DL_Project_SSS.ipynb` and `DL_Project_SSS.py` contain the wider semester project.

## How to Run

1. Obtain the two original archives from the dataset links above. Place `Original.zip` and `MangoOriginal.zip` in `MyDrive/DL_Project/`.
2. Open `01_eda_baseline.ipynb` in Google Colab and select a GPU. Set `PRIOR` to the directory containing the intended `paddy_split.csv` and `mango_split.csv`. The default directory is `DL_Project/results/`. If a file is absent, the notebook creates a new stratified 70/15/15 partition for that crop.
3. Run the notebook in order and authorize the Drive mount. Each full run writes to a new directory under `DL_Project/Week2_outputs/`. No package installation or dataset download occurs in the notebook.
4. Use validation for model selection. Once the models are fixed, evaluate the test images once. The notebook saves predictions, per-class reports, four confusion matrices, learning curves and TensorBoard logs. Use the saved predictions to revisit the analysis without rerunning inference.
5. In a local Jupyter environment, use `pip install -r requirements.txt` and put the two archives in the working directory. Use the command printed by the final cell to open TensorBoard.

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
