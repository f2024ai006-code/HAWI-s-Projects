# HAWI-s-Projects (Deep Learning)
## Group Members
### M.Ibrahim Naveed (F2024AI006)
### M. Aliyan (F2024AI043)
### Abdul Wahab (F2024AI016)
### Hussain Afroz Khan (F2024AI035)

## Week 2: Data, Pre-processing and Baseline Model

### EDA and Pre-processing (Abdul Wahab, F2024AI016)

**Notebook:** `01_eda_baseline.ipynb` (run on Google Colab, GPU runtime, seed 42)

#### Dataset summary (original images only)

| | PaddyVarietyBD | MangoImageBD |
|---|---|---|
| Original images | 14,000 | 5,703 |
| Classes | 35 | 15 |
| Image size | 640 x 480 | 504 x 1120 |
| Class balance | Balanced (400 per class) | Imbalanced (74 to 1,286 per class, ratio 17.4) |
| Missing / corrupt files | 0 | 0 |
| Exact duplicates (MD5) | 10 | 2 |
| After cleaning | 13,990 | 5,701 |

Augmented copies are not used in EDA or in the split. They are meant for the training set only.

#### Key observations
- Paddy is perfectly balanced, so accuracy is a fair metric there.
- Mango is strongly imbalanced: Ashshina Zhinuk (1,286) and Bari-11 (1,244) dominate, while Bari-4 has only 74 images. Mango models must be evaluated with macro-F1 and trained with a class-weighted loss.
- Mango images are tall (504 x 1120) while paddy images are 640 x 480, so both are resized to 224 x 224 before training.
- No missing or corrupt files were found. A few exact duplicates were removed before splitting to avoid the same image appearing in two sets.

#### Pre-processing
- Cleaning: drop missing/corrupt files and exact duplicates (MD5 hash).
- Resize to 224 x 224 and normalize with ImageNet mean/std (0.485, 0.456, 0.406) / (0.229, 0.224, 0.225).
- Training augmentation (applied to the train set only): random horizontal flip, rotation of 15 degrees, colour jitter.
- Validation and test sets get resize and normalization only, with no augmentation.

#### Train / validation / test split
Stratified 70/15/15 split on original images only (`random_state=42`), so every set has the same class proportions and no augmented copy of a test image can leak into training.

| Dataset | Train | Validation | Test |
|---|---|---|---|
| PaddyVarietyBD | 9,793 | 2,098 | 2,099 |
| MangoImageBD | 3,990 | 855 | 856 |

The split files are saved in `splits/paddy_split.csv` and `splits/mango_split.csv` (columns: `path`, `label`, `w`, `h`, `md5`, `split`). **All team members must use these files and must not re-split.** The test set is used once, at the end.

#### Plots (in `figures/`)
- `class_distribution.png`: class counts for both datasets
- `paddy_samples.png`, `mango_samples.png`: 8 labelled samples per dataset
- `image_sizes.png`: image width vs height

#### How to run
1. Upload `Original.zip` (paddy) and `MangoOriginal.zip` (mango) from the Mendeley links above to a Google Drive folder named `DL_Project`.
2. Open `01_eda_baseline.ipynb` in Google Colab, set Runtime to GPU, and run all cells.
3. The first cell mounts Drive and unzips the data to `/content/paddy` and `/content/mango`. The split CSVs use these paths.

### Baseline models
(To be added by the team: custom CNN, ResNet-18, TensorBoard curves.)

### Baseline results

| Model | Dataset | Accuracy | Macro-F1 | Training time |
|---|---|---|---|---|
| (to be filled) | | | | |
