---
title: HAWI Crop Varieties
emoji: 🌾
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
---
# HAWI · Paddy and mango variety classification

![CPU](https://img.shields.io/badge/inference-CPU-15604b)
![PyTorch](https://img.shields.io/badge/PyTorch-ResNet--18-176354)
![Gradio](https://img.shields.io/badge/Gradio-local%20app-b36420)

HAWI identifies **35 paddy varieties** and **15 mango varieties** from single photographs. Across three training seeds, our fine-tuned ResNet-18 models achieved **91.19% macro F1 on paddy** and **96.85% on mango**. A Grad-CAM overlay shows which image regions contributed to the prediction.

## Live demo

[Open HAWI on Hugging Face Spaces](https://huggingface.co/spaces/IBBI-chouhan/HAWI) · [Narrated demo](https://drive.google.com/file/d/1N_1eZWVwWWUfbSUNwTICjeZFpLXpFGuB/view?usp=drivesdk) · [v1.0 release](https://github.com/f2024ai006-code/HAWI-s-Projects/releases/tag/v1.0) · [Experiment details](EXPERIMENTS.md)

Choose **Paddy** or **Mango**, pick a clear picture and press **Predict variety**. The first prediction for each crop downloads about 43 MiB. The browser checks the model against its SHA-256 digest, then processes the photo on your device. [Open the standalone page](https://ibbi-chouhan-hawi.static.hf.space/index.html) on small screens. Use JPG, PNG or WebP, up to 10 MB and 16 megapixels.

The live Space runs the same trained weights as the Python Gradio application with no dependency on Colab. The recorded demo shows the local Python interface. [Release v1.0](https://github.com/f2024ai006-code/HAWI-s-Projects/releases/tag/v1.0) preserves the original Python release and weights. Use the Space above for the current demo. The temporary Gradio link in the original release notes depended on a Colab session.

## Four weeks of work

| Week | Question | Project files |
|---|---|---|
| 1 · Proposal | Can we distinguish similar varieties and use fewer labels? | [Objectives and related work](EXPERIMENTS.md#objectives) |
| 2 · Baselines | What changes after removing duplicate photos and separating the test set? | [Clean notebook](01_eda_baseline.ipynb) · [Executed notebook](01_eda_baseline%20%28week2%29.ipynb) · [Baseline scores](reference/test/baseline_results.csv) |
| 3 · Experiments | How much do fine-tuning and augmentation help? | [Notebook](02_proposed_model.ipynb) · [Training script](02_proposed_model.py) · [All comparisons](EXPERIMENTS.md#week-3-experiments) |
| 4 · Deployment | Can the browser and Python reproduce the saved predictions? | [Browser app](web/) · [Python app](app/) · [Deployment notebook](03_deployment_check.ipynb) |

## Problem

Many varieties look alike, and a wrong label can affect an entire batch. We tested whether a model trained on original photographs can shortlist varieties for review, including when only a fraction of training labels is available.

## Data and terms

| Collection | Original files | Clean files | Classes | Train / validation / test | Licence |
|---|---:|---:|---:|---|---|
| [PaddyVarietyBD v1](https://data.mendeley.com/datasets/tx277syzhm/1) | 14,000 | 13,990 | 35 | 9,793 / 2,098 / 2,099 | CC BY 4.0 |
| [MangoImageBD v2](https://data.mendeley.com/datasets/hp2cdckpdr/2) | 5,703 | 5,701 | 15 | 3,990 / 855 / 856 | CC BY 4.0 |

Use the original archives only. Split after removing exact duplicates, before augmentation. Photos in the demo come from M. Tahsin et al. and M. H. Ferdaus et al., respectively, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The app resizes and overlays images. Dataset archives and private reports stay outside the repository.

The team fine-tuned TorchVision ResNet-18 with ImageNet initialization. [TorchVision](https://github.com/pytorch/vision/blob/main/LICENSE) uses BSD-3-Clause for the software. [Pretrained weight terms](https://docs.pytorch.org/vision/stable/models.html) may differ. The team provides these checkpoints for academic evaluation without a separate commercial or open model licence. Review upstream terms before reuse.

## Method

```mermaid
flowchart LR
    A["Crop and photo"] --> B["RGB, pad to 128 × 128, normalize"]
    B --> C["Crop-specific ResNet-18"]
    C --> D["Top three labels and scores"]
    C --> E["Last feature map and Grad-CAM"]
```

Four validation trials per crop compared two backbones at two learning rates. Full fine-tuning used AdamW, 0.0003 learning rate, batch size 128, class weights and dropout 0.30. We selected paddy seed 2 and mango seed 1 on validation macro F1. See [training code](02_proposed_model.py) for the split integrity checks, seed runs and ablations.

## Held-out results

| Crop | Forest F1 | Small CNN F1 | ResNet-18 macro F1 | ResNet-18 accuracy |
|---|---:|---:|---:|---:|
| Paddy | 0.7470 | 0.3432 | 0.9119 ± 0.0058 | 0.9117 ± 0.0057 |
| Mango | 0.9162 | 0.6743 | 0.9685 ± 0.0097 | 0.9821 ± 0.0029 |

![Macro F1 comparison for each crop](figures/week4-results.svg)

Baselines are single fits. ResNet-18 scores show the mean and sample standard deviation over three seeds. With one quarter of the training labels, paddy retained 86.7% of its full-label validation F1 and mango retained 94.2%. Only mango reached the 90% target.

**Verify the table without training.** Run `python check_results.py` from the repository root with Python 3.10 or later. It uses the standard library to recalculate accuracy, precision, recall and macro F1 from ten confusion matrices, check test counts and confirm which seed each app uses. See the [reference tables](reference/) for the split lists, tuning trials and ablations.

The table reports averages. Each deployed model uses one seed selected by validation F1. On the held-out test set, paddy seed 2 classified **1,910 of 2,099** images correctly and mango seed 1 classified **841 of 856** correctly.

## Run the application

Use Python 3.13. From the project root in a fresh virtual environment, run the following commands. On Linux the first line installs CPU builds.

```sh
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python app/get_models.py
python app/test_inference.py
python app/app.py
```

Open http://127.0.0.1:7860 and choose Paddy or Mango. Upload a clear photograph and press **Predict variety**. The first request loads that crop’s model. The download script checks SHA-256 before installation. For manual installation, download [HAWI_paddy_v1.pt](https://github.com/f2024ai006-code/HAWI-s-Projects/releases/download/v1.0/HAWI_paddy_v1.pt) and [HAWI_mango_v1.pt](https://github.com/f2024ai006-code/HAWI-s-Projects/releases/download/v1.0/HAWI_mango_v1.pt). Rename each file to `week4.pt` and put it in `app/models/paddy/` or `app/models/mango/` beside its matching `inference.json`. Run `python app/get_models.py` to check both copies.

**Docker** runs the same Gradio app with one command from the repository root.

```sh
docker compose up --build
```

**Offline option.** With weights in place and NumPy and Pillow installed, use `python app/local_cpu.py` instead of the Gradio command. This localhost-only interface reads the exact pinned tensor layout. It is specific to the two exported models. Both paths matched all twelve deployment checks.

## Public deployment and verification

The free [Hugging Face Space](https://huggingface.co/spaces/IBBI-chouhan/HAWI) uses the static SDK. Copy the three files `web/README.md`, `web/index.html` and `web/inference.js` into the root of a static Space to reproduce it. The repository root Docker configuration is for the separate Gradio app.

The worker loads [fixed browser weights](https://github.com/f2024ai006-code/HAWI-s-Projects/tree/1be87cc1cf719833b886bcba8e0ede756efeb292/browser-models). After fetching the release models, run `python web/export_browser.py` from the project root to reproduce them. The exporter folds batch normalization into the convolutions and rearranges float32 values for browser inference. Both paths use RGB, aspect-preserving bilinear resize with black padding to 128 × 128 and ImageNet normalization. Very tall photographs are reduced vertically first for consistency with Pillow.

On 12 held-out photographs the browser and local Python agreed on every top label, including both errors. Maximum absolute top-score difference was below 0.000002 on the probability scale. These cases check reproducibility only. To test live serving separately with synthetic inputs, install Chrome, Playwright for Python, Pillow and NumPy and run `python web/check_browser.py`. See [automated checks](https://github.com/f2024ai006-code/HAWI-s-Projects/actions/workflows/web-check.yml).

## Reproduce training

For an offline check of file identities, class coverage, label budgets and scoring, run these commands from the repository root. They require only NumPy, pandas and Pillow.

```sh
python -m pip install numpy pandas pillow
python test_week3.py
python 02_proposed_model.py --week2 reference --audit
```

For training, place `Original.zip` and `MangoOriginal.zip` from the dataset authors in a local `DL_Project/` directory. Keep the original archive paths intact. Use a separate environment with a compatible build of PyTorch and TorchVision. Training downloads ImageNet weights on first use and writes a new run in `DL_Project/Week3_outputs/`.

```sh
python -m pip install -r requirements-training.txt
python 02_proposed_model.py --project DL_Project --week2 reference
```

- [Week 2 setup](EXPERIMENTS.md#how-to-run) covers the baseline notebooks, environment and archive layout. Both notebooks contain the same source cells.
- Use [reference/splits](reference/splits/) for the reported runs. The [earlier splits](splits/) have the same totals but different assignments. The training script rejects them.
- [Week 4 checks](03_deployment_check.ipynb) use a completed training run and original archives in Drive. Set `ROOT` to the new run folder. Public sharing is off by default.

## Safety and limitations

Use an image of one grain or fruit. Unsupported varieties, clutter or the wrong crop can produce confident mistakes. The static Space processes photographs on your device. An independently hosted Gradio server receives uploads and can cache them. Remove personal details before using that option. This prototype cannot certify seed purity, set prices or replace expert checks.

## Contributions

| Student | Roll number | Work |
|---|---|---|
| Muhammad Ibrahim Naveed | F2024AI006 | Group leader, notebook integration and project documentation |
| M. Aliyan | F2024AI043 | Experiment scripts and fixes |
| Abdul Wahab | F2024AI016 | Data cleaning, exploratory analysis, plots and requirements |
| Hussain Afroz Khan | F2024AI035 | Dataset preparation and classical baseline |

## References

[1] A. Tabassum, T. M. Tuba and N. Naznin, “Training a custom CNN on five heterogeneous image datasets,” arXiv:2601.04727, 2026.

[2] M. Tahsin et al., “PaddyVarietyBD,” Data in Brief, vol. 60, Art. 111514, 2025.

[3] M. H. Ferdaus et al., “MangoImageBD,” Data in Brief, vol. 62, Art. 111908, 2025.

[4] K. He, X. Zhang, S. Ren and J. Sun, “Deep residual learning for image recognition,” in Proc. CVPR, 2016, pp. 770–778.

[5] R. R. Selvaraju et al., “Grad-CAM: Visual explanations from deep networks via gradient-based localization,” in Proc. ICCV, 2017, pp. 618–626.


