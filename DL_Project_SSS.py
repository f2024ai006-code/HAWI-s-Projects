# Generated from: DL_Project_SSS.ipynb
# Converted at: 2026-12-23T06:04:17.135Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

# # Paddy & Mango Variety Classification — Standalone VS Code Notebook (DL Project_SSS)
# 
# This is a **100% local, VS Code-native** single-notebook implementation with **zero Google Colab dependencies**.
# It implements all three project objectives from scratch on the local datasets inside `data/`:
# 
# 1. **EDA, Cleaning & Leakage-Free Splits:** MD5 duplicate removal, stratified `70 / 15 / 15` splits on original images only, and EDA plots.
# 2. **Objective 1 (Week 2) — Leakage-Free Baselines:** Classical ML (Logistic Regression & Random Forest), Custom 3-block CNN from scratch, and ResNet-18 from scratch.
# 3. **Objective 2 (Week 3) — Full Fine-Tuning & Label-Efficiency:** Pretrained backbones (`ResNet-18`, `MobileNetV3-Large`) comparing frozen vs. full fine-tuning across `10%, 25%, 50%, 100%` training labels and `3` random seeds (mean ± std).
# 4. **Objective 3 (Week 4) — Grad-CAM Explainability & Local Web App:** Pure-PyTorch Grad-CAM visual explanations, most-confused variety pairs, parameter/size/CPU-latency (`< 3s`) benchmarks, and a local Gradio web demo.
# 
# > **Tip for Local CPU vs. GPU:** Keep `FAST_LOCAL_MODE = True` below to verify the entire notebook quickly on CPU, or set `FAST_LOCAL_MODE = False` for the full multi-seed training run.
# 


# ## 1. Setup, Local Paths & Configuration
# 


import hashlib
import json
import os
import random
import time
from pathlib import Path

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    import torchvision
    from torchvision import models as tv_models
    from torchvision import transforms as T
    HAS_TORCHVISION = True
except ImportError:
    HAS_TORCHVISION = False
    print("Note: torchvision is not installed. CustomCNN & Classical ML will run; install torchvision for ResNet/MobileNetV3: pip install torchvision")

# --- Local VS Code project paths (relative to this notebook's folder) ---
PROJECT_DIR = Path.cwd()
DATA_DIR = PROJECT_DIR / "data"
PADDY_DIR = DATA_DIR / "Original" / "Dataset"
MANGO_DIR = DATA_DIR / "MangoOriginal" / "MangoOriginal"

FIGURES_DIR = PROJECT_DIR / "figures"
SPLITS_DIR = PROJECT_DIR / "splits"
CHECKPOINTS_DIR = PROJECT_DIR / "checkpoints"
RESULTS_DIR = PROJECT_DIR / "results"
RUNS_DIR = PROJECT_DIR / "runs"

for d in [FIGURES_DIR, SPLITS_DIR, CHECKPOINTS_DIR, RESULTS_DIR, RUNS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# --- Experiment Settings ---
FAST_LOCAL_MODE = True   # Set to False for full multi-seed training across all images
IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DEFAULT_SEED = 42
SEEDS = [42] if FAST_LOCAL_MODE else [42, 123, 2026]
LABEL_FRACTIONS = [0.25, 1.00] if FAST_LOCAL_MODE else [0.10, 0.25, 0.50, 1.00]
BATCH_SIZE = 32
NUM_WORKERS = 0  # Safe default on Windows in VS Code

REFERENCE_SCORES = {
    "paddy": {"tabassum_acc": 0.76, "target_macro_f1": 0.80},
    "mango": {"tabassum_acc": 0.85, "target_macro_f1": 0.90},
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(seed: int = DEFAULT_SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

set_seed(DEFAULT_SEED)
print(f"Project Dir : {PROJECT_DIR}")
print(f"Paddy Dir   : {PADDY_DIR} (exists={PADDY_DIR.exists()})")
print(f"Mango Dir   : {MANGO_DIR} (exists={MANGO_DIR.exists()})")
print(f"Device      : {DEVICE} | torchvision={HAS_TORCHVISION} | FAST_LOCAL_MODE={FAST_LOCAL_MODE}")


# ## 2. Data Discovery, Quality Check, EDA & Leakage-Free Splits
# 


def scan_dataset(folder: Path, dataset_name: str) -> pd.DataFrame:
    rows = []
    for p in sorted(folder.rglob("*")):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            try:
                with Image.open(p) as im:
                    w, h = im.size
                md5 = hashlib.md5(p.read_bytes()).hexdigest()
            except Exception:
                w, h, md5 = None, None, None
            rows.append({
                "path": str(p.relative_to(PROJECT_DIR)).replace("\\", "/"),
                "label": p.parent.name,
                "w": w,
                "h": h,
                "md5": md5,
            })
    df = pd.DataFrame(rows)
    print(f"[{dataset_name.upper()}] Loaded={len(df)} | Classes={df['label'].nunique()} | "
          f"Corrupt={df['w'].isna().sum()} | Exact MD5 duplicates={df['md5'].duplicated().sum()}")
    return df

def build_or_load_splits(dataset_name: str, folder: Path, force_rebuild: bool = False):
    split_csv = SPLITS_DIR / f"{dataset_name}_split.csv"
    if split_csv.is_file() and not force_rebuild:
        df = pd.read_csv(split_csv)
        print(f"[{dataset_name.upper()}] Loaded existing local split: {split_csv} ({len(df)} rows)")
    else:
        raw = scan_dataset(folder, dataset_name)
        clean = raw.dropna(subset=["w", "h", "label", "md5"]).drop_duplicates("md5").reset_index(drop=True)
        tr, tmp = train_test_split(clean, test_size=0.30, stratify=clean["label"], random_state=DEFAULT_SEED)
        va, te = train_test_split(tmp, test_size=0.50, stratify=tmp["label"], random_state=DEFAULT_SEED)
        df = pd.concat([
            tr.assign(split="train"),
            va.assign(split="val"),
            te.assign(split="test"),
        ], ignore_index=True)
        df.to_csv(split_csv, index=False)
        print(f"[{dataset_name.upper()}] Saved leakage-free split -> {split_csv} "
              f"(train={len(tr)}, val={len(va)}, test={len(te)})")

    # Verify zero MD5 overlap across train / val / test
    tr_h = set(df[df["split"] == "train"]["md5"])
    va_h = set(df[df["split"] == "val"]["md5"])
    te_h = set(df[df["split"] == "test"]["md5"])
    assert not (tr_h & va_h) and not (tr_h & te_h) and not (va_h & te_h), f"Leakage detected in {dataset_name}!"

    classes = sorted(df["label"].unique().tolist())
    df["y"] = df["label"].map({c: i for i, c in enumerate(classes)})
    df["abs_path"] = df["path"].map(lambda rel: str(PROJECT_DIR / rel))

    return {
        "train": df[df["split"] == "train"].reset_index(drop=True),
        "val": df[df["split"] == "val"].reset_index(drop=True),
        "test": df[df["split"] == "test"].reset_index(drop=True),
        "all": df,
        "classes": classes,
    }

datasets = {
    "mango": build_or_load_splits("mango", MANGO_DIR),
    "paddy": build_or_load_splits("paddy", PADDY_DIR),
}


# EDA Visualizations: Class distributions & sample images
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
datasets["paddy"]["all"]["label"].value_counts().plot.bar(ax=axes[0], title="PaddyVarietyBD (35 classes)")
datasets["mango"]["all"]["label"].value_counts().plot.bar(ax=axes[1], title="MangoImageBD (15 classes)")
for ax in axes:
    ax.set_ylabel("Images")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "class_distribution.png", dpi=150)
plt.show()

for name, d in datasets.items():
    vc = d["all"]["label"].value_counts()
    print(f"{name.upper()}: total={len(d['all'])}, classes={len(d['classes'])}, "
          f"min={vc.min()}, max={vc.max()}, imbalance_ratio={vc.max() / vc.min():.1f}x")


# ## 3. Shared PyTorch Dataset, Transforms, Models, Training & Grad-CAM Utilities
# 


def _pil_to_norm_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img, dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1)
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    return (t - mean) / std

class SimpleLocalTransform:
    def __init__(self, image_size: int = IMAGE_SIZE, is_train: bool = False):
        self.image_size = image_size
        self.is_train = is_train

    def __call__(self, img: Image.Image) -> torch.Tensor:
        img = img.resize((self.image_size, self.image_size), Image.BILINEAR)
        if self.is_train:
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
            img = img.rotate(random.uniform(-15, 15), resample=Image.BILINEAR)
        return _pil_to_norm_tensor(img)

def get_transforms(image_size: int = IMAGE_SIZE, strong_aug: bool = False):
    if HAS_TORCHVISION:
        if strong_aug:
            train_tf = T.Compose([
                T.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
                T.RandomHorizontalFlip(),
                T.RandomVerticalFlip(p=0.2),
                T.RandomRotation(15),
                T.ColorJitter(0.2, 0.2, 0.2, 0.05),
                T.ToTensor(),
                T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])
        else:
            train_tf = T.Compose([
                T.Resize((image_size, image_size)),
                T.RandomHorizontalFlip(),
                T.RandomRotation(15),
                T.ColorJitter(0.2, 0.2),
                T.ToTensor(),
                T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])
        eval_tf = T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        return train_tf, eval_tf
    return SimpleLocalTransform(image_size, True), SimpleLocalTransform(image_size, False)

class CropDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.paths = df["abs_path"].tolist()
        self.labels = df["y"].astype(int).tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx]

def compute_class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.maximum(np.bincount(labels, minlength=num_classes).astype(np.float64), 1.0)
    return torch.tensor(len(labels) / (num_classes * counts), dtype=torch.float32)

def sample_label_fraction(train_df: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    if fraction >= 1.0:
        return train_df.reset_index(drop=True)
    target_n = max(int(round(len(train_df) * fraction)), train_df["y"].nunique())
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=target_n, random_state=seed)
    idx, _ = next(splitter.split(train_df, train_df["y"]))
    return train_df.iloc[idx].reset_index(drop=True)

class CustomCNN(nn.Module):
    def __init__(self, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            self._block(3, 32),
            self._block(32, 64),
            self._block(64, 128),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(128, num_classes))

    @staticmethod
    def _block(in_c, out_c):
        return nn.Sequential(nn.Conv2d(in_c, out_c, 3, padding=1), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True), nn.MaxPool2d(2))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))

def build_model(arch: str, num_classes: int, pretrained: bool = False, freeze_backbone: bool = False):
    arch = arch.lower()
    if arch == "custom_cnn":
        return CustomCNN(num_classes)
    if not HAS_TORCHVISION:
        raise ImportError(f"Install torchvision to use '{arch}': pip install torchvision")
    if arch == "resnet18":
        w = tv_models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = tv_models.resnet18(weights=w)
        if freeze_backbone:
            for p in m.parameters(): p.requires_grad = False
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, num_classes))
        return m
    if arch == "mobilenet_v3_large":
        w = tv_models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        m = tv_models.mobilenet_v3_large(weights=w)
        if freeze_backbone:
            for p in m.parameters(): p.requires_grad = False
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        return m
    raise ValueError(f"Unsupported arch: {arch}")

def get_gradcam_layer(model: nn.Module, arch: str) -> nn.Module:
    if arch == "custom_cnn":
        return model.features[-1][0]
    if arch == "resnet18":
        return model.layer4[-1]
    if arch == "mobilenet_v3_large":
        return model.features[-1]
    raise ValueError(f"No Grad-CAM layer configured for {arch}")

def train_and_eval(model, train_df, val_df, test_df, classes, epochs, lr, ckpt_path, log_dir, strong_aug=False, label_smoothing=0.0):
    train_tf, eval_tf = get_transforms(IMAGE_SIZE, strong_aug=strong_aug)
    tr_loader = DataLoader(CropDataset(train_df, train_tf), batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    va_loader = DataLoader(CropDataset(val_df, eval_tf), batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    te_loader = DataLoader(CropDataset(test_df, eval_tf), batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    model = model.to(DEVICE)
    weights = compute_class_weights(train_df["y"].values, len(classes)).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(log_dir))
    except Exception:
        pass

    best_f1, best_state = -1.0, None
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss, tr_p, tr_y = 0.0, [], []
        for x, y in tr_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * y.size(0)
            tr_p.extend(out.argmax(1).cpu().tolist())
            tr_y.extend(y.cpu().tolist())
        scheduler.step()

        model.eval()
        va_loss, va_p, va_y = 0.0, [], []
        with torch.no_grad():
            for x, y in va_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                out = model(x)
                va_loss += criterion(out, y).item() * y.size(0)
                va_p.extend(out.argmax(1).cpu().tolist())
                va_y.extend(y.cpu().tolist())

        tr_acc = accuracy_score(tr_y, tr_p)
        va_acc = accuracy_score(va_y, va_p)
        va_f1 = f1_score(va_y, va_p, average="macro", zero_division=0)
        if writer:
            writer.add_scalar("Loss/train", tr_loss / len(tr_y), ep)
            writer.add_scalar("Loss/val", va_loss / len(va_y), ep)
            writer.add_scalar("Accuracy/val", va_acc, ep)
            writer.add_scalar("MacroF1/val", va_f1, ep)
        print(f"  Ep {ep:02d}/{epochs} | train acc={tr_acc:.4f} | val acc={va_acc:.4f} macro-F1={va_f1:.4f}")
        if va_f1 > best_f1:
            best_f1 = va_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(best_state, ckpt_path)
    if writer:
        writer.close()

    train_time = round(time.time() - t0, 2)
    model.load_state_dict(best_state)
    model.eval()
    te_p, te_y = [], []
    with torch.no_grad():
        for x, y in te_loader:
            te_p.extend(model(x.to(DEVICE)).argmax(1).cpu().tolist())
            te_y.extend(y.tolist())

    # CPU latency benchmark
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    with torch.no_grad():
        for _ in range(2): _ = model_cpu(dummy)
        lat = []
        for _ in range(10):
            s = time.perf_counter()
            _ = model_cpu(dummy)
            lat.append((time.perf_counter() - s) * 1000.0)

    cm_mat = confusion_matrix(te_y, te_p, labels=list(range(len(classes))))
    return {
        "model": model_cpu,
        "val_macro_f1": round(float(best_f1), 4),
        "test_accuracy": round(float(accuracy_score(te_y, te_p)), 4),
        "test_macro_precision": round(float(precision_score(te_y, te_p, average="macro", zero_division=0)), 4),
        "test_macro_recall": round(float(recall_score(te_y, te_p, average="macro", zero_division=0)), 4),
        "test_macro_f1": round(float(f1_score(te_y, te_p, average="macro", zero_division=0)), 4),
        "train_time_sec": train_time,
        "total_params": sum(p.numel() for p in model_cpu.parameters()),
        "model_size_mb": round(ckpt_path.stat().st_size / (1024 ** 2), 2),
        "cpu_latency_ms": round(float(np.mean(lat)), 2),
        "cm": cm_mat,
        "y_true": te_y,
        "y_pred": te_p,
    }


# ## 4. Objective 1 (Week 2) — Leakage-Free Baselines (Classical ML, Custom CNN, ResNet-18 Scratch)
# 


def extract_classical_features(path: str) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("RGB").resize((128, 128))
        hsv = np.array(im.convert("HSV"))
        color = [np.histogram(hsv[..., c], bins=32, range=(0, 256))[0] / (128 ** 2) for c in range(3)]
        gray = np.array(im.convert("L"), dtype=np.float32) / 255.0
        gy, gx = np.gradient(gray)
        mag = np.hypot(gx, gy)
        ang = np.arctan2(gy, gx) % np.pi
        edges = np.histogram(ang, bins=9, range=(0, np.pi), weights=mag)[0] / (mag.sum() + 1e-8)
        rgb = np.array(im, dtype=np.float32) / 255.0
    return np.concatenate(color + [edges, rgb.mean((0, 1)), rgb.std((0, 1)), np.array([mag.mean(), mag.std()])])

week2_rows = []
deep_baselines = ["custom_cnn", "resnet18"] if HAS_TORCHVISION else ["custom_cnn"]
w2_epochs = 2 if FAST_LOCAL_MODE else 25

for ds_name, d in datasets.items():
    tr_df, va_df, te_df, classes = d["train"], d["val"], d["test"], d["classes"]
    if FAST_LOCAL_MODE:
        tr_df = tr_df.groupby("y", group_keys=False).head(4).reset_index(drop=True)
        va_df = va_df.groupby("y", group_keys=False).head(2).reset_index(drop=True)
        te_df = te_df.groupby("y", group_keys=False).head(2).reset_index(drop=True)

    # Baseline 1: Classical ML (LogReg vs Random Forest)
    print(f"\n=== [{ds_name.upper()}] Baseline 1: Classical ML ===")
    t0 = time.time()
    Xtr = np.stack([extract_classical_features(p) for p in tr_df["abs_path"]])
    Xva = np.stack([extract_classical_features(p) for p in va_df["abs_path"]])
    Xte = np.stack([extract_classical_features(p) for p in te_df["abs_path"]])
    best_name, best_clf, best_f1 = None, None, -1.0
    for cname, clf in [
        ("LogReg", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", random_state=DEFAULT_SEED))),
        ("RandomForest", RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=DEFAULT_SEED, n_jobs=-1)),
    ]:
        clf.fit(Xtr, tr_df["y"].values)
        f1 = f1_score(va_df["y"].values, clf.predict(Xva), average="macro", zero_division=0)
        print(f"  {cname}: val macro-F1={f1:.4f}")
        if f1 > best_f1:
            best_name, best_clf, best_f1 = cname, clf, f1
    te_pred = best_clf.predict(Xte)
    week2_rows.append({
        "dataset": ds_name, "model": f"classical_{best_name}",
        "test_accuracy": round(float(accuracy_score(te_df["y"].values, te_pred)), 4),
        "test_macro_f1": round(float(f1_score(te_df["y"].values, te_pred, average="macro", zero_division=0)), 4),
        "tabassum_ref_acc": REFERENCE_SCORES[ds_name]["tabassum_acc"],
        "train_time_sec": round(time.time() - t0, 2),
        "cpu_latency_ms": 0.0,
    })

    # Baseline 2: Deep models from scratch (Custom CNN & ResNet-18)
    for arch in deep_baselines:
        print(f"\n=== [{ds_name.upper()}] Baseline 2: {arch} (from scratch) ===")
        set_seed(DEFAULT_SEED)
        m = build_model(arch, len(classes), pretrained=False)
        res = train_and_eval(
            m, tr_df, va_df, te_df, classes,
            epochs=w2_epochs, lr=1e-3,
            ckpt_path=CHECKPOINTS_DIR / "week2" / f"{ds_name}_{arch}_scratch.pt",
            log_dir=RUNS_DIR / "week2" / f"{ds_name}_{arch}_scratch",
        )
        week2_rows.append({
            "dataset": ds_name, "model": f"{arch}_scratch",
            "test_accuracy": res["test_accuracy"],
            "test_macro_f1": res["test_macro_f1"],
            "tabassum_ref_acc": REFERENCE_SCORES[ds_name]["tabassum_acc"],
            "train_time_sec": res["train_time_sec"],
            "cpu_latency_ms": res["cpu_latency_ms"],
        })

week2_df = pd.DataFrame(week2_rows)
week2_df.to_csv(RESULTS_DIR / "week2_baselines_summary.csv", index=False)
display(week2_df)


# ## 5. Objective 2 (Week 3) — Full Fine-Tuning vs. Frozen Head & Label-Efficiency Study
# 


w3_archs = ["resnet18", "mobilenet_v3_large"] if HAS_TORCHVISION else ["custom_cnn"]
w3_modes = ["full_finetune"] if FAST_LOCAL_MODE else ["full_finetune", "frozen_head"]
w3_epochs = 2 if FAST_LOCAL_MODE else 20

w3_rows = []
best_models = {}

for ds_name, d in datasets.items():
    tr_full, va_df, te_df, classes = d["train"], d["val"], d["test"], d["classes"]
    if FAST_LOCAL_MODE:
        tr_full = tr_full.groupby("y", group_keys=False).head(4).reset_index(drop=True)
        va_df = va_df.groupby("y", group_keys=False).head(2).reset_index(drop=True)
        te_df = te_df.groupby("y", group_keys=False).head(2).reset_index(drop=True)

    for arch in w3_archs:
        for mode in w3_modes:
            freeze = (mode == "frozen_head")
            pretrained = (arch != "custom_cnn")
            for frac in LABEL_FRACTIONS:
                for seed in SEEDS:
                    set_seed(seed)
                    sub_tr = sample_label_fraction(tr_full, frac, seed)
                    tag = f"{ds_name}_{arch}_{mode}_f{int(frac*100)}_s{seed}"
                    print(f"\n=== Week 3: {tag} (train={len(sub_tr)}) ===")
                    m = build_model(arch, len(classes), pretrained=pretrained, freeze_backbone=freeze)
                    res = train_and_eval(
                        m, sub_tr, va_df, te_df, classes,
                        epochs=w3_epochs, lr=1e-3 if (freeze or not pretrained) else 3e-4,
                        ckpt_path=CHECKPOINTS_DIR / "week3" / f"{tag}.pt",
                        log_dir=RUNS_DIR / "week3" / tag,
                        strong_aug=True, label_smoothing=0.05,
                    )
                    row = {
                        "dataset": ds_name, "arch": arch, "mode": mode,
                        "label_fraction": frac, "seed": seed,
                        "test_accuracy": res["test_accuracy"],
                        "test_macro_f1": res["test_macro_f1"],
                        "total_params": res["total_params"],
                        "model_size_mb": res["model_size_mb"],
                        "cpu_latency_ms": res["cpu_latency_ms"],
                    }
                    w3_rows.append(row)

                    if frac >= 1.0:
                        prev = best_models.get(ds_name)
                        if prev is None or res["test_macro_f1"] > prev["res"]["test_macro_f1"]:
                            best_models[ds_name] = {"arch": arch, "res": res, "te_df": te_df, "classes": classes}

w3_runs = pd.DataFrame(w3_rows)
w3_runs.to_csv(RESULTS_DIR / "week3_runs.csv", index=False)

w3_agg = w3_runs.groupby(["dataset", "arch", "mode", "label_fraction"], as_index=False).agg(
    acc_mean=("test_accuracy", "mean"), acc_std=("test_accuracy", "std"),
    f1_mean=("test_macro_f1", "mean"), f1_std=("test_macro_f1", "std"),
    params=("total_params", "first"), size_mb=("model_size_mb", "first"),
    cpu_ms=("cpu_latency_ms", "mean"),
)
w3_agg.to_csv(RESULTS_DIR / "week3_summary_mean_std.csv", index=False)
display(w3_agg)

# Plot Label-Efficiency Curves (Macro-F1 vs. Label %)
for ds_name in datasets:
    sub = w3_agg[w3_agg["dataset"] == ds_name]
    plt.figure(figsize=(7, 4))
    for (arch, mode), grp in sub.groupby(["arch", "mode"]):
        grp = grp.sort_values("label_fraction")
        plt.errorbar(grp["label_fraction"] * 100, grp["f1_mean"], yerr=grp["f1_std"].fillna(0),
                     marker="o", capsize=4, label=f"{arch} ({mode})")
    plt.axhline(REFERENCE_SCORES[ds_name]["tabassum_acc"], ls="--", color="gray", label="Tabassum et al. [1]")
    plt.axhline(REFERENCE_SCORES[ds_name]["target_macro_f1"], ls=":", color="green", label="Proposal Target")
    plt.title(f"{ds_name.upper()} — Label Efficiency")
    plt.xlabel("Training Labels Used (%)")
    plt.ylabel("Held-out Test Macro-F1")
    plt.ylim(0, 1.05); plt.grid(alpha=0.3); plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"label_efficiency_{ds_name}.png", dpi=150)
    plt.show()


# ## 6. Objective 3 (Week 4) — Grad-CAM Explainability, Confused Varieties & Local Web Demo
# 


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.activations, self.gradients = None, None
        self.h1 = target_layer.register_forward_hook(lambda m, i, o: setattr(self, "activations", o.detach()))
        self.h2 = target_layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "gradients", go[0].detach()))

    def close(self):
        self.h1.remove(); self.h2.remove()

    def __call__(self, x: torch.Tensor):
        self.model.eval(); self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        probs = F.softmax(logits, dim=1)[0]
        pred = int(probs.argmax().item())
        logits[0, pred].backward()
        w = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, pred, float(probs[pred].item()), probs.detach().cpu()

def explain_with_gradcam(model, arch, img_pil, classes):
    t0 = time.perf_counter()
    _, eval_tf = get_transforms(IMAGE_SIZE)
    cam_engine = GradCAM(model.to("cpu").eval(), get_gradcam_layer(model, arch))
    try:
        x = eval_tf(img_pil.convert("RGB")).unsqueeze(0)
        hm, pred, conf, probs = cam_engine(x)
    finally:
        cam_engine.close()
    hm_img = np.array(Image.fromarray((hm * 255).astype(np.uint8)).resize(img_pil.size, Image.BILINEAR)) / 255.0
    colored = (cm.jet(hm_img)[..., :3] * 255).astype(np.uint8)
    overlay = Image.fromarray(np.clip(0.55 * np.array(img_pil.convert("RGB")) + 0.45 * colored, 0, 255).astype(np.uint8))
    latency_ms = (time.perf_counter() - t0) * 1000.0
    vals, idxs = torch.topk(probs, min(5, len(classes)))
    top5 = {classes[int(i)]: round(float(v), 4) for v, i in zip(vals, idxs)}
    return classes[pred], conf, top5, overlay, round(latency_ms, 2)

# Save best models + Grad-CAM gallery + most confused pairs
for ds_name, info in best_models.items():
    arch, res, te_df, classes = info["arch"], info["res"], info["te_df"], info["classes"]
    best_dir = CHECKPOINTS_DIR / "best"
    best_dir.mkdir(parents=True, exist_ok=True)
    torch.save(res["model"].state_dict(), best_dir / f"{ds_name}_best.pt")

    # Most confused pairs
    cm_off = res["cm"].copy()
    np.fill_diagonal(cm_off, 0)
    pairs = [
        {"true": classes[i], "pred": classes[j], "count": int(cm_off[i, j])}
        for i in range(len(classes)) for j in range(len(classes)) if cm_off[i, j] > 0
    ]
    pairs_df = pd.DataFrame(pairs).sort_values("count", ascending=False).head(10) if pairs else pd.DataFrame()
    print(f"\n[{ds_name.upper()}] Best={arch} | Params={res['total_params']:,} | Size={res['model_size_mb']} MB | "
          f"CPU Latency={res['cpu_latency_ms']} ms (<3000ms: {res['cpu_latency_ms'] < 3000})")
    if not pairs_df.empty:
        display(pairs_df.head(5))

    # Grad-CAM gallery (2 correct + 2 wrong)
    corr = [i for i, (t, p) in enumerate(zip(res["y_true"], res["y_pred"])) if t == p][:2]
    wrng = [i for i, (t, p) in enumerate(zip(res["y_true"], res["y_pred"])) if t != p][:2]
    picks = [(i, "CORRECT", "green") for i in corr] + [(i, "WRONG", "red") for i in wrng]
    if picks:
        fig, axes = plt.subplots(1, len(picks), figsize=(4 * len(picks), 4))
        if len(picks) == 1: axes = [axes]
        for ax, (idx, tag, col) in zip(axes, picks):
            with Image.open(te_df.iloc[idx]["abs_path"]) as im:
                pred_c, conf, _, ov, lat_ms = explain_with_gradcam(res["model"], arch, im.convert("RGB"), classes)
            ax.imshow(ov); ax.axis("off")
            ax.set_title(f"[{tag}] T:{classes[res['y_true'][idx]]}\nP:{pred_c} ({conf:.2f}) | {lat_ms:.0f}ms", fontsize=8, color=col)
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / f"gradcam_{ds_name}_{arch}.png", dpi=150)
        plt.show()


# Interactive Local Gradio Web Demo (run this cell in VS Code to launch at http://127.0.0.1:7860)
def launch_gradio_demo():
    import gradio as gr

    def predict(image, dataset_name):
        if image is None:
            return None, {}, "Upload an image first."
        info = best_models[dataset_name]
        pred_c, conf, top5, overlay, lat_ms = explain_with_gradcam(
            info["res"]["model"], info["arch"], image, info["classes"]
        )
        status = "PASS (< 3000 ms)" if lat_ms < 3000 else "SLOW"
        md = (
            f"### Predicted: **{pred_c}** ({conf*100:.2f}%)\n"
            f"- Architecture: `{info['arch']}` | Params: `{info['res']['total_params']:,}` | "
            f"Size: `{info['res']['model_size_mb']} MB`\n"
            f"- CPU Latency (Inference + Grad-CAM): `{lat_ms:.1f} ms` (**{status}**)"
        )
        return overlay, top5, md

    with gr.Blocks(title="DL Project_SSS — Paddy & Mango Grad-CAM") as demo:
        gr.Markdown("# Paddy & Mango Variety Classifier (Local VS Code Grad-CAM Demo)")
        with gr.Row():
            with gr.Column():
                ds = gr.Dropdown(["mango", "paddy"], value="mango", label="Dataset")
                inp = gr.Image(type="pil", label="Upload Crop Image")
                btn = gr.Button("Classify + Grad-CAM", variant="primary")
            with gr.Column():
                out_cam = gr.Image(type="pil", label="Grad-CAM Overlay")
                out_lbl = gr.Label(num_top_classes=5, label="Top-5 Predictions")
                out_md = gr.Markdown()
        btn.click(predict, inputs=[inp, ds], outputs=[out_cam, out_lbl, out_md])
    demo.launch(server_name="127.0.0.1", server_port=7860)

print("Ready! Uncomment launch_gradio_demo() below to start the interactive web app in VS Code.")



launch_gradio_demo()