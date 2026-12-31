#!/usr/bin/env python3
"""Week 3 | AI335L. Run with --help. Imports needed for training stay optional for audits."""
from pathlib import Path
from datetime import datetime, timezone
from zipfile import ZipFile, ZIP_DEFLATED
from io import BytesIO
from hashlib import sha256, md5
import argparse, csv, os, json, random, math, time, shutil, tempfile, platform
from statistics import mean, stdev
from importlib.metadata import version
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

WEEK2 = "run_20261225_120141_523867"
FILES = {"paddy": "Original.zip", "mango": "MangoOriginal.zip"}
COUNTS = {"paddy": (9793, 2098, 2099, 35), "mango": (3990, 855, 856, 15)}
DIGEST = {
    "paddy": "98f9c577cbc5353d2b469db1217fcc5364f9265f0cb34a7fdc53859534e63c50",
    "mango": "03ea9a4416d426e5326c404d1bf61b6b942921fac998494e0ecf6b361b88d94e",
    "scores": "13902e9a8d3ae72fc96e0622caea23798821842c0a1509bba912ea0bb12a56fe",
}
METRICS = ["accuracy", "precision", "recall", "f1"]
PARTS = ["train", "val", "test"]
SEEDS = (1, 2, 3)
SIZE = 128
MU = [0.485, 0.456, 0.406]
SD = [0.229, 0.224, 0.225]
FRACTIONS = (10, 25, 50, 100)
# Matched settings isolate the architecture and learning rate comparisons.
GRID = [(arch, lr) for arch in ("resnet18", "mobilenet_v3_small") for lr in (0.0001, 0.0003)]
KNOBS = ["transfer", "augment", "dropout", "finetune"]
METHOD = ("We fine-tune an ImageNet classifier on the original Week 2 partitions "
          "and measure how many labels it needs to distinguish visually similar varieties.")


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def verified_csv(path, key):
    b = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(b).hexdigest() != DIGEST[key]:
        raise ValueError(f"{path} differs from the Week 2 report run. Do not re-split.")
    return pd.read_csv(BytesIO(b), keep_default_na=False)


def audit(folder):
    base = verified_csv(folder / "test/baseline_results.csv", "scores")
    frames = {}
    for crop, expected in COUNTS.items():
        df = verified_csv(folder / "splits" / f"{crop}_split.csv", crop)
        if not df.path.is_unique or not df.md5.is_unique or set(df.split) != set(PARTS):
            raise ValueError("Repeated files, digests or invalid split names")
        names = sorted(df.label.unique())
        label_id = {name: idx for idx, name in enumerate(names)}
        counts = pd.crosstab(df.label, df.split)[PARTS]
        found = tuple(map(int, counts.sum())) + (len(names),)
        if found != expected or (counts.values == 0).any() or not df.y.eq(df.label.map(label_id)).all():
            raise ValueError("Split size, class coverage or integer map mismatch")
        frames[crop] = df
        print(f"{crop}: train {found[0]}, validation {found[1]}, test {found[2]}, "
              f"classes {found[3]}, duplicate digests 0")
    print("Verified both split manifests and the four Week 2 result rows.")
    return frames, base


# Part 2. Paired label budgets and evaluation metrics
def subsets(df, seed):
    """Nested stratified prefixes. All subsets contain every class."""
    rng = np.random.default_rng(seed)
    pool = df[df.split == "train"]
    groups = [rng.permutation(g.index.to_numpy()) for _, g in pool.groupby("y")]
    sizes = np.array(list(map(len, groups)))
    parts = {}
    prev = set()
    for pct in FRACTIONS:
        raw = sizes * pct / 100
        n = np.floor(raw).astype(int)
        residue = round(len(pool) * pct / 100) - int(n.sum())
        n[np.argsort(n - raw, kind="stable")[:residue]] += 1
        idx = np.sort(np.concatenate([a[:k] for a, k in zip(groups, n)]))
        if n.min() < 1 or not prev.issubset(idx) or len(idx) != round(len(pool)*pct/100):
            raise ValueError("Non-nested subsets or incomplete class coverage")
        prev = set(idx)
        parts[pct] = idx
    return parts


def metrics(true, pred, k):
    true, pred = np.asarray(true, int), np.asarray(pred, int)
    if not (true.shape == pred.shape and len(true) and min(true.min(), pred.min()) >= 0
            and max(true.max(), pred.max()) < k):
        raise ValueError("Invalid prediction vector")
    cm = np.bincount(k * true + pred, minlength=k*k).reshape(k, k)
    tp = np.diag(cm)
    support, guesses = cm.sum(1), cm.sum(0)
    pr = tp / np.maximum(guesses, 1)
    rc = tp / np.maximum(support, 1)
    f1 = 2 * tp / np.maximum(guesses + support, 1)
    values = [tp.sum()/len(true), pr.mean(), rc.mean(), f1.mean()]
    return dict(zip(METRICS, map(float, values))), cm, (support, pr, rc, f1)


def budget_audit(frames):
    rows = []
    for crop, df in frames.items():
        for seed in SEEDS:
            for pct, ids in subsets(df, seed).items():
                digest = sha256("".join(df.loc[ids, "md5"]).encode()).hexdigest()
                rows.append(dict(crop=crop, seed=seed, percent=pct, count=len(ids),
                                 classes=int(df.loc[ids].y.nunique()), digest=digest))
    result = pd.DataFrame(rows)
    print(result.pivot(index=["crop", "seed"], columns="percent", values="count").to_string())
    return result


# Part 3. Archive verification and image preparation
def padded(raw):
    with Image.open(BytesIO(raw)) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        return np.asarray(ImageOps.pad(rgb, (SIZE, SIZE), Image.Resampling.BILINEAR))


def load_pixels(path, df, device):
    data = np.empty((len(df), SIZE, SIZE, 3), dtype=np.uint8)
    # Copy once from Drive. Read named members without extracting arbitrary paths.
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / "originals.zip"
        shutil.copyfile(path, local)
        with ZipFile(local) as z:
            for i, row in enumerate(df.itertuples(index=False)):
                raw = z.read(row.path)
                if md5(raw).hexdigest() != row.md5:
                    raise ValueError(f"Image identity mismatch at {row.path}")
                data[i] = padded(raw)
                if (i + 1) % 2500 == 0:
                    print("Verified and decoded", i + 1, "images", flush=True)
    return torch.from_numpy(data).permute(0, 3, 1, 2).contiguous().to(device)


def transform(x, augment=False, rng=None):
    x = x.float() / 255
    if augment:
        def draw():
            return torch.rand((len(x), 1, 1, 1), device=x.device, generator=rng)
        x = torch.where(draw() < 0.5, x.flip(-1), x)
        x = torch.where(draw() < 0.5, x.flip(-2), x)
        x = (x * (0.85 + 0.30 * draw())).clamp(0, 1)
    return (x - x.new_tensor(MU)[None, :, None, None]) / x.new_tensor(SD)[None, :, None, None]


# Part 4. Transfer learning with matched classifiers
def imports():
    global torch, nn, F, models, SummaryWriter, EventAccumulator, optuna, plt
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torchvision import models
    from torch.utils.tensorboard import SummaryWriter
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    import optuna
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt


def config(arch, lr, **changes):
    hp = dict(arch=arch, lr=lr, batch=128, transfer=True, augment=True,
              dropout=0.30, finetune=True, optimizer="AdamW")
    hp.update(changes)
    return hp


def network(hp, k, restore=False):
    pretrained = hp["transfer"] and not restore
    if hp["arch"] == "resnet18":
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        backbone = nn.Sequential(*list(net.children())[:-2])
        channels = net.fc.in_features
    else:
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        net = models.mobilenet_v3_small(weights=weights)
        backbone = net.features
        channels = net.classifier[0].in_features
    if not hp["finetune"]:
        backbone.requires_grad_(False)
    return nn.Sequential(backbone, nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Dropout(hp["dropout"]), nn.Linear(channels, k))


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def batches(ids, size):
    # A singleton at the end can break training-mode batch normalization.
    chunks = list(ids.split(size))
    if len(chunks) > 1 and len(chunks[-1]) == 1:
        last = chunks.pop()
        chunks[-1] = torch.cat([chunks[-1], last])
    return chunks


# Part 5. Epoch loop, validation and logging
def epoch(model, data, ids, hp, k, opt=None, weights=None, rng=None):
    x, y = data
    training = opt is not None
    model.train(training)
    if training and not hp["finetune"]:
        model[0].eval()
    if training:
        ids = ids[torch.randperm(len(ids), generator=rng, device=x.device)]
    losses, guesses, confidence = [], [], []
    for idx in batches(ids, hp["batch"]):
        xb, yb = transform(x[idx], training and hp["augment"], rng), y[idx]
        with torch.set_grad_enabled(training):
            if training:
                opt.zero_grad(set_to_none=True)
            logits = model(xb.contiguous(memory_format=torch.channels_last))
            if training:
                objective = F.cross_entropy(logits, yb, weight=weights)
                objective.backward()
                opt.step()
        logits = logits.detach()
        losses.append(F.cross_entropy(logits, yb, reduction="none"))
        prob, pred = logits.softmax(1).max(1)
        guesses.append(pred)
        confidence.append(prob)
    pred = torch.cat(guesses).cpu().numpy()
    truth = y[ids].cpu().numpy()
    scores, cm, pc = metrics(truth, pred, k)
    scores["loss"] = float(torch.cat(losses).mean())
    if not math.isfinite(scores["loss"]):
        raise FloatingPointError("Loss was not finite")
    return scores, pred, torch.cat(confidence).cpu().numpy(), cm, pc


def fit(folder, data, train, val, names, hp, seed, args, keep=False):
    """Best means lowest validation loss. A completed fit is a safe resume point."""
    folder.mkdir(exist_ok=True, parents=True)
    receipt = folder / "fit.json"
    model_file = folder / "best.pt"
    spec = dict(hp=hp, seed=seed, n=len(train), epochs=args.epochs, patience=args.patience,
                train_hash=sha256(np.asarray(train, dtype="<i8").tobytes()).hexdigest())
    if receipt.exists():
        record = read_json(receipt)
        if record["spec"] != spec or (keep and not model_file.is_file()):
            raise ValueError(f"Resume mismatch in {folder}")
        return record
    seed_all(seed)
    device = data[0].device
    k = len(names)
    rng = torch.Generator(device=device).manual_seed(seed)
    tr, va = [torch.as_tensor(a, device=device, dtype=torch.long) for a in (train, val)]
    net = network(hp, k).to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],
                            lr=hp["lr"], weight_decay=0.0001)
    decay = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=1, factor=0.3)
    counts = torch.bincount(data[1][tr], minlength=k).float()
    weights = len(tr) / (k * counts)
    log = folder / ("events_" + str(time.time_ns()))
    writer = SummaryWriter(str(log))
    best, best_at, start = math.inf, 0, time.perf_counter()
    history = []
    try:
        for step in range(1, args.epochs + 1):
            lr = opt.param_groups[0]["lr"]
            a = epoch(net, data, tr, hp, k, opt, weights, rng)[0]
            b = epoch(net, data, va, hp, k)[0]
            for split, scores in (("train", a), ("val", b)):
                for tag, value in scores.items():
                    writer.add_scalar(f"{tag}/{split}", value, step)
            writer.add_scalar("learning_rate", lr, step)
            writer.flush()
            history.append(dict(epoch=step, lr=lr, train=a, val=b))
            if b["loss"] < best:
                best, best_at = b["loss"], step
                state = {key: v.detach().cpu().clone() for key, v in net.state_dict().items()}
            decay.step(b["loss"])
            print(f"{folder.name} {step:02d} | loss {a['loss']:.4f}/{b['loss']:.4f} "
                  f"| validation macro F1 {b['f1']:.4f}", flush=True)
            if step - best_at >= args.patience:
                break
    finally:
        writer.close()
    seconds = time.perf_counter() - start
    record = dict(spec=spec, best_epoch=best_at, trained=len(history), seconds=seconds,
                  val=history[best_at-1]["val"], events=log.name,
                  params=sum(p.numel() for p in net.parameters()))
    if keep:
        torch.save(dict(state=state, hp=hp, labels=names, size=SIZE, mean=MU, std=SD,
                        seed=seed, epoch=best_at), model_file)
    write_json(folder / "history.json", history)
    write_json(receipt, record)
    return record


# Part 6. Validation-only Optuna tuning and one-change ablations
def choose(records):
    return max(range(len(records)), key=lambda i: (
        records[i]["val"]["f1"], -records[i]["val"]["loss"], -i))


def training_plan(folder, df, data, names, args):
    val = df.index[df.split == "val"].to_numpy()
    def run(tag, hp, seed, pct=100, keep=False):
        tr = subsets(df, seed)[pct]
        return fit(folder/tag, data, tr, val, names, hp, seed, args, keep)
    trials = []
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.RandomSampler(seed=0))
    for arch, lr in GRID:
        study.enqueue_trial(dict(arch=arch, lr=lr))

    def objective(trial):
        arch = trial.suggest_categorical("arch", sorted({a for a, _ in GRID}))
        lr = trial.suggest_categorical("lr", sorted({v for _, v in GRID}))
        fit_record = run(f"tune_{trial.number+1}", config(arch, lr), 0)
        trials.append(fit_record)
        return fit_record["val"]["f1"]

    study.optimize(objective, n_trials=len(GRID))
    study.trials_dataframe().to_csv(folder/"optuna.csv", index=False)
    wi = choose(trials)
    hp = trials[wi]["spec"]["hp"]
    records = [run(f"seed_{s}", hp, s, keep=True) for s in SEEDS]
    chosen = choose(records)
    print("Validation winner", wi+1, hp, "export seed", SEEDS[chosen])
    # Same seed, optimizer, data and schedule. Change one component per contrast.
    variants = {"Full": records[0]}
    for key, label in zip(KNOBS, ["From scratch", "No augmentation", "No dropout", "Frozen features"]):
        changed = {**hp, key: 0.0 if key == "dropout" else False}
        variants[label] = run("without_" + key, changed, 1)
    budgets = {pct: [run(f"labels_{pct}_{s}", hp, s, pct) for s in SEEDS]
               for pct in FRACTIONS[:-1]}
    budgets[100] = records
    selected = dict(winner=wi+1, export_seed=SEEDS[chosen], hp=hp,
                    split_sha256=DIGEST[folder.name], criterion="validation macro F1")
    write_json(folder/"selection.json", selected)
    return trials, records, variants, budgets, selected


def restore(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = network(ck["hp"], len(ck["labels"]), restore=True)
    net.load_state_dict(ck["state"])
    return net.to(device).eval(), ck


# Part 7. Held-out evaluation, confusion matrices and deployment
def save_plot(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=185, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def matrix(cm, names, title, path):
    fig, ax = plt.subplots(figsize=(12, 10) if len(names)>20 else (9, 7))
    rate = cm / cm.sum(1, keepdims=True).clip(min=1)
    im = ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
    for i, j in zip(*np.nonzero(cm)):
        ax.text(j, i, str(cm[i,j]), ha="center", va="center",
                fontsize=7 if len(names)>20 else 9, color="white" if rate[i,j]>.54 else "#12364D")
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set(xlabel="Predicted variety", ylabel="True variety", title=title)
    fig.colorbar(im, ax=ax, shrink=.75, label="Fraction of true class")
    save_plot(fig, path)


def evaluate(folder, df, data, names, records, selected):
    device = data[0].device
    test = df[df.split == "test"]
    ids = torch.as_tensor(test.index.to_numpy(), device=device)
    result = []
    for s, record in zip(SEEDS, records):
        dest = folder / f"seed_{s}"
        net, ck = restore(dest/"best.pt", device)
        score, pred, prob, cm, pc = epoch(net, data, ids, ck["hp"], len(names))
        row = dict(seed=s, **score, seconds=record["seconds"], params=record["params"],
                   best_epoch=record["best_epoch"], val_F1=record["val"]["f1"])
        result.append(row)
        guesses = test[["path", "label", "md5", "y"]].copy()
        guesses["prediction"] = np.array(names)[pred]
        guesses["pred_id"] = pred
        guesses["confidence"] = prob
        guesses.to_csv(dest/"test_predictions.csv", index=False)
        pd.DataFrame(cm, index=names, columns=names).to_csv(dest/"confusion.csv")
        pd.DataFrame(dict(label=names, support=pc[0], precision=pc[1], recall=pc[2],
                          f1=pc[3])).to_csv(dest/"per_class.csv", index=False)
        if s == selected["export_seed"]:
            matrix(cm, names, f"{folder.name.title()} test set, seed {s}", folder/"confusion.png")
            explain(folder, net, data[0], guesses)
            export_model(folder, net, names, dest, data[0][ids[:2]])
    pd.DataFrame(result).to_csv(folder/"seeds.csv", index=False)
    return result


def export_model(folder, model, names, dest, pixels):
    cpu = model.cpu().eval()
    sample = transform(pixels.cpu())
    output = folder/"week4.pt"
    with torch.inference_mode():
        traced = torch.jit.trace(cpu, sample[:1])
        torch.jit.save(traced, str(output))
        loaded = torch.jit.load(str(output), map_location="cpu").eval()
        torch.testing.assert_close(loaded(sample), cpu(sample), atol=1e-4, rtol=1e-4)
        elapsed = []
        for _ in range(12):
            start = time.perf_counter()
            loaded(sample[:1])
            elapsed.append(1000*(time.perf_counter() - start))
    write_json(folder/"inference.json", dict(
        labels=names, input="BCHW RGB float32, EXIF transpose, bilinear black pad, /255",
        size=SIZE, mean=MU, std=SD, seed_folder=dest.name, format="TorchScript",
        cpu_ms=float(np.median(elapsed[2:])), bytes=output.stat().st_size,
        sha256=sha256(output.read_bytes()).hexdigest(), verified_examples=2))


# Part 8. Grad-CAM and error hypotheses based on measured image properties
def gradcam(net, input_tensor):
    with torch.enable_grad():
        activation = net[0](input_tensor.requires_grad_(True))
        logits = net[1:](activation)
        pred = int(logits.argmax(1).item())
        grad = torch.autograd.grad(logits[0, pred], activation)[0]
        cam = (activation * grad.mean((2, 3), keepdim=True)).sum(1, keepdim=True).relu()
        cam = F.interpolate(cam, size=(SIZE, SIZE), mode="bilinear", align_corners=False)
    heat = cam.detach().cpu().numpy()[0, 0]
    return pred, heat / max(1e-12, float(heat.max()))


def explanation(raw, heat, row, reference):
    valid = raw.max(2) > 0
    gray = raw.mean(2)
    contrast = float(gray[valid].std()) if valid.any() else 0
    outside = float(heat[~valid].sum() / max(1e-9, heat.sum()))
    same = reference[(reference.label == row.label) & (reference.prediction == row.prediction)]
    if heat.max() == 0:
        return "No positive Grad-CAM response. Check whether negative evidence dominates this choice."
    if outside > .2:
        return f"{outside:.0%} of map intensity lies on black pixels. The border may distract the model."
    if contrast < 28:
        return f"Intensity SD is {contrast:.1f}/255. Weak contrast may hide distinguishing texture."
    if row.confidence < .55:
        return f"Top score {row.confidence:.1%}. Similar visual cues may leave the two varieties ambiguous."
    if len(same) > 1:
        return (f"{len(same)} errors repeat this label pair. Shared shape or colour may outweigh finer details.")
    y, x = np.unravel_index(heat.argmax(), heat.shape)
    region = ("upper" if y < SIZE/2 else "lower") + (" left" if x < SIZE/2 else " right")
    return f"Peak response in the {region}. Reliance on one local patch may hide overall shape."


def explain(folder, net, pixels, frame):
    wrong = frame[frame.y != frame.pred_id].sort_values(["confidence", "path"], ascending=[False, True])
    right = frame[frame.y == frame.pred_id].sort_values(["confidence", "path"], ascending=[False, True])
    for kind, examples in [("errors", wrong), ("correct", right)]:
        if examples.empty:
            pd.DataFrame(columns=["sample","true","predicted","score","interpretation"]).to_csv(
                folder/f"{kind}.csv", index=False)
            continue
        # Diversify true labels first, then fill any vacancies without repeating a file.
        order = pd.concat([examples.drop_duplicates("label"), examples]).drop_duplicates("path").head(5)
        fig, axes = plt.subplots(len(order), 2, figsize=(7, 3.1*len(order)), squeeze=False)
        rows = []
        for pos, (idx, row) in enumerate(order.iterrows()):
            raw = pixels[idx].permute(1, 2, 0).cpu().numpy()
            pred, heat = gradcam(net, transform(pixels[idx:idx+1]))
            if pred != row.pred_id:
                raise ValueError("Grad-CAM and saved class disagree")
            reason = (explanation(raw, heat, row, wrong) if kind == "errors"
                      else "Correct prediction. Inspect the highlighted region for background reliance.")
            rows.append(dict(sample=Path(row.path).name, true=row.label, predicted=row.prediction,
                             score=round(float(row.confidence), 4), interpretation=reason))
            for ax in axes[pos]:
                ax.imshow(raw)
                ax.axis("off")
            axes[pos, 0].set_title(f"{pos+1}. True · {row.label}", fontsize=10)
            axes[pos, 1].imshow(heat, cmap="inferno", alpha=0.52*heat, vmin=0, vmax=1)
            axes[pos, 1].set_title(f"{row.prediction} ({row.confidence:.1%})", fontsize=10)
        pd.DataFrame(rows).to_csv(folder/f"{kind}.csv", index=False)
        save_plot(fig, folder/f"{kind}.png")


# Part 9. Curves read back from TensorBoard
def curves(folder, records):
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.2))
    for col, (seed, fit_row) in enumerate(zip(SEEDS, records)):
        source = folder/f"seed_{seed}"/fit_row["events"]
        events = EventAccumulator(str(source), size_guidance={"scalars": 0}).Reload()
        for row, metric in enumerate(["loss", "accuracy"]):
            ax = axes[row, col]
            for split, color in [("train", "#007266"), ("val", "#C2540B")]:
                points = events.Scalars(f"{metric}/{split}")
                if [p.step for p in points] != list(range(1, fit_row["trained"] + 1)):
                    raise ValueError("Missing or duplicated TensorBoard epoch")
                ax.plot([p.step for p in points], [p.value for p in points],
                        ".-", color=color, label=split)
            ax.axvline(fit_row["best_epoch"], ls=":", color="#455569", label="saved")
            ax.set(title=f"Seed {seed} · {metric}", xlabel="Epoch", ylabel=metric.capitalize())
            ax.grid(alpha=.18)
            if row == col == 0:
                ax.legend(fontsize=8)
    save_plot(fig, folder/"curves.png")


def plusminus(xs):
    return f"{mean(xs):.4f} ± {stdev(xs):.4f}"


def tuning_rows(trials, final, variants, budgets, winner):
    rows = []
    def add(name, fit_row):
        spec = fit_row["spec"]
        h = spec["hp"]
        rows.append({"Run": name, "Seed": spec["seed"], "Backbone": h["arch"],
                     "LR": h["lr"], "Batch": h["batch"], "Optimizer": h["optimizer"],
                     "Dropout": h["dropout"], "Epochs": fit_row["trained"],
                     "Saved": fit_row["best_epoch"], "Val F1": round(fit_row["val"]["f1"], 6)})
    for i, r in enumerate(trials, 1):
        add(f"Trial {i}" + (" (best)" if i == winner else ""), r)
    for i, r in zip(SEEDS, final):
        add(f"Final {i}", r)
    for name, r in list(variants.items())[1:]:
        add(name, r)
    for pct in FRACTIONS[:-1]:
        for i, r in zip(SEEDS, budgets[pct]):
            add(f"{pct}% labels", r)
    return pd.DataFrame(rows)


def table_md(df):
    def line(values):
        return "| " + " | ".join(str(x).replace("|", "/") for x in values) + " |"
    return "\n".join([line(df.columns), line(["---"]*len(df.columns))] +
                     [line(r) for r in df.itertuples(index=False, name=None)])


# Part 10. Results, ablation effects and interpretation
def summarize(folder, base, plan, scores):
    trials, final, variants, budgets, selected = plan
    crop = folder.name
    runs = tuning_rows(trials, final, variants, budgets, selected["winner"])
    runs.to_csv(folder/"hyperparameters.csv", index=False)
    seed_table = pd.DataFrame(scores)
    ref = base[base.Dataset.str.lower() == crop]
    summary = []
    for _, row in ref.iterrows():
        forest = "Forest" in row.Model
        params = "n/a" if forest else str(97987 if crop == "paddy" else 95407)
        summary.append(["Week 2 forest" if forest else "Week 2 CNN"] +
                       [f"{row[k]:.4f}" for k in ("Accuracy", "Precision", "Recall", "F1-score")] +
                       [params, f"{row['Training time (s)']:.1f}"])
    summary.append([selected["hp"]["arch"]] +
                   [plusminus(list(seed_table[k])) for k in METRICS] +
                   [str(scores[0]["params"]), plusminus(list(seed_table["seconds"]))])
    results = pd.DataFrame(summary, columns=["Model", "Accuracy", "Precision", "Recall", "F1",
                                             "Params", "Time (s)"])
    full = variants["Full"]["val"]["f1"]
    ab = []
    for name, rec in variants.items():
        hp = rec["spec"]["hp"]
        f1 = rec["val"]["f1"]
        ab.append([name] + ["Yes" if hp[k] else "No" for k in KNOBS] +
                  [round(f1, 5), round(100*(f1-full), 3)])
    ab = pd.DataFrame(ab, columns=["Configuration","Transfer","Augment","Dropout","Tune body",
                                    "Val F1","Delta (pp)"])
    frac = []
    for pct, rows in budgets.items():
        f = [r["val"]["f1"] for r in rows]
        frac.append([pct, rows[0]["spec"]["n"], *f, mean(f), stdev(f)])
    frac = pd.DataFrame(frac, columns=["Labels (%)","Images","Seed 1","Seed 2","Seed 3","Mean","SD"])
    tables = {"Results": results, "Hyperparameters": runs, "Ablation": ab,
              "Label efficiency": frac.round(5), "Three test runs": seed_table.round(5)}
    for name, df in tables.items():
        df.to_csv(folder/(name.lower().replace(" ", "_")+".csv"), index=False)
    curves(folder, final)
    fig, ax = plt.subplots(figsize=(9, 4))
    axis = np.arange(4)
    for i, (name, vals, color) in enumerate([
        ("Week 2 forest", ref.iloc[0,2:6].to_numpy(float), "#485F78"),
        ("Week 2 CNN", ref.iloc[1,2:6].to_numpy(float), "#B95721"),
        ("Proposed", seed_table[METRICS].mean().values, "#00746C")]):
        ax.bar(axis + .26*(i-1), vals, .25, label=name, color=color,
               yerr=seed_table[METRICS].std().values if i == 2 else None, capsize=3)
    ax.set_xticks(axis, ["Accuracy","Macro precision","Macro recall","Macro F1"])
    ax.set_ylim(0, 1.14)
    ax.legend(ncol=3, loc="upper center", frameon=False)
    ax.set_ylabel("Test score")
    save_plot(fig, folder/"comparison.png")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].barh(ab.Configuration, ab["Val F1"], color=["#00746C"] + ["#54738A"]*4)
    axes[0].set(xlim=(0,1), xlabel="Validation macro F1", title="One change at a time, seed 1")
    axes[1].errorbar(frac["Labels (%)"], frac.Mean, yerr=frac.SD, fmt="o-", capsize=4, color="#00746C")
    axes[1].set(xlabel="Training labels (%)", ylabel="Validation macro F1",
                title="Label efficiency, mean ± sample SD", xticks=FRACTIONS, ylim=(0,1.05))
    save_plot(fig, folder/"ablation.png")
    seed = selected["export_seed"]
    cm = pd.read_csv(folder/f"seed_{seed}"/"confusion.csv", index_col=0)
    arr = cm.to_numpy().copy()
    np.fill_diagonal(arr, 0)
    i, j = np.unravel_index(arr.argmax(), arr.shape)
    nerr = int(arr.sum())
    proposed = seed_table.f1.mean()
    target = .80 if crop == "paddy" else .90
    best = trials[selected["winner"]-1]
    info = read_json(folder/"inference.json")
    errors = pd.read_csv(folder/"errors.csv")
    full_mean = frac.Mean.iloc[-1]
    retention = f"{frac.Mean.iloc[1]/full_mean:.1%}" if full_mean else "undefined (zero denominator)"
    notes = {}
    notes["Tuning"] = (f"Trial {selected['winner']} ranked first by validation macro F1 "
        f"({best['val']['f1']:.4f}). It used {selected['hp']['arch']} at LR {selected['hp']['lr']} "
        f"and reached its minimum validation loss at epoch {best['best_epoch']}. "
        "The four screening runs shared seed 0. The three test runs used fresh seeds.")
    notes["Stability"] = (f"Test macro F1 ranged from {seed_table.f1.min():.4f} to "
        f"{seed_table.f1.max():.4f} across seeds 1, 2 and 3. Its sample SD was "
        f"{seed_table.f1.std():.4f}. Three runs describe sensitivity to training randomness "
        "on one split. They do not measure uncertainty across unseen farms.")
    gaps = [100*(proposed-v) for v in ref["F1-score"]]
    notes["Comparison"] = (f"Mean macro F1 was {proposed:.4f}. The changes were {gaps[0]:+.2f} "
        f"percentage points against the forest and {gaps[1]:+.2f} against the CNN. "
        f"The proposal target of {target:.2f} was {'met' if proposed >= target else 'missed'}. " +
        ("One possible reason for the gap is that colour and edge statistics already separate these "
         "controlled images well. The ablations below test whether adaptation helped."
         if gaps[0] < 0 else "A positive point estimate alone does not establish a general advantage."))
    saved = final[seed-1]
    last = read_json(folder/f"seed_{seed}"/"history.json")[-1]
    notes["Learning curves"] = (f"Seed {seed} had the best validation macro F1 among the final runs. "
        f"The checkpoint at epoch {saved['best_epoch']} had validation loss {saved['val']['loss']:.4f}. "
        f"At the last epoch ({saved['trained']}), validation loss was {last['val']['loss']:.4f} "
        f"and training loss was {last['train']['loss']:.4f}. Training uses augmented images.")
    notes["Ablation"] = " ".join(
        [f"The full configuration scored {full:.4f} on validation."] +
        [f"{r[0]} changed macro F1 by {r[-1]:+.2f} points relative to full."
         for r in ab.itertuples(index=False, name=None) if r[0] != "Full"] +
        ["These estimates use a single paired seed."])
    notes["Labels"] = (f"With {int(frac.Images.iloc[1]):,} training images, the 25% model retained "
        f"{retention} of the full-label validation macro F1. The proposal aimed for at least 90%. "
        "The fraction study reuses validation-selected settings from full supervision.")
    notes["Errors"] = (f"Seed {seed} made {nerr} errors on {int(cm.values.sum())} images. " +
        (f"The largest off-diagonal cell was {cm.index[i]} predicted as {cm.columns[j]} "
         f"({arr[i,j]} images). " if nerr else "There were no incorrect predictions. ") +
        f"The figure covers {len(errors)} distinct mistakes. Cases are sorted by confidence, "
        "prioritising different true classes. The proposed causes are hypotheses.")
    notes["Deployment"] = (f"The verified TorchScript model is {info['bytes']/2**20:.2f} MiB. "
        f"Median model-only CPU time was {info['cpu_ms']:.2f} ms per image after two warm-ups. "
        "This excludes decoding, explanations and web overhead.")
    notes["Context"] = ("Tabassum et al. (arXiv 2601.04727) used a different evaluation protocol. "
        "Their accuracy cannot establish a macro F1 gain here. The matched comparisons use "
        "the Week 2 test images and the same averaging rule.")
    return dict(notes=notes, tables=tables, errors=errors, selected=selected)


# Part 11. Publish measured results to a local README and draft report
def report(root, outputs):
    from docx import Document
    from docx.shared import Inches, Pt
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.enum.section import WD_SECTION, WD_ORIENT
    from reportlab.pdfgen import canvas
    from reportlab.lib.utils import ImageReader
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Paragraph, Table, TableStyle
    from xml.sax.saxutils import escape

    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(11)
    pdf = canvas.Canvas(str(root/"Week3_Results.pdf"))
    pdf.setTitle("Paddy and mango variety classification, Week 3")
    md = ["# Week 3. Paddy and mango variety classification", METHOD,
          "Run 02_proposed_model.ipynb in order or use python 02_proposed_model.py --project PATH.",
          "Test results use seeds 1, 2 and 3. SD uses n−1. P, R and F1 are macro averages. "
          "Time is fit and validation in seconds. Week 2 is a single run. "
          "Settings were chosen by validation macro F1 after checkpointing on validation loss.",
          "The run metadata, split hashes, TensorBoard events, training histories, predictions, "
          "class order, CPU timing and TorchScript files are kept in the private run folder."]
    page = 0
    def start(title, wide=False):
        nonlocal page
        if page:
            pdf.showPage()
            sec = doc.add_section(WD_SECTION.NEW_PAGE)
        else:
            sec = doc.sections[0]
        page += 1
        w, h = (842,595) if wide else (595,842)
        sec.orientation = WD_ORIENT.LANDSCAPE if wide else WD_ORIENT.PORTRAIT
        sec.page_width, sec.page_height = Pt(w), Pt(h)
        sec.left_margin = sec.right_margin = Pt(40)
        sec.top_margin = sec.bottom_margin = Pt(38)
        pdf.setPageSize((w,h))
        pdf.setFillColorRGB(.08,.14,.2)
        pdf.setFont("Helvetica-Bold",16)
        pdf.drawString(40,h-50,title)
        doc.add_heading(title, level=1)
        pdf.setFont("Helvetica",9)
        pdf.drawCentredString(w/2,20,f"F2024AI006    |    AI335L    |    Week 3    |    {page}")
        return h - 72

    def paragraph(s, y, width=515):
        doc.add_paragraph(s)
        p = Paragraph(escape(s), ParagraphStyle("body", fontName="Helvetica", fontSize=11, leading=15))
        _, height = p.wrap(width, 800)
        p.drawOn(pdf,40,y-height)
        return y-height-12

    def grid(df, y, widths):
        rows = [list(df.columns)] + [list(map(str,r)) for r in df.itertuples(index=False,name=None)]
        native = doc.add_table(rows=0, cols=len(widths))
        native.style = "Table Grid"
        native.autofit = False
        for col, w in zip(native.columns,widths):
            col.width = Pt(w)
        wrapped = []
        for i, values in enumerate(rows):
            cells = native.add_row().cells
            line = []
            for c, v, w in zip(cells, values, widths):
                c.width = Pt(w)
                p = c.paragraphs[0]
                p.paragraph_format.space_after = Pt(1)
                r = p.add_run(v)
                r.font.size = Pt(9)
                r.bold = i == 0
                if i == 0:
                    shade = OxmlElement("w:shd")
                    shade.set(qn("w:fill"),"DDDFE2")
                    c._tc.get_or_add_tcPr().append(shade)
                style = ParagraphStyle("entry",fontName="Helvetica" if i else "Helvetica-Bold",
                                       fontSize=8.3, leading=10)
                line.append(Paragraph(escape(v), style))
            wrapped.append(line)
        tab = Table(wrapped, colWidths=widths)
        tab.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#DDDFE2")),
                                 ("GRID",(0,0),(-1,-1),.4,colors.grey),
                                 ("VALIGN",(0,0),(-1,-1),"MIDDLE")]))
        _, height = tab.wrap(sum(widths),1000)
        tab.drawOn(pdf,40,y-height)
        return y-height-16

    start("Deep Learning Semester Project, Week 3")
    y = 708
    for s in ["NASTP Institute of Information Technology","Department of Computing",
              "BS Artificial Intelligence, Fall 2024","Paddy and Mango Variety Classification",
              "AI335L Deep Learning Lab","Submitted to Sir Muhammad Haseeb"]:
        y = paragraph(s,y)
    roster = [["Muhammad Ibrahim Naveed","F2024AI006"], ["M. Aliyan","F2024AI043"],
              ["Abdul Wahab","F2024AI016"], ["Hussain Afroz Khan","F2024AI035"]]
    y = grid(pd.DataFrame(roster,columns=["Group members","Roll no."]),y,[315,180])
    y = paragraph(METHOD, y-16)
    paragraph("Experiment folder  " + root.name, y)
    for crop, pack in outputs.items():
        title = crop.title()
        notes, tables = pack["notes"], pack["tables"]
        md += ["## " + title] + [f"### {k}\n\n{table_md(v)}" for k, v in tables.items()]
        md += list(notes.values())
        md += ["### Error analysis",table_md(pack["errors"])]
        path = root/crop
        for j, (key, widths, note) in enumerate([
                ("Results",[145,112,111,108,96,72,112],"Comparison"),
                ("Hyperparameters",[102,40,137,62,52,66,61,55,60,79],"Tuning"),
                ("Three test runs",[47,77,74,65,66,65,87,92,82,87],"Stability"),
                ("Ablation",[130,80,88,84,86,85,95],"Ablation"),
                ("Label efficiency",[91,70,79,79,79,74,74],"Labels")],1):
            y = start(f"4.{j}   {title}   {key}", True)
            y = grid(tables[key], y, widths)
            y = paragraph(notes[note],y,750)
            if key == "Results":
                paragraph("Accuracy is per image. Precision, recall and F1 use equal class weights. "
                          "Proposed results give mean ± sample SD. Week 2 gives one observation. "
                          "Time covers training and monitoring only.", y, 750)
        for fig, caption in [("curves","TensorBoard loss and accuracy"), ("comparison","Baseline comparison"),
                             ("ablation","Ablation and label efficiency"), ("confusion","Test confusion matrix"),
                             ("errors","Incorrect predictions and Grad-CAM"), ("correct","Correct predictions and Grad-CAM")]:
            src = path/f"{fig}.png"
            if not src.exists():
                continue
            wide = fig in {"curves","comparison","ablation"}
            y = start(f"Chapter 4   {title}   {caption}", wide)
            with Image.open(src) as im:
                w,h = im.size
            scale = min((750 if wide else 501)/w,(400 if wide else 638)/h)
            doc.add_picture(str(src),width=Pt(w*scale))
            pdf.drawImage(ImageReader(str(src)), ((842 if wide else 595)-w*scale)/2,
                          y-h*scale,w*scale,h*scale)
            paragraph(caption + f". {title}, validation-selected seed {pack['selected']['export_seed']}."
                      if not wide else caption + ". Validation selects the model.", y-h*scale-12)
        y = start(f"4.6   {title}   Error analysis",True)
        y = grid(pack["errors"], y, [154,100,102,60,333])
        paragraph(notes["Errors"], y, 750)
        y = start(f"Chapter 5   {title}   Discussion")
        for k in ("Comparison","Learning curves","Ablation","Labels","Errors","Deployment","Context"):
            y = paragraph(notes[k],y)
    doc.save(root/"Week3_Results.docx")
    pdf.save()
    (root/"README.md").write_text("\n\n".join(md)+"\n",encoding="utf8")


# Part 12. Orchestration, restart protection and artifact checks
def validate(root, outputs):
    checks = {}
    for crop, item in outputs.items():
        folder = root/crop
        selected = item["selected"]
        ntest = COUNTS[crop][2]
        sums = []
        for s in SEEDS:
            sub = folder/f"seed_{s}"
            cm = pd.read_csv(sub/"confusion.csv",index_col=0)
            pred = pd.read_csv(sub/"test_predictions.csv")
            scored, tab, _ = metrics(pred.y, pred.pred_id, len(cm))
            if len(pred) != ntest or not np.array_equal(cm.to_numpy(), tab):
                raise ValueError("Test count or confusion mismatch")
            sums.append(scored["f1"])
        table = pd.read_csv(folder/"seeds.csv")
        if list(table.seed) != list(SEEDS) or not np.allclose(sums, table.f1):
            raise ValueError("Test scores disagree with predictions")
        for f in ["week4.pt","inference.json","curves.png","confusion.png","ablation.png",
                  "comparison.png","hyperparameters.csv","results.csv","errors.csv"]:
            if (folder/f).stat().st_size == 0:
                raise ValueError(f"Empty output {f}")
        checks[crop] = dict(test_images=ntest, seeds=list(SEEDS), mean_f1=mean(sums),
                            sd_f1=stdev(sums), export_seed=selected["export_seed"],
                            five_errors_shown=len(item["errors"]) >= 5)
        if len(item["errors"]) < 5:
            print(crop, "has fewer than five errors. All available errors are included.")
    write_json(root/"checks.json",checks)
    print(json.dumps(checks,indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",type=Path,default=Path("/content/drive/MyDrive/DL_Project")
                        if Path("/content/drive/MyDrive").is_dir() else Path.cwd())
    parser.add_argument("--week2",type=Path,help="Verified run directory containing splits/ and test/")
    parser.add_argument("--audit",action="store_true",help="Only validate manifests, scores and budgets")
    parser.add_argument("--epochs",type=int,default=12)
    parser.add_argument("--patience",type=int,default=3)
    parser.add_argument("--resume",type=Path,help="Continue a matching Week3_outputs/run_* directory")
    args = parser.parse_args(argv)
    if args.epochs < 2 or not 1 <= args.patience < args.epochs:
        parser.error("Set epochs > patience >= 1.")
    prev = args.week2 or args.project/"Week2_outputs"/WEEK2
    frames, base = audit(prev)
    budgets = budget_audit(frames)
    print(base.to_string(index=False))
    if args.audit:
        return
    for name in FILES.values():
        p = args.project/name
        if not p.is_file():
            raise FileNotFoundError(f"Missing {p}. Check the Drive shortcut or copy the original archive.")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    imports()
    packages = ["torch","torchvision","optuna","tensorboard","Pillow","numpy","pandas",
                "matplotlib","python-docx","reportlab"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    spec = dict(protocol=3, week2=WEEK2, split_hashes=DIGEST, epochs=args.epochs,
                patience=args.patience, size=SIZE, grid=[list(x) for x in GRID],
                versions={k:version(k) for k in packages}, python=platform.python_version(),
                device=torch.cuda.get_device_name(0) if device.type=="cuda" else "CPU")
    parent = (args.project/"Week3_outputs").resolve()
    if args.resume:
        root = args.resume.resolve()
        if root.parent != parent or not root.name.startswith("run_") or read_json(root/"run.json") != spec:
            raise ValueError("Use the matching Week 3 run folder, software, hardware and settings.")
    else:
        root = parent/datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S_%f")
        root.mkdir(parents=True,exist_ok=False)
        write_json(root/"run.json",spec)
    print("Output folder",root,flush=True)
    budgets.to_csv(root/"label_audit.csv",index=False)
    outputs = {}
    for crop, df in frames.items():
        print("Starting",crop,flush=True)
        folder = root/crop
        folder.mkdir(exist_ok=True)
        names = sorted(df.label.unique())
        data = (load_pixels(args.project/FILES[crop], df, device),
                torch.tensor(df.y.to_numpy(), device=device, dtype=torch.long))
        plan = training_plan(folder,df,data,names,args)
        # Test predictions can only be made after all decisions for this crop are saved.
        scores = evaluate(folder,df,data,names,plan[1],plan[-1])
        outputs[crop] = summarize(folder,base,plan,scores)
        print(outputs[crop]["tables"]["Results"].to_string(index=False))
        report(root,outputs)
        del data
        if device.type == "cuda":
            torch.cuda.empty_cache()
    validate(root,outputs)
    # A small review bundle excludes weights, raw data and event files.
    with ZipFile(root/"Week3_Evidence.zip","w",compression=ZIP_DEFLATED) as z:
        for f in sorted(root.rglob("*")):
            if f.is_file() and f.suffix.lower() in {".md",".pdf",".docx",".csv",".json",".png"}:
                z.write(f,f.relative_to(root))
    print("Finished. Check the figures, error hypotheses and README in",root)
    return root


if __name__ == "__main__":
    main()
