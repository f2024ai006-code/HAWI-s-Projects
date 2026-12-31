"""Recompute the public tables from saved counts. Only Python 3.10+ is needed."""
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
REF = ROOT / "reference"


def records(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def require(ok, detail):
    if not ok:
        raise ValueError(f"Mismatch in {detail}")


def scores(path, labels, support):
    """Rows are ground truth, columns are predictions, every class has support."""
    with path.open(encoding="utf-8", newline="") as stream:
        header, *rows = csv.reader(stream)
    require(header[1:] == labels == [r[0] for r in rows], f"{path} class order")
    cm = [[int(v) for v in r[1:]] for r in rows]
    require(all(len(row) == len(labels) and min(row) >= 0 for row in cm), path)
    actual = [sum(row) for row in cm]
    require(actual == [support[c] for c in labels] and min(actual) > 0, f"{path} support")
    predicted = [sum(col) for col in zip(*cm)]
    tp = [row[i] for i, row in enumerate(cm)]
    return (
        sum(tp) / sum(actual),
        mean(t / max(n, 1) for t, n in zip(tp, predicted)),
        mean(t / n for t, n in zip(tp, actual)),
        mean(2 * t / (a + b) for t, a, b in zip(tp, actual, predicted)),
    )


def compare(got, row, names, tolerance, path):
    for score, name in zip(got, names):
        require(abs(score - float(row[name])) <= tolerance, f"{path} {name}")


def verify(crop, expected):
    meta = json.loads((ROOT / "app" / "models" / crop / "inference.json").read_text())
    labels = meta["labels"]
    images = records(REF / "splits" / f"{crop}_split.csv")
    require(len({r["md5"] for r in images}) == len(images), f"{crop} duplicate files")
    require(sorted({r["label"] for r in images}) == labels, f"{crop} label map")
    require(Counter(r["split"] for r in images) == expected, f"{crop} partition totals")
    support = Counter(r["label"] for r in images if r["split"] == "test")

    baselines = records(REF / "test" / "baseline_results.csv")
    forest, cnn = [row for row in baselines if row["Dataset"] == crop.title()]
    for key, row in (("ml", forest), ("cnn", cnn)):
        path = REF / "test" / f"{crop}_{key}_confusion.csv"
        compare(scores(path, labels, support), row,
                ("Accuracy", "Precision", "Recall", "F1-score"), 5.1e-7, path)

    seeds = records(REF / crop / "seeds.csv")
    require([s["seed"] for s in seeds] == ["1", "2", "3"], f"{crop} seeds")
    selected = max(seeds, key=lambda s: float(s["val_F1"]))
    require(meta["seed_folder"] == "seed_" + selected["seed"], f"{crop} validation choice")
    results = []
    for row in seeds:
        path = REF / crop / f"seed_{row['seed']}_confusion.csv"
        values = scores(path, labels, support)
        compare(values, row, ("accuracy", "precision", "recall", "f1"), 1e-10, path)
        results.append(values)
    accuracy, _, _, f1 = zip(*results)
    summary = (f"| {crop.title()} | {float(forest['F1-score']):.4f} | "
               f"{float(cnn['F1-score']):.4f} | {mean(f1):.4f} ± {stdev(f1):.4f} | "
               f"{mean(accuracy):.4f} ± {stdev(accuracy):.4f} |")
    require(summary in (ROOT / "README.md").read_text(encoding="utf-8"), f"{crop} README")
    print(summary)


if __name__ == "__main__":
    verify("paddy", {"train": 9793, "val": 2098, "test": 2099})
    verify("mango", {"train": 3990, "val": 855, "test": 856})
    print("Verified 4 baselines, 6 ResNet-18 evaluations and both validation choices.")
