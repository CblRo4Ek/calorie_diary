"""Run the YOLO11n seed and training-set-size experiments."""
import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/fpb_myfoodrepo_full"
INITIAL = ROOT / "models/yolo11n_coco.pt"
REFERENCE = ROOT / "models/food_yolo11n_20261110_182310_642183"
SEEDS = (42, 17, 73)
FRACTIONS = (10, 25, 50, 100)
JOBS = [(100, seed) for seed in SEEDS] + [(p, 42) for p in FRACTIONS[:-1]]
METRIC = "metrics/mAP50-95(B)"
DEFAULT_EPOCHS = 5


def short_schedule(epochs):
    if epochs > 10:
        return {}
    return {"warmup_epochs": min(1.0, epochs / 5), "close_mosaic": 1}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(work, epochs):
    work.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((DATA / "data.yaml").read_text())
    hashes = {s: digest(DATA / f"{s}.txt") for s in ("train", "val", "test")}
    import torch
    import ultralytics
    spec = dict(epochs=epochs, seeds=SEEDS, fractions=FRACTIONS, subset_seed=42,
                split_sha256=hashes, manifest_sha256=digest(DATA / "manifest.jsonl"),
                weights_sha256=digest(INITIAL), optimizer="AdamW", lr0=0.000024,
                momentum=0.9, warmup_bias_lr=0.0, batch=8, imgsz=640,
                torch=torch.__version__, ultralytics=ultralytics.__version__,
                **short_schedule(epochs))
    spec_text = json.dumps(spec, indent=2)
    spec_path = work / "protocol.json"
    if spec_path.exists() and spec_path.read_text() != spec_text:
        raise ValueError(f"Условия эксперимента изменились: {spec_path}")
    spec_path.write_text(spec_text)
    paths = (DATA / "train.txt").read_text().splitlines()
    random.Random(42).shuffle(paths)
    for percent in FRACTIONS:
        listing = DATA / "train.txt"
        if percent < 100:
            selected = paths[:round(len(paths) * percent / 100)]
            listing = work / f"train_{percent}.txt"
            listing.write_text("".join(f"{DATA / p}\n" for p in selected))
        cfg = dict(config, path=str(DATA), train=str(listing),
                   val=str(DATA / "val.txt"), test=str(DATA / "test.txt"))
        (work / f"data_{percent}.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True))


def train(work, percent, seed, epochs, device):
    from ultralytics import YOLO
    folder = work / f"p{percent}_s{seed}"
    last = folder / "weights/last.pt"
    metric_file = folder / "results.csv"
    best = folder / "weights/best.pt"
    if metric_file.exists() and best.exists():
        with metric_file.open() as stream:
            history = list(csv.DictReader(stream))
        if history and int(history[-1]["epoch"]) == epochs:
            return
    if last.exists():
        YOLO(str(last)).train(resume=True, device=device)
    else:
        YOLO(str(INITIAL)).train(
            data=str(work / f"data_{percent}.yaml"), project=str(work), name=folder.name,
            exist_ok=True, epochs=epochs, seed=seed, deterministic=True, device=device,
            batch=8, imgsz=640, workers=0, optimizer="AdamW", lr0=0.000024,
            momentum=0.9, warmup_bias_lr=0, plots=False, verbose=False,
            **short_schedule(epochs))


def summarize(work, epochs):
    """Compare the best validation epoch of each completed training run."""
    import matplotlib.pyplot as plt

    rows = []
    for percent, seed in JOBS:
        folder = work / f"p{percent}_s{seed}"
        results = folder / "results.csv"
        if not results.is_file():
            raise ValueError(f"Для отчёта требуется завершить обучение {folder.name}.")
        history = pd.read_csv(results, skipinitialspace=True)
        if list(history["epoch"]) != list(range(1, epochs + 1)) or not (folder / "weights/best.pt").is_file():
            raise ValueError(f"Запуск ещё не завершён: {folder.name}")
        if history[METRIC].isna().any():
            raise ValueError(f"Пустые метрики в {folder.name}")
        best = history.loc[history[METRIC].idxmax()]
        rows.append(dict(train_percent=percent, seed=seed, best_epoch=int(best["epoch"]),
                         val_mAP50_95=best[METRIC]))
    scores = pd.DataFrame(rows)
    scores.to_csv(work / "scores.csv", index=False)
    full = scores.loc[scores.train_percent == 100, "val_mAP50_95"]
    one_epoch = pd.read_csv(REFERENCE / "metrics.csv").set_index("split").at["val", "mAP50-95"]
    curve = scores[scores.seed == 42].set_index("train_percent").sort_index().val_mAP50_95
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(curve.index, curve * 100, "o-")
    ax.set(xticks=FRACTIONS, xlabel="Доля обучающих изображений, %", ylabel="mAP50–95 на val, %",
           title=f"YOLO11n · {epochs} эпох · seed 42")
    fig.tight_layout()
    fig.savefig(work / "learning_curve.png", dpi=160)
    plt.close(fig)
    gain = (curve.loc[100] - curve.loc[50]) * 100
    conclusion = ("На переходе от 50% к 100% качество выросло. Это аргумент в пользу проверки на большем наборе."
                  if gain > 0 else "На переходе от 50% к 100% прироста качества не наблюдалось.")
    text = (f"При обучении на 100% данных средний mAP50–95 на val по трём seed равен "
            f"{full.mean()*100:.3f}% ± {full.std(ddof=1)*100:.3f} п. п. (выборочное стандартное отклонение).\n"
            f"Сохранённый одноэпоховый запуск с seed 42 дал {one_epoch*100:.3f}%. "
            f"Разница для того же seed после длинного обучения составляет {(curve.loc[100]-one_epoch)*100:+.3f} п. п.\n"
            f"Изменение с 50% до 100% составило {gain:+.3f} п. п. {conclusion} "
            "Кривая получена для одного seed. При фиксированном числе эпох увеличение выборки "
            "также увеличивает число шагов оптимизатора.")
    reference = json.loads((REFERENCE / "run.json").read_text())
    if any(digest(DATA / f"{split}.txt") != reference["split_sha256"][split] for split in ("train", "val")):
        text += "\nСписки train или val отличаются от одноэпохового запуска. Разница метрик включает влияние состава выборок."
    elif digest(DATA / "manifest.jsonl") != reference["manifest_sha256"]:
        text += "\nСписки train и val совпадают с одноэпоховым запуском. Хеш манифеста отличается, поэтому идентичность разметки между запусками не подтверждена."
    if digest(INITIAL) != reference["source_weights_sha256"]:
        text += "\nИсходные веса отличаются от весов инициализации одноэпохового запуска."
    if short_schedule(epochs):
        text += "\nУ короткой серии свои параметры разогрева и отключения Mosaic. Сравнение с сохранённой одной эпохой отражает различия протоколов обучения."
    (work / "summary.txt").write_text(text, encoding="utf-8")
    return scores, text


def overlaps(box, boxes):
    """IoU of one xyxy box against zero or more xyxy boxes."""
    intersection = np.maximum(0, np.minimum(box[2:], boxes[:, 2:]) -
                              np.maximum(box[:2], boxes[:, :2])).prod(axis=1)
    union = np.prod(box[2:] - box[:2]) + (boxes[:, 2:] - boxes[:, :2]).prod(axis=1) - intersection
    return intersection / np.maximum(union, 1e-12)


def compare_boxes(truth, predictions, matrix):
    # GT and prediction rows start with class, x1, y1, x2, y2 (normalized).
    # Greedy one-to-one spatial matching allows wrong-class matches off the diagonal.
    ious = np.array([overlaps(p[1:5], truth[:, 1:5]) for p in predictions]).reshape(len(predictions), len(truth))
    candidates = [(ious[p, g], p, g) for p, g in zip(*np.where(ious >= 0.5))]
    used_pred, used_gt = set(), set()
    counts = Counter()
    for _, p, g in sorted(candidates, reverse=True):
        if p in used_pred or g in used_gt:
            continue
        used_pred.add(p)
        used_gt.add(g)
        actual, predicted = int(truth[g, 0]), int(predictions[p, 0])
        matrix[actual, predicted] += 1
        counts["correct" if actual == predicted else "wrong_class"] += 1
    for g, box in enumerate(truth):
        if g not in used_gt:
            matrix[int(box[0]), -1] += 1
            counts["missed"] += 1
    for p, box in enumerate(predictions):
        if p not in used_pred:
            matrix[-1, int(box[0])] += 1
            overlap = ious[p].max(initial=0)
            kind = "duplicate" if overlap >= 0.5 else ("poor_location" if overlap >= 0.1 else "background")
            counts[kind] += 1
    return counts


def analyze_errors(work, device, *, progress=None):
    """Analyze the full validation split for the preselected full-data seed 42."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image
    from ultralytics import YOLO

    model = YOLO(str(work / "p100_s42/weights/best.pt"))
    names = [model.names[i] for i in range(len(model.names))] + ["background"]
    matrix = np.zeros((len(names), len(names)), dtype=int)
    records = []
    with (DATA / "manifest.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["split"] == "val":
                records.append(row)
    worst, rows = [], []
    batches = range(0, len(records), 8)
    if progress is not None:
        batches = progress(batches, desc="Анализ val", unit="батч")
    for start in batches:
        batch = records[start:start + 8]
        results = model.predict([str(DATA / r["image"]) for r in batch], device=device,
                                conf=0.25, imgsz=640, verbose=False)
        for row, result in zip(batch, results, strict=True):
            truth = np.array([[o["class_id"], *o["bbox"]] for o in row["objects"]], dtype=float).reshape(-1, 5)
            centers, sizes = truth[:, 1:3].copy(), truth[:, 3:5].copy()
            truth[:, 1:3], truth[:, 3:5] = centers - sizes/2, centers + sizes/2
            boxes = result.boxes.cpu().numpy()
            pred = np.column_stack((boxes.cls, boxes.xyxyn))
            counts = compare_boxes(truth, pred, matrix)
            total = len(truth) + len(pred)
            f1 = 2 * counts["correct"] / total if total else 1.0
            errors = counts.total() - counts["correct"]
            rows.append(dict(image=row["image"], f1=f1, errors=errors, **counts))
            if errors:
                worst.append((f1, -errors, row["image"], truth, pred))
                worst.sort(key=lambda item: item[:3])
                del worst[6:]
    table = pd.DataFrame(rows).fillna(0).sort_values(["f1", "errors", "image"], ascending=[True, False, True])
    table.to_csv(work / "image_errors.csv", index=False)
    kinds = {"wrong_class": "Ошибочный класс", "missed": "Пропущенный объект",
             "duplicate": "Повторная рамка", "poor_location": "Неточная локализация",
             "background": "Ложное обнаружение на фоне"}
    totals = table.reindex(columns=list(kinds), fill_value=0).sum().astype(int).rename(index=kinds).sort_values(ascending=False)
    totals.to_csv(work / "error_types.csv", header=["count"])
    pd.DataFrame(matrix, index=names, columns=names).rename_axis("true / predicted").to_csv(work / "confusion_matrix.csv")
    # Show the largest class-to-class confusions without shrinking 418 labels onto one page.
    confusion = matrix[:-1, :-1].copy()
    np.fill_diagonal(confusion, 0)
    pairs = sorted(zip(*np.nonzero(confusion)), key=lambda pair: -int(confusion[pair]))
    pd.DataFrame([(names[a], names[b], confusion[a, b]) for a, b in pairs],
                 columns=["true", "predicted", "count"]).to_csv(work / "confused_classes.csv", index=False)
    errors_per_class = confusion.sum(0) + confusion.sum(1) + matrix[-1, :-1] + matrix[:-1, -1]
    selected = [*np.argsort(-errors_per_class)[:12], len(names)-1]
    values = matrix[np.ix_(selected, selected)]
    fig, ax = plt.subplots(figsize=(9, 8))
    plot = ax.imshow(np.log1p(values), cmap="Blues")
    fig.colorbar(plot, ax=ax, label="log(1 + число объектов)")
    labels = [names[i] for i in selected]
    ax.set(xticks=range(len(labels)), yticks=range(len(labels)), yticklabels=labels,
           xlabel="Предсказание", ylabel="Разметка", title="12 классов с наибольшим числом ошибок и фон")
    ax.set_xticklabels(labels, rotation=70, ha="right")
    fig.tight_layout()
    fig.savefig(work / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    if worst:
        fig, axes = plt.subplots(len(worst), 2, figsize=(12, 4*len(worst)), squeeze=False)
        for axes_row, (f1, _, path, truth, pred) in zip(axes, worst):
            with Image.open(DATA / path) as img:
                img.thumbnail((750, 500))
                for ax, boxes, title, color in zip(axes_row, (truth, pred), ("Разметка", "Предсказания"), ("green", "red")):
                    ax.imshow(img)
                    for cls, x1, y1, x2, y2 in boxes:
                        ax.add_patch(Rectangle((x1*img.width, y1*img.height), (x2-x1)*img.width,
                                               (y2-y1)*img.height, fill=False, edgecolor=color, lw=2))
                        ax.text(x1*img.width, y1*img.height, names[int(cls)], color="white", backgroundcolor=color)
                    ax.set_title(f"{title} · F1 {f1:.2f}")
                    ax.axis("off")
        fig.tight_layout()
        fig.savefig(work / "worst_examples.jpg", dpi=110)
        plt.close(fig)
    return totals


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS,
                        help="число эпох на запуск (по умолчанию %(default)s)")
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else
                        ("mps" if torch.backends.mps.is_available() else "cpu"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.epochs < 2:
        parser.error("Для многоэпохового эксперимента нужно минимум две эпохи.")
    work = ROOT / f"data/runs/yolo11n_long_{args.epochs}e"
    prepare(work, args.epochs)
    if args.prepare_only:
        return
    if not args.report_only:
        for percent, seed in JOBS:
            train(work, percent, seed, args.epochs, args.device)
    _, summary = summarize(work, args.epochs)
    print(summary, flush=True)
    print(analyze_errors(work, args.device))
    print(work)


if __name__ == "__main__":
    main()
