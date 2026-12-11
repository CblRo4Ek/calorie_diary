"""Чтение данных, замороженные признаки и метрики детекции.

Обучение и сравнение моделей находятся в notebooks/05_simple_baseline_comparison.ipynb.
"""
from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import ultralytics
import yaml
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import batched_nms, roi_align
from tqdm.auto import tqdm
from ultralytics import YOLO
from ultralytics.engine.validator import BaseValidator
from ultralytics.utils.metrics import DetMetrics, box_iou
from ultralytics.utils.nms import non_max_suppression

from scripts.experiment_files import artifact_valid, fingerprint, save_artifact, sha256

METRICS = ("precision", "recall", "mAP50", "mAP50-95")
FEATURE_LAYER = 16  # P3/8: 64 канала × RoIAlign 2×2 = 256 признаков.



def ordered_names(names):
    if isinstance(names, list):
        return names
    result = [names.get(i, names.get(str(i))) for i in range(len(names))]
    if any(n is None for n in result):
        raise ValueError("Class IDs must be contiguous from zero.")
    return result


def load_records(dataset, limit=0):
    dataset = Path(dataset).expanduser().resolve()
    config = yaml.safe_load((dataset / "data.yaml").read_text())
    names = ordered_names(config["names"])
    records, seen, digest = {}, set(), hashlib.sha256()
    for split in ("train", "val", "test"):
        listing = dataset / f"{split}.txt"
        rows = []
        for raw in listing.read_text().splitlines():
            if not raw.strip():
                continue
            image = (dataset / raw.strip()).resolve()
            relative = image.relative_to(dataset)
            if relative.parts[:2] != ("images", split):
                raise ValueError(f"Unexpected {split} image path: {image}")
            label = dataset / "labels" / Path(*relative.parts[1:]).with_suffix(".txt")
            if image in seen:
                raise ValueError(f"Duplicate image across/in splits: {image}")
            seen.add(image)
            if not image.is_file() or not label.is_file():
                raise FileNotFoundError(f"Missing image or label: {image}, {label}")
            content = label.read_bytes()
            digest.update(str(relative).encode() + b"\0" + content + b"\0")
            labels = np.asarray([line.split() for line in content.decode().splitlines()
                                 if line.strip()], dtype=np.float32).reshape(-1, 5)
            if len(labels):
                classes, boxes = labels[:, 0], labels[:, 1:]
                if (not np.isfinite(labels).all() or np.any(classes != classes.astype(int))
                        or np.any(classes < 0) or np.any(classes >= len(names))
                        or np.any(boxes < 0) or np.any(boxes > 1)
                        or np.any(boxes[:, 2:] <= 0)):
                    raise ValueError(f"Invalid YOLO detection labels: {label}")
            rows.append((image, labels))
        if not rows:
            raise ValueError(f"Empty split: {listing}")
        # Ограничение размера используется для быстрой проверки.
        records[split] = rows[:limit] if limit else rows
    return names, records, digest.hexdigest()


def experiment_inputs(dataset, args):
    dataset = Path(dataset).expanduser().resolve()
    names, records, labels_hash = load_records(dataset)
    images = hashlib.sha256()
    for rows in tqdm(records.values(), desc="Проверка изображений", total=3):
        for path, _ in rows:
            images.update(str(path.relative_to(dataset)).encode() + b"\0" + sha256(path).encode())
    inputs = {
        "classes": names, "labels_sha256": labels_hash, "images_sha256": images.hexdigest(),
        "data_yaml_sha256": sha256(dataset / "data.yaml"),
        "splits_sha256": {split: sha256(dataset / f"{split}.txt") for split in records},
        "coco_weights_sha256": sha256(args.coco_weights),
        "food_weights_sha256": sha256(args.food_weights),
        "parameters": {key: getattr(args, key) for key in (
            "image_size", "proposal_conf", "nms_iou", "max_proposals",
            "background_per_image", "eval_conf", "max_detections")},
        "feature_layer": FEATURE_LAYER,
        "implementation_sha256": fingerprint([inspect.getsource(obj) for obj in (
            ordered_names, load_records, Images, collate, loader, frozen_model,
            extract_features, DetectionMetrics, linear_predictions, evaluate_linear, evaluate_food_yolo)]),
        "versions": {"torch": torch.__version__, "ultralytics": ultralytics.__version__,
                     "numpy": np.__version__, "opencv": cv2.__version__, "device": str(args.device)},
    }
    inputs["id"] = fingerprint(inputs)
    return names, records, inputs


class Images(Dataset):
    def __init__(self, records, size):
        self.records, self.size = records, size

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path, labels = self.records[index]
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot decode image: {path}")
        height, width = image.shape[:2]
        scale = min(self.size / height, self.size / width)
        nw, nh = round(width * scale), round(height * scale)
        left, top = (self.size - nw) // 2, (self.size - nh) // 2
        image = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
        image = cv2.copyMakeBorder(image, top, self.size - nh - top,
                                   left, self.size - nw - left,
                                   cv2.BORDER_CONSTANT, value=(114, 114, 114))
        xywh = labels[:, 1:] * np.array([width, height, width, height])
        xyxy = np.concatenate((xywh[:, :2] - xywh[:, 2:] / 2,
                               xywh[:, :2] + xywh[:, 2:] / 2), axis=1)
        xyxy = (xyxy * scale + np.array([left, top, left, top])).clip(0, self.size)
        targets = torch.tensor(np.column_stack((labels[:, 0], xyxy)), dtype=torch.float32)
        tensor = torch.from_numpy(np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)))
        content_box = torch.tensor([left, top, left + nw, top + nh], dtype=torch.float32)
        return tensor, targets, content_box


def collate(items):
    tensors, targets, content = zip(*items)
    return torch.stack(tensors), targets, content


def loader(records, args):
    return DataLoader(Images(records, args.image_size), batch_size=args.image_batch,
                      shuffle=False, num_workers=args.workers, collate_fn=collate)


def frozen_model(weights, device):
    wrapper = YOLO(str(weights))
    model = wrapper.model.float().to(device).eval()
    model.requires_grad_(False)
    return wrapper, model


@torch.inference_mode()
def extract_features(records, names, args, output, context):
    """На train строим обучающие примеры, на val/test используем предсказанные рамки."""
    cache_path = output / "features.pt"
    if artifact_valid(cache_path, context):
        return torch.load(cache_path, map_location="cpu", weights_only=False)
    if cache_path.exists():
        print("Кэш признаков не прошёл проверку — пересчитываем.", flush=True)
    _, model = frozen_model(args.coco_weights, args.device)
    capture = {}
    hook = model.model[FEATURE_LAYER].register_forward_hook(
        lambda module, inputs, result: capture.update(feature=result))
    cache = {}
    try:
        for split, rows in records.items():
            features, labels, boxes, offsets, targets = [], [], [], [0], []
            matched, total_objects = 0, 0
            for images, truth, content in tqdm(loader(rows, args), desc=f"Frozen features: {split}"):
                prediction = model(images.to(args.device).float() / 255)
                feature = capture.pop("feature").cpu()
                raw = prediction[0] if isinstance(prediction, tuple) else prediction
                proposals = non_max_suppression(raw.cpu(), conf_thres=args.proposal_conf,
                    iou_thres=args.nms_iou, agnostic=True, max_det=args.max_proposals,
                    max_time_img=10.0)
                rois, selected_labels = [], []
                for i, (proposal, gt, full_box) in enumerate(zip(proposals, truth, content)):
                    regions = torch.cat((proposal[:, :4], full_box[None]), dim=0)
                    # Ограничиваем рамки границами исходного изображения.
                    regions[:, 0::2].clamp_(full_box[0].item(), full_box[2].item())
                    regions[:, 1::2].clamp_(full_box[1].item(), full_box[3].item())
                    regions = regions[((regions[:, 2:] - regions[:, :2]) > 1).all(1)]
                    overlaps = box_iou(gt[:, 1:], regions)
                    if len(gt):
                        matched += int((overlaps.max(1).values >= 0.5).sum())
                        total_objects += len(gt)
                    if split == "train":
                        if len(gt):
                            best_iou, best_gt = overlaps.max(0)
                            positive = best_iou >= 0.5
                            negative = torch.where(best_iou < 0.3)[0][:args.background_per_image]
                            region_y = gt[best_gt[positive], 0].long()
                        else:
                            positive = torch.zeros(len(regions), dtype=torch.bool)
                            negative = torch.arange(min(len(regions), args.background_per_image))
                            region_y = torch.empty(0, dtype=torch.long)
                        regions = torch.cat((gt[:, 1:], regions[positive], regions[negative]))
                        y = torch.cat((gt[:, 0].long(), region_y,
                                       torch.full((len(negative),), len(names), dtype=torch.long)))
                        selected_labels.append(y)
                    else:
                        targets.append(gt)
                        boxes.append(regions)
                        offsets.append(offsets[-1] + len(regions))
                    rois.append(torch.cat((torch.full((len(regions), 1), i), regions), dim=1))
                pooled = roi_align(feature, torch.cat(rois), output_size=(2, 2),
                                   spatial_scale=feature.shape[-1] / args.image_size,
                                   sampling_ratio=2, aligned=True).flatten(1)
                features.append(pooled.half())
                if split == "train":
                    labels.extend(selected_labels)
            cache[split] = {"x": torch.cat(features), "proposal_recall50": matched / max(total_objects, 1)}
            if split == "train":
                cache[split]["y"] = torch.cat(labels)
            else:
                cache[split].update(boxes=boxes, offsets=offsets, targets=targets)
            print(f"{split}: {len(rows)} images, {len(cache[split]['x'])} regions, "
                  f"proposal recall@0.5={cache[split]['proposal_recall50']:.4f}", flush=True)
    finally:
        hook.remove()
    if any(p.requires_grad for p in model.parameters()):
        raise AssertionError("Feature extractor must remain frozen.")
    save_artifact(cache_path, context, lambda path: torch.save(cache, path))
    del model
    return cache


class DetectionMetrics:
    """Сопоставление рамок и расчёт AP средствами Ultralytics."""
    def __init__(self, names):
        self.metric = DetMetrics(names=dict(enumerate(names)))
        self.matcher = SimpleNamespace(iouv=torch.linspace(0.5, 0.95, 10))
        self.images = 0

    def add(self, detections, targets):
        detections, targets = detections.cpu(), targets.cpu()
        correct = BaseValidator.match_predictions(self.matcher, detections[:, 5],
                    targets[:, 0], box_iou(targets[:, 1:], detections[:, :4]))
        self.metric.update_stats({"tp": correct.numpy(), "conf": detections[:, 4].numpy(),
            "pred_cls": detections[:, 5].numpy(), "target_cls": targets[:, 0].numpy(),
            "target_img": targets[:, 0].unique().numpy()})
        self.images += 1

    def compute(self):
        self.metric.process()
        return dict(zip(METRICS, map(float, self.metric.mean_results())))


@torch.inference_mode()
def linear_predictions(head, cache, mean, std, args):
    scores = []
    for x in cache["x"].split(args.linear_batch):
        logits = head((x.to(args.device).float() - mean) / std)
        # Последний класс — фон; его вероятность не перераспределяем между продуктами.
        prob = logits.softmax(1)
        confidence, classes = prob[:, :-1].max(1)
        scores.append(torch.stack((confidence, classes.float()), 1).cpu())
    scores = torch.cat(scores)
    for i, box in enumerate(cache["boxes"]):
        prediction = torch.cat((box, scores[cache["offsets"][i]:cache["offsets"][i + 1]]), 1)
        prediction = prediction[prediction[:, 4] >= args.eval_conf]
        keep = batched_nms(prediction[:, :4], prediction[:, 4], prediction[:, 5], args.nms_iou)
        yield prediction[keep[:args.max_detections]]


def evaluate_linear(head, cache, mean, std, names, args):
    metric = DetectionMetrics(names)
    for prediction, gt in zip(linear_predictions(head, cache, mean, std, args), cache["targets"]):
        metric.add(prediction, gt)
    return metric.compute(), metric


@torch.inference_mode()
def evaluate_food_yolo(records, names, args, output, context):
    path = output / "yolo_metrics.json"
    if artifact_valid(path, context):
        return json.loads(path.read_text())
    wrapper, model = frozen_model(args.food_weights, args.device)
    if ordered_names(wrapper.names) != names:
        raise ValueError("Классы весов YOLO не совпадают с классами данных.")
    metric = DetectionMetrics(names)
    for images, truth, content in tqdm(loader(records["test"], args), desc="YOLO: test"):
        prediction = model(images.to(args.device).float() / 255)
        raw = prediction[0] if isinstance(prediction, tuple) else prediction
        detections = non_max_suppression(raw.cpu(), conf_thres=args.eval_conf,
            iou_thres=args.nms_iou, multi_label=True, max_det=args.max_detections,
            max_time_img=10.0)
        for detection, gt, full_box in zip(detections, truth, content):
            detection[:, [0, 2]] = detection[:, [0, 2]].clamp(full_box[0].item(), full_box[2].item())
            detection[:, [1, 3]] = detection[:, [1, 3]].clamp(full_box[1].item(), full_box[3].item())
            metric.add(detection, gt)
    result = metric.compute()
    save_artifact(path, context, lambda temporary: temporary.write_text(json.dumps(result, indent=2)))
    return result
