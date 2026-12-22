"""Evaluate a YOLO detector on a held-out block test split with GT/pred overlays."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

CLASSES = ("block_blue", "block_green", "block_red", "block_yellow")
COLORS = ((22, 135, 238), (35, 138, 57), (227, 56, 49), (197, 160, 0))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def box_iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection) if intersection else 0.0


def load_truth(label: Path) -> list[dict]:
    rows = []
    for line in label.read_text(encoding="utf-8").splitlines():
        values = line.split()
        if not values:
            continue
        class_id = int(values[0])
        cx, cy, width, height = map(float, values[1:])
        rows.append({
            "class_id": class_id,
            "class_name": CLASSES[class_id],
            "bbox_xyxy": [
                (cx - width / 2) * 640, (cy - height / 2) * 480,
                (cx + width / 2) * 640, (cy + height / 2) * 480,
            ],
        })
    return rows


def evaluate(weights: Path, dataset: Path, split: str, output: Path,
             imgsz: int, conf_threshold: float, nms_iou: float, device: str) -> dict:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite prior evaluation: {output}")
    manifest = json.loads((dataset / "split_manifest.json").read_text(encoding="utf-8"))
    if tuple(manifest["classes"]) != CLASSES or split not in ("train", "test"):
        raise ValueError("dataset manifest class order or split mismatch")
    images_dir, labels_dir = dataset / "images" / split, dataset / "labels" / split
    image_paths = sorted(images_dir.glob("*.jpg"))
    expected = sorted(name for name, row in manifest["files"].items() if row["split"] == split)
    if [p.name for p in image_paths] != expected:
        raise ValueError("split images differ from split manifest")
    hashes_ok = all(
        sha(images_dir / name) == manifest["files"][name]["image_sha256"]
        and sha(labels_dir / (Path(name).stem + ".txt")) == manifest["files"][name]["label_sha256"]
        for name in expected
    )
    if not hashes_ok:
        raise ValueError("test image or label hash differs from split manifest")

    import torch
    from ultralytics import YOLO, __version__ as ultralytics_version
    if device == "0" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    output.mkdir(parents=True)
    (output / "overlays").mkdir()
    (output / "ultralytics").mkdir()
    # Ultralytics validation requires a val key. The dataset YAML stays train/test-only;
    # this private copy maps val to the evaluated split solely for this metric run.
    eval_data_yaml = output / "eval_data.yaml"
    eval_data_yaml.write_text(
        f'path: "{dataset.resolve().as_posix()}"\n'
        "train: images/train\n"
        f"val: images/{split}\n"
        f"test: images/{split}\n"
        "names:\n" + "".join(f"  {i}: {name}\n" for i, name in enumerate(CLASSES)),
        encoding="utf-8",
    )
    model = YOLO(str(weights.resolve()))
    names = tuple(model.names[i] for i in range(len(CLASSES)))
    if names != CLASSES:
        raise ValueError(f"model class order mismatch: {names}")

    # Standard mAP evaluation at Ultralytics' fixed low confidence floor.
    val = model.val(data=str(eval_data_yaml.resolve()), split=split, imgsz=imgsz,
                    conf=0.001, iou=nms_iou, device=device, workers=0, plots=True,
                    project=str(output.resolve()), name="ultralytics", exist_ok=False,
                    verbose=False)
    per_class_map = {}
    for index, class_id in enumerate(val.box.ap_class_index):
        _, _, ap50, ap5095 = val.class_result(index)
        per_class_map[CLASSES[int(class_id)]] = {
            "ap50": float(ap50), "ap50_95": float(ap5095)}
    for name in CLASSES:
        per_class_map.setdefault(name, {"ap50": None, "ap50_95": None})

    per_class_ops = {name: Counter() for name in CLASSES}
    totals = Counter()
    inference_ms = []
    request_ms = []
    cases = []
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 18)
    small = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 15)
    for image_path in image_paths:
        started = time.perf_counter()
        predictions = model.predict(source=str(image_path), imgsz=imgsz,
                                    conf=conf_threshold, iou=nms_iou, device=device,
                                    verbose=False)[0]
        request_ms.append((time.perf_counter() - started) * 1000)
        inference_ms.append(float(predictions.speed["inference"]))
        pred_box = []
        for box in predictions.boxes:
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            class_id = int(box.cls[0])
            pred_box.append({
                "class_id": class_id, "class_name": CLASSES[class_id],
                "confidence": float(box.conf[0]),
                "bbox_xyxy": [x1, y1, x2, y2],
                "center": [(x1 + x2) / 2, (y1 + y2) / 2],
            })
        pred_box.sort(key=lambda item: item["confidence"], reverse=True)
        truth = load_truth(labels_dir / (image_path.stem + ".txt"))
        matched_gt, matched_pred = set(), set()
        tp = 0
        for pi, pred in enumerate(pred_box):
            options = [
                (box_iou(pred["bbox_xyxy"], gt["bbox_xyxy"]), gi)
                for gi, gt in enumerate(truth)
                if gi not in matched_gt and gt["class_id"] == pred["class_id"]
            ]
            best_iou, best_gt = max(options, default=(0.0, -1))
            if best_iou >= 0.5:
                matched_gt.add(best_gt)
                matched_pred.add(pi)
                tp += 1

        errors = []
        class_confusions = []
        unmatched_gt = [gi for gi in range(len(truth)) if gi not in matched_gt]
        unmatched_pred = [pi for pi in range(len(pred_box)) if pi not in matched_pred]
        used_pred = set()
        for gi in unmatched_gt:
            candidates = [(box_iou(pred_box[pi]["bbox_xyxy"], truth[gi]["bbox_xyxy"]), pi)
                          for pi in unmatched_pred if pi not in used_pred]
            best_iou, best_pi = max(candidates, default=(0.0, -1))
            if best_iou >= 0.5:
                used_pred.add(best_pi)
                item = {
                    "type": "wrong_class",
                    "ground_truth_class": truth[gi]["class_name"],
                    "predicted_class": pred_box[best_pi]["class_name"],
                    "confidence": round(pred_box[best_pi]["confidence"], 4),
                    "iou": round(best_iou, 4),
                }
                class_confusions.append(item)
                errors.append(item)
            else:
                errors.append({
                    "type": "missed", "ground_truth_class": truth[gi]["class_name"],
                    "gt_bbox": [round(v, 1) for v in truth[gi]["bbox_xyxy"]],
                })
        for pi in unmatched_pred:
            if pi in used_pred:
                continue
            errors.append({
                "type": "false_positive",
                "predicted_class": pred_box[pi]["class_name"],
                "confidence": round(pred_box[pi]["confidence"], 4),
                "pred_bbox": [round(v, 1) for v in pred_box[pi]["bbox_xyxy"]],
            })

        for name in CLASSES:
            per_class_ops[name]["tp"] += sum(
                1 for pi in matched_pred if pred_box[pi]["class_name"] == name)
            per_class_ops[name]["fp"] += sum(
                1 for pi in range(len(pred_box))
                if pi not in matched_pred and pred_box[pi]["class_name"] == name)
            per_class_ops[name]["fn"] += sum(
                1 for gi in range(len(truth))
                if gi not in matched_gt and truth[gi]["class_name"] == name)
        totals["tp"] += tp
        totals["fp"] += len(pred_box) - tp
        totals["fn"] += len(truth) - tp
        totals["gt_boxes"] += len(truth)
        totals["pred_boxes"] += len(pred_box)

        with Image.open(image_path) as source_image:
            image = source_image.convert("RGB")
        left = image.copy()
        right = image.copy()
        ld, rd = ImageDraw.Draw(left), ImageDraw.Draw(right)
        for gt in truth:
            x1, y1, x2, y2 = gt["bbox_xyxy"]
            color = COLORS[gt["class_id"]]
            ld.rectangle((x1, y1, x2, y2), outline=color, width=4)
            text = f"GT {gt['class_name'].removeprefix('block_')}"
            ty = max(0, int(y1) - 21)
            ld.rectangle((int(x1), ty, int(x1) + 9 * len(text) + 6, ty + 21), fill=color)
            ld.text((int(x1) + 3, ty), text, font=small, fill="white")
        for pred in pred_box:
            x1, y1, x2, y2 = pred["bbox_xyxy"]
            color = COLORS[pred["class_id"]]
            rd.rectangle((x1, y1, x2, y2), outline=color, width=4)
            text = f"{pred['class_name'].removeprefix('block_')} {pred['confidence']:.2f}"
            ty = max(0, int(y2) - 21)
            rd.rectangle((int(x1), ty, int(x1) + 10 * len(text) + 6, ty + 21), fill=color)
            rd.text((int(x1) + 3, ty), text, font=small, fill="white")
        overlay = Image.new("RGB", (1280, 520), "white")
        overlay.paste(left, (0, 40))
        overlay.paste(right, (640, 40))
        od = ImageDraw.Draw(overlay)
        od.rectangle((0, 0, 1279, 39), fill="#222222")
        od.text((8, 8), f"{image_path.name}  |  GT boxes: {len(truth)}", font=font, fill="white")
        od.text((648, 8), f"YOLOv8x best.pt  |  pred: {len(pred_box)}", font=font, fill="white")
        overlay_path = output / "overlays" / image_path.name
        overlay.save(overlay_path, quality=92)

        cases.append({
            "file": image_path.name,
            "capture_date": image_path.name[:8],
            "ground_truth_count": len(truth),
            "prediction_count": len(pred_box),
            "true_positive": tp,
            "false_positive": len(pred_box) - tp,
            "false_negative": len(truth) - tp,
            "errors": errors,
            "ground_truth": truth,
            "predictions": pred_box,
            "overlay": str(overlay_path.resolve()),
        })

    # Contact sheets: eight side-by-side comparisons per sheet.
    sheets = []
    grouped = [cases[i:i + 8] for i in range(0, len(cases), 8)]
    for page, chunk in enumerate(grouped, 1):
        sheet = Image.new("RGB", (1280, 4 * 280), "white")
        sd = ImageDraw.Draw(sheet)
        for i, case in enumerate(chunk):
            thumb = Image.open(case["overlay"]).convert("RGB")
            thumb.thumbnail((640, 260), Image.Resampling.LANCZOS)
            x, y = (i % 2) * 640, (i // 2) * 280
            sheet.paste(thumb, (x, y))
            tp, fp, fn = case["true_positive"], case["false_positive"], case["false_negative"]
            sd.text((x + 6, y + 260), f"{case['file']}  TP {tp} FP {fp} FN {fn}",
                    font=small, fill="#222222" if fp + fn == 0 else "#b00020")
        path = output / f"contact_{page:02d}.jpg"
        sheet.save(path, quality=90)
        sheets.append(str(path.resolve()))

    for name in CLASSES:
        tp, fp, fn = per_class_ops[name]["tp"], per_class_ops[name]["fp"], per_class_ops[name]["fn"]
        per_class_ops[name]["precision"] = tp / (tp + fp) if tp + fp else None
        per_class_ops[name]["recall"] = tp / (tp + fn) if tp + fn else None
    precision = totals["tp"] / (totals["tp"] + totals["fp"]) if totals["tp"] + totals["fp"] else None
    recall = totals["tp"] / (totals["tp"] + totals["fn"]) if totals["tp"] + totals["fn"] else None
    result = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "purpose": "evaluate current model on photos never used to train that model",
        "model": str(weights.resolve()),
        "model_sha256": sha(weights),
        "dataset": str(dataset.resolve()),
        "data_yaml": str((dataset / "data.yaml").resolve()),
        "evaluation_data_yaml": str(eval_data_yaml.resolve()),
        "split": split,
        "split_dates": manifest["test_dates"] if split == "test" else None,
        "images": len(cases),
        "classes": CLASSES,
        "device": device,
        "torch": torch.__version__,
        "ultralytics": ultralytics_version,
        "imgsz": imgsz,
        "map_conf_floor": 0.001,
        "nms_iou": nms_iou,
        "operating_confidence": conf_threshold,
        "true_positive": totals["tp"],
        "false_positive": totals["fp"],
        "false_negative": totals["fn"],
        "ground_truth_boxes": totals["gt_boxes"],
        "predicted_boxes": totals["pred_boxes"],
        "precision_at_operating_conf": precision,
        "recall_at_operating_conf": recall,
        "map50": float(val.box.map50),
        "map50_95": float(val.box.map),
        "mean_precision": float(val.box.mp),
        "mean_recall": float(val.box.mr),
        "per_class_map": per_class_map,
        "per_class_operating": {name: dict(per_class_ops[name]) for name in CLASSES},
        "inference_ms": {
            "mean": sum(inference_ms) / len(inference_ms),
            "max": max(inference_ms),
        },
        "request_ms": {
            "mean": sum(request_ms) / len(request_ms),
            "max": max(request_ms),
        },
        "error_images": sum(1 for c in cases if c["errors"]),
        "cases": cases,
        "contact_sheets": sheets,
        "notes": [
            "Manual labels were reviewed as written; partially cropped edge blocks are often intentionally unlabeled.",
            "Wrong-class pairs are counted as one false positive plus one false negative for precision/recall.",
        ],
    }
    (output / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path,
                        default=Path("data/a_blocks/weights/best.pt"))
    parser.add_argument("--dataset", type=Path,
                        default=Path("data/a_blocks/blocks_20261215_01/dataset_v1"))
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--output", type=Path,
                        default=Path("data/a_blocks/blocks_20261215_01/evaluations/yolov8x_best_on_dataset_v1_test_20261215_01"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    summary = evaluate(args.weights, args.dataset, args.split, args.output,
                       args.imgsz, args.conf, args.iou, args.device)
    print(json.dumps({key: value for key, value in summary.items() if key != "cases"},
                     ensure_ascii=False, indent=2))
    for case in summary["cases"]:
        if case["errors"]:
            print(json.dumps({key: case[key] for key in
                              ("file", "ground_truth_count", "prediction_count",
                               "true_positive", "false_positive", "false_negative", "errors")},
                             ensure_ascii=False))
