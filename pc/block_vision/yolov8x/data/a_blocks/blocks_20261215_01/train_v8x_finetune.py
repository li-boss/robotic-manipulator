"""Fine-tune YOLOv8x on the new block batch, starting from the old-data best.pt.

The sealed 32-image test split is not referenced by the training YAML. An
internal validation group (capture date 20261204) is carved from the train
split for early stopping and best-checkpoint selection only.
"""
from __future__ import annotations

import csv
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from ultralytics import YOLO

BATCH = Path(__file__).resolve().parent
VIEW = BATCH / "training_view_v1"
DATA = VIEW / "data.yaml"
START_WEIGHTS = BATCH.parent / "runs" / "yolov8x_formal_v1_20261022_01" / "weights" / "best.pt"
EXPECTED_START_SHA256 = "ecc38784c1c799308fe884d7e4ce8a8d3fbf00b4708121eaffcca82303aa9a41"
PROJECT = BATCH.parent / "runs"
NAME = "yolov8x_blocks_20261215_01"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics_from_row(row: dict) -> dict:
    return {
        "precision": float(row["metrics/precision(B)"]),
        "recall": float(row["metrics/recall(B)"]),
        "map50": float(row["metrics/mAP50(B)"]),
        "map50_95": float(row["metrics/mAP50-95(B)"]),
        "train_box_loss": float(row["train/box_loss"]),
        "train_cls_loss": float(row["train/cls_loss"]),
        "val_box_loss": float(row["val/box_loss"]),
        "val_cls_loss": float(row["val/cls_loss"]),
    }


def main() -> None:
    view_manifest = json.loads((VIEW / "split_manifest.json").read_text(encoding="utf-8"))
    if view_manifest.get("test_split_used") is not False:
        raise ValueError("training view does not guarantee sealed test split")
    if not DATA.is_file() or not START_WEIGHTS.is_file():
        raise FileNotFoundError("training YAML or start weights missing")
    start_sha = sha(START_WEIGHTS)
    if start_sha != EXPECTED_START_SHA256:
        raise ValueError(f"start weights changed: {start_sha}")
    run_dir = PROJECT / NAME
    if run_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing run: {run_dir}")

    started_at = datetime.now(timezone.utc).isoformat()
    wall_started = time.perf_counter()
    model = YOLO(str(START_WEIGHTS.resolve()))
    model.train(
        data=str(DATA.resolve()),
        epochs=100,
        patience=20,
        batch=4,
        imgsz=640,
        device=0,
        workers=0,
        project=str(PROJECT.resolve()),
        name=NAME,
        exist_ok=False,
        pretrained=True,
        optimizer="AdamW",
        seed=42,
        deterministic=True,
        amp=True,
        lr0=0.00125,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        close_mosaic=10,
        dropout=0.0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        degrees=5.0,
        translate=0.08,
        scale=0.2,
        shear=0.0,
        perspective=0.0,
        fliplr=0.5,
        flipud=0.0,
        mosaic=0.0,
        mixup=0.0,
        cutmix=0.0,
        copy_paste=0.0,
        auto_augment="randaugment",
        erasing=0.4,
        plots=True,
        verbose=True,
    )

    save_dir = Path(model.trainer.save_dir)
    results_csv = save_dir / "results.csv"
    rows = list(csv.DictReader(results_csv.read_text(encoding="utf-8-sig").splitlines()))
    if not rows:
        raise RuntimeError("training finished without results.csv rows")
    for row in rows:
        fitness = 0.1 * float(row["metrics/mAP50(B)"]) + 0.9 * float(row["metrics/mAP50-95(B)"])
        row["_fitness"] = fitness
    best_row = max(rows, key=lambda row: row["_fitness"])
    last_row = rows[-1]
    best = save_dir / "weights" / "best.pt"
    last = save_dir / "weights" / "last.pt"
    summary = {
        "purpose": "fine-tune YOLOv8x on new block batch after old-data training",
        "started_at": started_at,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "wall_time_sec": round(time.perf_counter() - wall_started, 2),
        "start_weights": str(START_WEIGHTS.resolve()),
        "start_weights_sha256": start_sha,
        "data_yaml": str(DATA.resolve()),
        "training_view_manifest": str((VIEW / "split_manifest.json").resolve()),
        "training_view_manifest_sha256": sha(VIEW / "split_manifest.json"),
        "sealed_test_used": False,
        "internal_val_date": view_manifest["internal_val_date"],
        "device": "cuda:0",
        "batch": 4,
        "imgsz": 640,
        "epochs_requested": 100,
        "patience": 20,
        "epochs_completed": len(rows),
        "best_epoch": int(float(best_row["epoch"])),
        "best_fitness_map_weighted": round(best_row["_fitness"], 6),
        "best_metrics": metrics_from_row(best_row),
        "last_epoch": int(float(last_row["epoch"])),
        "last_metrics": metrics_from_row(last_row),
        "best_pt": str(best.resolve()),
        "best_sha256": sha(best) if best.is_file() else None,
        "last_pt": str(last.resolve()),
        "last_sha256": sha(last) if last.is_file() else None,
    }
    output = save_dir / "train_result.json"
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("TRAIN_DONE", str(save_dir))


if __name__ == "__main__":
    main()
