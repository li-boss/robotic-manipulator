"""Curate the 2026-12-15 block batch and export a grouped train/test dataset.

Manual labels remain untouched in ``manual/reviewed_labels``. The curated
labels are written separately, with every override recorded in the manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from waste_vision.label_check import check

CLASSES = ("block_blue", "block_green", "block_red", "block_yellow")

# Human-saved boxes whose class ID contradicts the unambiguous top-face color.
CLASS_CORRECTIONS = {
    "20261215_170728_059bfc8c.jpg": {
        0: (3, "yellow block was saved as block_red (class 2)"),
    },
    "20261215_171847_dafda072.jpg": {
        0: (2, "red block was saved as block_blue (class 0)"),
    },
}

# Entire capture dates, selected by exhaustive date-group search minimizing
# deviation from 20% image share and 20% per-class box share.
TEST_DATES = ("20261106", "20261109", "20261203", "20261211")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_label(path: Path) -> list[list[str]]:
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        values = line.split()
        if len(values) != 5:
            raise ValueError(f"{path}:{number}: expected class_id cx cy w h")
        index = int(values[0])
        if index not in range(len(CLASSES)):
            raise ValueError(f"{path}:{number}: invalid class id {index}")
        cx, cy, width, height = map(float, values[1:])
        if not (0 < width <= 1 and 0 < height <= 1):
            raise ValueError(f"{path}:{number}: invalid box size")
        rows.append([index, cx, cy, width, height])
    if not rows:
        raise ValueError(f"unexpected empty label: {path}")
    return rows


def normalized_line(values: list[float], original_coordinates: str) -> tuple[str, str | None]:
    """Round box coordinates to six decimals and repair sub-pixel edge overshoot."""
    index, cx, cy, width, height = values
    x1, y1 = cx - width / 2, cy - height / 2
    x2, y2 = cx + width / 2, cy + height / 2
    if min(x1, y1) < -1e-5 or max(x2, y2) > 1 + 1e-5:
        raise ValueError(f"box is materially outside the image: {values}")
    x1, y1 = max(0.0, x1), max(0.0, y1)
    x2, y2 = min(1.0, x2), min(1.0, y2)
    cx, cy = round((x1 + x2) / 2, 6), round((y1 + y2) / 2, 6)
    width, height = round(x2 - x1, 6), round(y2 - y1, 6)
    for _ in range(20):
        inside = (0 < width <= 1 and 0 < height <= 1
                  and 0 <= cx - width / 2 < cx + width / 2 <= 1
                  and 0 <= cy - height / 2 < cy + height / 2 <= 1)
        if inside:
            break
        if cx - width / 2 < 0 or cx + width / 2 > 1:
            width = round(width - 1e-6, 6)
        if cy - height / 2 < 0 or cy + height / 2 > 1:
            height = round(height - 1e-6, 6)
    else:
        raise ValueError(f"unable to fit box after rounding: {values}")
    coordinates = f"{cx:.6f} {cy:.6f} {width:.6f} {height:.6f}"
    line = f"{int(index)} {coordinates}"
    return line, (coordinates if coordinates != original_coordinates else None)


def build(batch: Path, output: Path, test_dates: tuple[str, ...]) -> dict:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing dataset: {output}")
    source = batch / "source"
    manual = batch / "manual"
    reviewed = manual / "reviewed_labels"
    manifest_path = manual / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if tuple(manifest["classes"]) != CLASSES:
        raise ValueError("annotation workspace class order mismatch")
    intake = json.loads((batch / "intake_manifest.json").read_text(encoding="utf-8"))
    source_hashes = {row["filename"]: row["sha256"] for row in intake["files"]}
    recheck_path = manual / "needs_recheck.json"
    recheck = set(json.loads(recheck_path.read_text(encoding="utf-8")) if recheck_path.exists() else [])
    empty_path = manual / "verified_empty.json"
    verified_empty = set(json.loads(empty_path.read_text(encoding="utf-8")) if empty_path.exists() else [])

    images = sorted(source.glob("*.jpg"))
    image_names = {p.name for p in images}
    labels = {p.stem + ".jpg": p for p in reviewed.glob("*.txt")}
    if set(labels) - image_names:
        raise ValueError("labels without source images")
    unlabeled = sorted(image_names - set(labels))
    unresolved = sorted(recheck & set(labels))
    excluded = {}
    for name in unlabeled:
        excluded[name] = "no human-saved label; discarded per operator instruction"
    for name in unresolved:
        excluded[name] = "unresolved needs_recheck flag; saved label also omits a visible block"
    selected = sorted(set(labels) - set(excluded))
    if not selected:
        raise ValueError("no selected labels")

    curation = {
        "purpose": "curate manual labels without modifying original manual files",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "classes": CLASSES,
        "source_images": len(images),
        "human_saved_labels": len(labels),
        "selected_images": len(selected),
        "excluded": excluded,
        "verified_empty": sorted(verified_empty),
        "class_corrections": [
            {"filename": name, "box_index": box,
             "old_class": parse_label(labels[name])[box][0],
             "new_class": replacement[0], "reason": replacement[1]}
            for name, replacements in CLASS_CORRECTIONS.items()
            for box, replacement in replacements.items()
        ],
        "coordinate_normalizations": [],
        "files": [],
    }

    final_labels = batch / "final_labels"
    final_labels.mkdir(parents=True, exist_ok=False)
    selected_rows = {}
    for name in selected:
        label_path = labels[name]
        rows = parse_label(label_path)
        original_lines = [line for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        corrected_lines = []
        for index, row in enumerate(rows):
            original = original_lines[index]
            original_coordinates = " ".join(original.split()[1:])
            class_id, cx, cy, width, height = row
            if name in CLASS_CORRECTIONS and index in CLASS_CORRECTIONS[name]:
                class_id = CLASS_CORRECTIONS[name][index][0]
            new_line, coordinate_change = normalized_line(
                [class_id, cx, cy, width, height], original_coordinates)
            if coordinate_change:
                curation["coordinate_normalizations"].append({
                    "filename": name, "box_index": index,
                    "old_coordinates": original_coordinates,
                    "new_coordinates": coordinate_change,
                    "reason": "six-decimal YOLO rounding exceeded image edge by less than 0.001 px",
                })
            corrected_lines.append(new_line)
        final_path = final_labels / (Path(name).stem + ".txt")
        final_path.write_text("\n".join(corrected_lines) + "\n", encoding="utf-8")
        selected_rows[name] = {
            "split": "test" if name[:8] in test_dates else "train",
            "capture_date": name[:8],
            "image_sha256": source_hashes[name],
            "label_sha256": sha(final_path),
            "boxes": corrected_lines,
        }
        curation["files"].append({
            "filename": name, "manual_label_sha256": sha(label_path),
            "final_label_sha256": sha(final_path),
            "class_corrected": name in CLASS_CORRECTIONS,
        })

    for split in ("train", "test"):
        (output / "images" / split).mkdir(parents=True)
        (output / "labels" / split).mkdir(parents=True)
    for name, row in sorted(selected_rows.items()):
        split = row["split"]
        image_source = source / name
        if sha(image_source) != row["image_sha256"]:
            raise ValueError(f"source image changed from intake manifest: {name}")
        label_source = final_labels / (Path(name).stem + ".txt")
        image_target = output / "images" / split / name
        label_target = output / "labels" / split / label_source.name
        shutil.copy2(image_source, image_target)
        shutil.copy2(label_source, label_target)
        if sha(image_target) != row["image_sha256"] or sha(label_target) != row["label_sha256"]:
            raise IOError(f"copied file hash mismatch: {name}")

    classes_path = batch.parent.parent.parent / "configs" / "a_confirmed_classes.txt"
    validations = {}
    for split in ("train", "test"):
        result = check(output / "images" / split, output / "labels" / split, classes_path)
        if not result["ready_for_training"]:
            raise ValueError(f"{split} label validation failed: {result}")
        validations[split] = result

    counts = {"train": Counter(), "test": Counter()}
    image_counts = {"train": 0, "test": 0}
    for row in selected_rows.values():
        image_counts[row["split"]] += 1
        for line in row["boxes"]:
            counts[row["split"]][CLASSES[int(line.split()[0])]] += 1
    if any(counts[split][name] < 1 for split in counts for name in CLASSES):
        raise ValueError(f"split lacks one class: {counts}")
    if any(name[:8] in test_dates for name, row in selected_rows.items() if row["split"] != "test"):
        raise ValueError("date grouping violated")

    yaml = (f'path: "{output.resolve().as_posix()}"\n'
            "train: images/train\n"
            "test: images/test\n"
            "names:\n")
    yaml += "".join(f"  {index}: {name}\n" for index, name in enumerate(CLASSES))
    (output / "data.yaml").write_text(yaml, encoding="utf-8")

    curation_path = batch / "curation_manifest.json"
    curation_path.write_text(json.dumps(curation, ensure_ascii=False, indent=2), encoding="utf-8")
    split_manifest = {
        "purpose": "grouped train/test split for the next block detector; test is held out",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_batch": str(batch.resolve()),
        "source_images": len(images),
        "human_saved_labels": len(labels),
        "selected_images": len(selected),
        "excluded": excluded,
        "classes": CLASSES,
        "image_size": [640, 480],
        "split_policy": (
            "Entire capture dates are assigned to one split; no image-level random split. "
            "Four complete dates were selected by exhaustive date-group search to approach "
            "20% test images and balanced four-class coverage."
        ),
        "test_dates": list(test_dates),
        "image_counts": image_counts,
        "class_box_counts": {
            split: {name: counts[split][name] for name in CLASSES} for split in counts},
        "coordinate_normalizations": curation["coordinate_normalizations"],
        "class_corrections": curation["class_corrections"],
        "label_validation": {
            split: {key: validations[split][key] for key in
                    ("images", "labeled_images", "class_box_counts", "ready_for_training")}
            for split in validations
        },
        "files": selected_rows,
        "warning": (
            "The test split is held out from optimization. If it is used as validation during "
            "training, its evaluation is no longer an independent final test."
        ),
    }
    (output / "split_manifest.json").write_text(
        json.dumps(split_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    readme = (
        "# 新批次积木检测数据集（train/test，按拍摄日期整组留出）\n\n"
        f"- 原图 165 张，其中人工保存标签 {len(labels)} 张；未标记 {len(unlabeled)} 张已舍弃。\n"
        f"- 1 张 `needs_recheck` 且漏画明显积木的图片不进入数据集。\n"
        f"- 最终 {len(selected)} 张：训练集 {image_counts['train']} 张，测试集 {image_counts['test']} 张。\n"
        f"- 4 类目标共 {sum(sum(c.values()) for c in counts.values())} 框；每类均覆盖两个划分。\n"
        "- 测试集整日留出日期：" + "、".join(test_dates) + "。同一日期/连续拍摄场景不会跨集合。\n"
        "- `data.yaml` 只声明 `train` 与 `test`；训练过程中如果要使用验证集，需另行决定，不能让最终测试集参与调参。\n"
        "- 人工原标签保留在 `manual/reviewed_labels/`，整理后的标签在 `final_labels/`；\n"
        "  排除项、两处明显颜色错类修正、1 处 6 位小数边界舍入修正见 `curation_manifest.json`。\n"
        "- `split_manifest.json` 记录逐图哈希、归属与划分统计。\n"
    )
    (output / "README.md").write_text(readme, encoding="utf-8")
    return {"output": str(output), "images": image_counts,
            "boxes": {split: sum(counts[split].values()) for split in counts},
            "class_boxes": split_manifest["class_box_counts"],
            "excluded": excluded, "curation": str(curation_path)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=Path,
                        default=Path("data/a_blocks/blocks_20261215_01"))
    parser.add_argument("--output", type=Path,
                        default=Path("data/a_blocks/blocks_20261215_01/dataset_v1"))
    parser.add_argument("--test-dates", nargs="+", default=list(TEST_DATES))
    args = parser.parse_args()
    print(json.dumps(build(args.batch, args.output, tuple(args.test_dates)),
                     ensure_ascii=False, indent=2))
