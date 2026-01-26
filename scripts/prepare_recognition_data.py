#!/usr/bin/env python3
import argparse
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path


def sanitize_text(text: str) -> str:
    if text is None:
        return ""
    # Replace tabs/newlines with a single space
    return re.sub(r"[\t\r\n]+", " ", text)


def load_annotations(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected list in {path}, got {type(data)}")
    return data


def ensure_empty_dir(path: Path, force: bool):
    if path.exists():
        if any(path.iterdir()):
            if not force:
                raise SystemExit(
                    f"Output directory {path} exists and is not empty. Use --force to overwrite."
                )
            shutil.rmtree(path)
        else:
            path.rmdir()
    path.mkdir(parents=True, exist_ok=True)


def copy_images(records, input_dir: Path, output_dir: Path):
    for rec in records:
        src = input_dir / rec["image"]
        dst = output_dir / rec["image"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(src, dst)


def link_images(input_images_dir: Path, output_images_dir: Path):
    if output_images_dir.exists():
        output_images_dir.unlink()
    output_images_dir.symlink_to(input_images_dir, target_is_directory=True)


def write_label_file(path: Path, records):
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(f"{rec['image']}\t{rec['text']}\n")


def main():
    parser = argparse.ArgumentParser(description="Prepare OCR recognition dataset for PaddleOCR.")
    parser.add_argument(
        "--input-dir",
        default="ocr_ground_truth_data",
        help="Input dataset dir containing annotations.json and images/",
    )
    parser.add_argument(
        "--output-dir",
        default="ocr_ground_truth_data_processed",
        help="Output dataset dir (will be created)",
    )
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split")
    parser.add_argument(
        "--min-samples-for-val",
        type=int,
        default=10,
        help="Minimum samples per category to allocate any validation items",
    )
    parser.add_argument(
        "--images-mode",
        choices=["copy", "link"],
        default="copy",
        help="How to populate output images/: copy files or symlink",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite output directory if it exists",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    annotations_path = input_dir / "annotations.json"
    images_dir = input_dir / "images"

    if not annotations_path.exists():
        raise SystemExit(f"Missing {annotations_path}")
    if not images_dir.exists():
        raise SystemExit(f"Missing {images_dir}")

    raw = load_annotations(annotations_path)

    records = []
    seen_images = set()
    dup_images = 0
    missing_images = 0
    changed = 0
    with_tab_or_newline = 0

    for item in raw:
        image = item.get("image")
        label = item.get("label")
        text = item.get("text")
        if not image or text is None:
            continue
        if image in seen_images:
            dup_images += 1
            continue
        seen_images.add(image)
        if not (input_dir / image).exists():
            missing_images += 1
            continue
        if "\t" in text or "\n" in text or "\r" in text:
            with_tab_or_newline += 1
        sanitized = sanitize_text(text)
        if sanitized != text:
            changed += 1
        records.append({"image": image, "label": label, "text": sanitized})

    if missing_images:
        raise SystemExit(f"Missing {missing_images} images referenced by annotations.json")

    # Stratified split by category label
    rng = random.Random(args.seed)
    by_label = defaultdict(list)
    for rec in records:
        by_label[rec["label"]].append(rec)

    train_records = []
    val_records = []
    for label, items in sorted(by_label.items()):
        rng.shuffle(items)
        if len(items) < args.min_samples_for_val:
            train_records.extend(items)
            continue
        val_count = max(1, int(round(len(items) * args.val_ratio)))
        if val_count >= len(items):
            val_count = len(items) - 1
        val_records.extend(items[:val_count])
        train_records.extend(items[val_count:])

    rng.shuffle(train_records)
    rng.shuffle(val_records)

    ensure_empty_dir(output_dir, args.force)

    output_images_dir = output_dir / "images"
    if args.images_mode == "link":
        link_images(images_dir, output_images_dir)
    else:
        copy_images(records, input_dir, output_dir)

    # Write sanitized annotations.json
    (output_dir / "annotations.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Write PaddleOCR-style label files
    write_label_file(output_dir / "rec_gt_train.txt", train_records)
    write_label_file(output_dir / "rec_gt_val.txt", val_records)

    stats = {
        "total_records": len(records),
        "train_records": len(train_records),
        "val_records": len(val_records),
        "val_ratio_requested": args.val_ratio,
        "val_ratio_actual": len(val_records) / len(records) if records else 0.0,
        "seed": args.seed,
        "min_samples_for_val": args.min_samples_for_val,
        "changed_labels": changed,
        "labels_with_tab_or_newline": with_tab_or_newline,
        "duplicate_images_skipped": dup_images,
        "categories": Counter(r["label"] for r in records),
        "categories_train": Counter(r["label"] for r in train_records),
        "categories_val": Counter(r["label"] for r in val_records),
    }
    (output_dir / "dataset_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Wrote {output_dir}")
    print(f"- train: {len(train_records)}")
    print(f"- val:   {len(val_records)}")
    print(f"- changed labels: {changed}")
    print(f"- labels with tab/newline: {with_tab_or_newline}")


if __name__ == "__main__":
    main()
