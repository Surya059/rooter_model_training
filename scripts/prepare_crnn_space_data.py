#!/usr/bin/env python3
import argparse
import json
import shutil
from pathlib import Path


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


def replace_placeholder(text: str, placeholder: str) -> str:
    if text is None:
        return text
    return text.replace(placeholder, " ")


def load_label_file(path: Path):
    entries = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or "\t" not in line:
                continue
            image, text = line.split("\t", 1)
            entries.append((image, text))
    return entries


def write_label_file(path: Path, entries):
    with path.open("w", encoding="utf-8") as f:
        for image, text in entries:
            f.write(f"{image}\t{text}\n")


def copy_images(images, input_dir: Path, output_dir: Path):
    for image in images:
        src = input_dir / image
        dst = output_dir / image
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(src, dst)


def link_images(input_images_dir: Path, output_images_dir: Path):
    if output_images_dir.exists():
        output_images_dir.unlink()
    output_images_dir.symlink_to(input_images_dir, target_is_directory=True)


def main():
    parser = argparse.ArgumentParser(
        description="Convert OCR labels with U+2581 placeholder to real spaces."
    )
    parser.add_argument(
        "--input-dir",
        default="ocr_ground_truth_data_processed_appdict",
        help="Input dataset dir",
    )
    parser.add_argument(
        "--output-dir",
        default="ocr_ground_truth_data_processed_appdict_space",
        help="Output dataset dir",
    )
    parser.add_argument(
        "--placeholder",
        default="\u2581",
        help="Placeholder to replace with space (default: U+2581)",
    )
    parser.add_argument(
        "--images-mode",
        choices=["copy", "link"],
        default="copy",
        help="How to populate images/",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite output dir")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    annotations_path = input_dir / "annotations.json"
    images_dir = input_dir / "images"
    train_file = input_dir / "rec_gt_train.txt"
    val_file = input_dir / "rec_gt_val.txt"

    if not annotations_path.exists():
        raise SystemExit(f"Missing {annotations_path}")
    if not images_dir.exists():
        raise SystemExit(f"Missing {images_dir}")
    if not train_file.exists() or not val_file.exists():
        raise SystemExit("Missing rec_gt_train.txt or rec_gt_val.txt in input dir")

    ensure_empty_dir(output_dir, args.force)

    train_entries = load_label_file(train_file)
    val_entries = load_label_file(val_file)

    replaced_count = 0

    def convert_entries(entries):
        nonlocal replaced_count
        converted = []
        for image, text in entries:
            new_text = replace_placeholder(text, args.placeholder)
            if new_text != text:
                replaced_count += 1
            converted.append((image, new_text))
        return converted

    train_out = convert_entries(train_entries)
    val_out = convert_entries(val_entries)

    write_label_file(output_dir / "rec_gt_train.txt", train_out)
    write_label_file(output_dir / "rec_gt_val.txt", val_out)

    # Update annotations.json
    annotations = json.loads(annotations_path.read_text(encoding="utf-8"))
    for item in annotations:
        if "text" in item:
            item["text"] = replace_placeholder(item["text"], args.placeholder)
    (output_dir / "annotations.json").write_text(
        json.dumps(annotations, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Copy dictionary
    dict_path = input_dir / "ppocr_keys_ocrv5.txt"
    if dict_path.exists():
        shutil.copy2(dict_path, output_dir / dict_path.name)

    # Images
    output_images_dir = output_dir / "images"
    if args.images_mode == "link":
        link_images(images_dir, output_images_dir)
    else:
        images = {image for image, _ in train_entries + val_entries}
        copy_images(images, input_dir, output_dir)

    stats = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "train_count": len(train_entries),
        "val_count": len(val_entries),
        "replaced_lines": replaced_count,
        "placeholder": args.placeholder.encode("unicode_escape").decode("utf-8"),
        "images_mode": args.images_mode,
    }
    (output_dir / "dataset_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Wrote {output_dir}")
    print(f"- train: {len(train_entries)}")
    print(f"- val:   {len(val_entries)}")
    print(f"- replaced_lines: {replaced_count}")


if __name__ == "__main__":
    main()
