#!/usr/bin/env python3
import argparse
import json
import re
import shutil
from collections import Counter
from pathlib import Path


def decode_space_char(value: str) -> str:
    # Allow passing '\uXXXX' or '\UXXXXXXXX' or '\xXX' escapes via CLI
    if value.startswith('\\u') or value.startswith('\\U') or value.startswith('\\x'):
        return value.encode('utf-8').decode('unicode_escape')
    return value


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


def load_dict(path: Path):
    return set(path.read_text(encoding='utf-8').splitlines())


def load_annotations(path: Path):
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, list):
        raise ValueError(f"Expected list in {path}, got {type(data)}")
    return data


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


def normalize_text(text, dict_chars, space_char, collapse_space, drop_unsupported):
    # Replace tabs/newlines with spaces, then optionally collapse runs
    text = re.sub(r"[\t\r\n]+", " ", text)
    if collapse_space:
        text = re.sub(r" +", " ", text)
    text = text.strip()

    if space_char is not None:
        text = text.replace(" ", space_char)

    # Filter unsupported characters
    unsupported = [ch for ch in text if ch not in dict_chars]
    if unsupported:
        if drop_unsupported:
            return None, unsupported
        text = "".join(ch for ch in text if ch in dict_chars)

    if text == "":
        return None, unsupported

    return text, unsupported


def load_split(label_file: Path):
    entries = []
    with label_file.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\n')
            if not line or '\t' not in line:
                continue
            image, text = line.split('\t', 1)
            entries.append((image, text))
    return entries


def write_label_file(path: Path, records):
    with path.open('w', encoding='utf-8') as f:
        for rec in records:
            f.write(f"{rec['image']}\t{rec['text']}\n")


def main():
    parser = argparse.ArgumentParser(description='Normalize OCR labels to match a dictionary.')
    parser.add_argument('--input-dir', default='ocr_ground_truth_data_processed', help='Input dataset dir')
    parser.add_argument('--output-dir', default='ocr_ground_truth_data_processed_appdict', help='Output dataset dir')
    parser.add_argument('--dict', dest='dict_path', default='ppocr_keys_ocrv5.txt', help='Dictionary file (path or name within input-dir)')
    parser.add_argument('--space-char', default='\\u2581', help='Placeholder for spaces (must exist in dict). Use "" to drop spaces.')
    parser.add_argument('--collapse-space', action='store_true', default=True, help='Collapse multiple spaces')
    parser.add_argument('--no-collapse-space', dest='collapse_space', action='store_false', help='Keep multiple spaces')
    parser.add_argument('--drop-unsupported', action='store_true', default=True, help='Drop samples with unsupported chars')
    parser.add_argument('--keep-unsupported', dest='drop_unsupported', action='store_false', help='Strip unsupported chars instead of dropping')
    parser.add_argument('--images-mode', choices=['copy','link'], default='copy', help='How to populate images/')
    parser.add_argument('--force', action='store_true', help='Overwrite output directory if it exists')
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    annotations_path = input_dir / 'annotations.json'
    images_dir = input_dir / 'images'
    train_file = input_dir / 'rec_gt_train.txt'
    val_file = input_dir / 'rec_gt_val.txt'

    if not annotations_path.exists():
        raise SystemExit(f"Missing {annotations_path}")
    if not images_dir.exists():
        raise SystemExit(f"Missing {images_dir}")
    if not train_file.exists() or not val_file.exists():
        raise SystemExit('Missing rec_gt_train.txt or rec_gt_val.txt in input dir')

    dict_path = Path(args.dict_path)
    if not dict_path.is_absolute():
        dict_path = input_dir / dict_path
    if not dict_path.exists():
        raise SystemExit(f"Missing dict file: {dict_path}")

    dict_chars = load_dict(dict_path)
    space_char = decode_space_char(args.space_char) if args.space_char != "" else None

    if space_char is not None and space_char not in dict_chars:
        raise SystemExit(f"Space placeholder {repr(space_char)} not found in dictionary")

    annotations = load_annotations(annotations_path)
    label_by_image = {a['image']: a.get('label') for a in annotations}

    train_entries = load_split(train_file)
    val_entries = load_split(val_file)

    processed_records = []
    train_records = []
    val_records = []
    missing_label = 0
    dropped = 0
    unsupported_counts = Counter()

    for split_name, entries in [('train', train_entries), ('val', val_entries)]:
        for image, text in entries:
            label = label_by_image.get(image)
            if label is None:
                missing_label += 1
                continue
            normalized, unsupported = normalize_text(
                text,
                dict_chars,
                space_char=space_char,
                collapse_space=args.collapse_space,
                drop_unsupported=args.drop_unsupported,
            )
            if unsupported:
                unsupported_counts.update(unsupported)
            if normalized is None:
                dropped += 1
                continue
            rec = {'image': image, 'label': label, 'text': normalized}
            processed_records.append(rec)
            if split_name == 'train':
                train_records.append(rec)
            else:
                val_records.append(rec)

    ensure_empty_dir(output_dir, args.force)

    output_images_dir = output_dir / 'images'
    if args.images_mode == 'link':
        link_images(images_dir, output_images_dir)
    else:
        copy_images(processed_records, input_dir, output_dir)

    # Write updated annotations.json
    (output_dir / 'annotations.json').write_text(
        json.dumps(processed_records, ensure_ascii=False, indent=2), encoding='utf-8'
    )

    write_label_file(output_dir / 'rec_gt_train.txt', train_records)
    write_label_file(output_dir / 'rec_gt_val.txt', val_records)

    # Copy dictionary into output for convenience
    shutil.copy2(dict_path, output_dir / dict_path.name)

    stats = {
        'total_input_train': len(train_entries),
        'total_input_val': len(val_entries),
        'total_output': len(processed_records),
        'train_output': len(train_records),
        'val_output': len(val_records),
        'dropped_samples': dropped,
        'missing_label': missing_label,
        'space_placeholder': args.space_char,
        'collapse_space': args.collapse_space,
        'drop_unsupported': args.drop_unsupported,
        'unique_unsupported_chars': len(unsupported_counts),
        'unsupported_char_top': unsupported_counts.most_common(50),
    }
    (output_dir / 'dataset_stats.json').write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding='utf-8'
    )

    print(f"Wrote {output_dir}")
    print(f"- train: {len(train_records)}")
    print(f"- val:   {len(val_records)}")
    print(f"- dropped: {dropped}")
    print(f"- unsupported unique chars: {len(unsupported_counts)}")


if __name__ == '__main__':
    main()
