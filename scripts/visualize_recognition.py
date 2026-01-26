#!/usr/bin/env python3
import csv
import html
import os
import random
import sys
from pathlib import Path

import cv2
from rapidfuzz.distance import Levenshtein

# Ensure PaddleOCR is importable
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "PaddleOCR"))

from tools.infer import utility  # noqa: E402
from tools.infer.predict_rec import TextRecognizer  # noqa: E402


def decode_space_char(value: str) -> str:
    if value.startswith("\\u") or value.startswith("\\U") or value.startswith("\\x"):
        return value.encode("utf-8").decode("unicode_escape")
    return value


def load_labels(label_file: Path):
    entries = []
    with label_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or "\t" not in line:
                continue
            image, text = line.split("\t", 1)
            entries.append((image, text))
    return entries


def chunked(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


def main():
    parser = utility.init_args()
    parser.add_argument("--labels", required=True, help="Label file (rec_gt_val.txt)")
    parser.add_argument("--data-dir", required=True, help="Root data dir containing images/")
    parser.add_argument("--output-dir", required=True, help="Output dir for report")
    parser.add_argument("--max-samples", type=int, default=200, help="Max samples to visualize")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--copy-images", action="store_true", default=True, help="Copy images into report")
    parser.add_argument("--no-copy-images", dest="copy_images", action="store_false")
    parser.add_argument("--space-placeholder", default="\\u2581", help="Placeholder used for spaces")

    args = parser.parse_args()

    if not args.rec_model_dir:
        raise SystemExit("--rec_model_dir is required")
    if not args.rec_char_dict_path:
        raise SystemExit("--rec_char_dict_path is required")

    label_file = Path(args.labels)
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    images_out = output_dir / "images"
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.copy_images:
        images_out.mkdir(parents=True, exist_ok=True)

    entries = load_labels(label_file)
    if not entries:
        raise SystemExit("No valid label entries found")

    rng = random.Random(args.seed)
    rng.shuffle(entries)
    if args.max_samples > 0:
        entries = entries[: args.max_samples]

    space_char = decode_space_char(args.space_placeholder)

    text_recognizer = TextRecognizer(args)

    results = []
    total = 0
    correct = 0
    edit_sims = []
    confs = []

    for batch in chunked(entries, max(1, args.rec_batch_num)):
        imgs = []
        batch_meta = []
        for rel_path, gt in batch:
            img_path = data_dir / rel_path
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            imgs.append(img)
            batch_meta.append((rel_path, gt, img_path))

        if not imgs:
            continue

        rec_res, _ = text_recognizer(imgs)
        for (rel_path, gt, img_path), pred in zip(batch_meta, rec_res):
            if isinstance(pred, (list, tuple)) and len(pred) >= 2:
                pred_text = pred[0]
                pred_conf = float(pred[1])
            else:
                pred_text = pred
                pred_conf = None

            total += 1
            if pred_conf is not None:
                confs.append(pred_conf)

            # exact match on raw strings
            exact = pred_text == gt
            if exact:
                correct += 1

            # edit similarity
            dist = Levenshtein.distance(pred_text, gt)
            denom = max(len(gt), 1)
            edit_sim = 1.0 - (dist / denom)
            edit_sims.append(edit_sim)

            # display version (replace placeholder with spaces)
            gt_disp = gt.replace(space_char, " ")
            pred_disp = pred_text.replace(space_char, " ")

            # copy image if requested
            if args.copy_images:
                dst = images_out / Path(rel_path).name
                if not dst.exists():
                    dst.write_bytes(Path(img_path).read_bytes())
                img_ref = f"images/{dst.name}"
            else:
                img_ref = str(img_path)

            results.append({
                "image": img_ref,
                "rel_path": rel_path,
                "gt_raw": gt,
                "pred_raw": pred_text,
                "gt": gt_disp,
                "pred": pred_disp,
                "conf": pred_conf,
                "edit_sim": edit_sim,
                "exact": exact,
            })

    # Write CSV
    csv_path = output_dir / "results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "rel_path",
                "gt_raw",
                "pred_raw",
                "gt",
                "pred",
                "conf",
                "edit_sim",
                "exact",
                "image",
            ],
        )
        writer.writeheader()
        for row in results:
            writer.writerow(row)

    # Write HTML
    exact_rate = (correct / total) * 100 if total else 0
    avg_edit = sum(edit_sims) / len(edit_sims) if edit_sims else 0
    avg_conf = sum(confs) / len(confs) if confs else 0

    html_path = output_dir / "index.html"
    with html_path.open("w", encoding="utf-8") as f:
        f.write("<!doctype html><html><head><meta charset='utf-8'>\n")
        f.write("<style>body{font-family:Arial, sans-serif;} table{border-collapse:collapse;width:100%;} th,td{border:1px solid #ccc;padding:6px;} img{max-height:64px;} .bad{background:#ffecec;}</style>")
        f.write("</head><body>\n")
        f.write(f"<h2>OCR Recognition Report</h2>\n")
        f.write(
            f"<p>Total: {total} | Exact: {exact_rate:.2f}% | Avg edit sim: {avg_edit:.3f} | Avg conf: {avg_conf:.3f}</p>\n"
        )
        f.write("<table><tr><th>Image</th><th>GT</th><th>Pred</th><th>Conf</th><th>Edit Sim</th><th>Exact</th></tr>\n")
        for row in results:
            cls = " class='bad'" if not row["exact"] else ""
            f.write(f"<tr{cls}>")
            f.write(f"<td><img src='{html.escape(row['image'])}'></td>")
            f.write(f"<td>{html.escape(row['gt'])}</td>")
            f.write(f"<td>{html.escape(row['pred'])}</td>")
            conf = f"{row['conf']:.3f}" if row["conf"] is not None else ""
            f.write(f"<td>{conf}</td>")
            f.write(f"<td>{row['edit_sim']:.3f}</td>")
            f.write(f"<td>{'yes' if row['exact'] else 'no'}</td>")
            f.write("</tr>\n")
        f.write("</table></body></html>\n")

    print(f"Wrote report to {html_path}")
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()
