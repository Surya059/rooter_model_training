#!/usr/bin/env python3
import copy
import csv
import html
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


def parse_pred(pred):
    if isinstance(pred, (list, tuple)) and len(pred) >= 2:
        return pred[0], float(pred[1])
    return pred, None


def normalize_space(text: str, space_char: str) -> str:
    if not text:
        return text
    return text.replace(space_char, " ")


def main():
    parser = utility.init_args()
    parser.add_argument("--labels", required=True, help="Label file (rec_gt_val.txt)")
    parser.add_argument("--data-dir", required=True, help="Root data dir containing images/")
    parser.add_argument("--output-dir", required=True, help="Output dir for report")
    parser.add_argument("--rec-model-dir-a", required=True, help="Inference dir for model A")
    parser.add_argument("--rec-model-dir-b", required=True, help="Inference dir for model B")
    parser.add_argument("--model-a-name", default="pretrained", help="Display name for model A")
    parser.add_argument("--model-b-name", default="finetuned", help="Display name for model B")
    parser.add_argument("--max-samples", type=int, default=200, help="Max samples to visualize")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--copy-images", action="store_true", default=True, help="Copy images into report")
    parser.add_argument("--no-copy-images", dest="copy_images", action="store_false")
    parser.add_argument("--space-placeholder", default="\\u2581", help="Placeholder used for spaces")

    args = parser.parse_args()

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

    args_a = copy.copy(args)
    args_a.rec_model_dir = args.rec_model_dir_a
    args_b = copy.copy(args)
    args_b.rec_model_dir = args.rec_model_dir_b

    rec_a = TextRecognizer(args_a)
    rec_b = TextRecognizer(args_b)

    results = []
    stats = {
        "a": {"total": 0, "correct": 0, "edit_sims": [], "confs": []},
        "b": {"total": 0, "correct": 0, "edit_sims": [], "confs": []},
    }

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

        rec_res_a, _ = rec_a(imgs)
        rec_res_b, _ = rec_b(imgs)

        for (rel_path, gt, img_path), pred_a, pred_b in zip(
            batch_meta, rec_res_a, rec_res_b
        ):
            pred_text_a, conf_a = parse_pred(pred_a)
            pred_text_b, conf_b = parse_pred(pred_b)

            gt_norm = normalize_space(gt, space_char)
            pred_norm_a = normalize_space(pred_text_a, space_char)
            pred_norm_b = normalize_space(pred_text_b, space_char)

            # exact match on normalized strings
            exact_a = pred_norm_a == gt_norm
            exact_b = pred_norm_b == gt_norm

            # edit similarity on normalized strings
            dist_a = Levenshtein.distance(pred_norm_a, gt_norm)
            dist_b = Levenshtein.distance(pred_norm_b, gt_norm)
            denom = max(len(gt_norm), 1)
            edit_sim_a = 1.0 - (dist_a / denom)
            edit_sim_b = 1.0 - (dist_b / denom)

            stats["a"]["total"] += 1
            stats["b"]["total"] += 1
            if exact_a:
                stats["a"]["correct"] += 1
            if exact_b:
                stats["b"]["correct"] += 1
            stats["a"]["edit_sims"].append(edit_sim_a)
            stats["b"]["edit_sims"].append(edit_sim_b)
            if conf_a is not None:
                stats["a"]["confs"].append(conf_a)
            if conf_b is not None:
                stats["b"]["confs"].append(conf_b)

            if edit_sim_a > edit_sim_b:
                winner = "A"
            elif edit_sim_b > edit_sim_a:
                winner = "B"
            else:
                winner = "tie"

            # display version (normalized)
            gt_disp = gt_norm
            pred_disp_a = pred_norm_a
            pred_disp_b = pred_norm_b

            # copy image if requested
            if args.copy_images:
                dst = images_out / Path(rel_path).name
                if not dst.exists():
                    dst.write_bytes(Path(img_path).read_bytes())
                img_ref = f"images/{dst.name}"
            else:
                img_ref = str(img_path)

            results.append(
                {
                    "image": img_ref,
                    "rel_path": rel_path,
                    "gt_raw": gt,
                    "pred_a_raw": pred_text_a,
                    "pred_b_raw": pred_text_b,
                    "gt": gt_disp,
                    "pred_a": pred_disp_a,
                    "pred_b": pred_disp_b,
                    "conf_a": conf_a,
                    "conf_b": conf_b,
                    "edit_sim_a": edit_sim_a,
                    "edit_sim_b": edit_sim_b,
                    "exact_a": exact_a,
                    "exact_b": exact_b,
                    "winner": winner,
                }
            )

    def summarize(key):
        total = stats[key]["total"]
        correct = stats[key]["correct"]
        exact_rate = (correct / total) * 100 if total else 0
        edit_sims = stats[key]["edit_sims"]
        confs = stats[key]["confs"]
        avg_edit = sum(edit_sims) / len(edit_sims) if edit_sims else 0
        avg_conf = sum(confs) / len(confs) if confs else 0
        return exact_rate, avg_edit, avg_conf

    exact_a, avg_edit_a, avg_conf_a = summarize("a")
    exact_b, avg_edit_b, avg_conf_b = summarize("b")

    # Write CSV
    csv_path = output_dir / "results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "rel_path",
                "gt_raw",
                "pred_a_raw",
                "pred_b_raw",
                "gt",
                "pred_a",
                "pred_b",
                "conf_a",
                "conf_b",
                "edit_sim_a",
                "edit_sim_b",
                "exact_a",
                "exact_b",
                "winner",
                "image",
            ],
        )
        writer.writeheader()
        for row in results:
            writer.writerow(row)

    # Write HTML
    html_path = output_dir / "index.html"
    with html_path.open("w", encoding="utf-8") as f:
        f.write("<!doctype html><html><head><meta charset='utf-8'>\n")
        f.write(
            "<style>"
            "body{font-family:Arial, sans-serif;}"
            "table{border-collapse:collapse;width:100%;}"
            "th,td{border:1px solid #ccc;padding:6px;vertical-align:top;}"
            "img{max-height:64px;}"
            ".win-a{background:#eaf6ff;}"
            ".win-b{background:#eaffea;}"
            ".tie{background:#f8f8f8;}"
            "</style>"
        )
        f.write("</head><body>\n")
        f.write("<h2>OCR Recognition Comparison</h2>\n")
        f.write(
            "<p>"
            f"Model A: {html.escape(args.model_a_name)} | "
            f"Model B: {html.escape(args.model_b_name)}"
            "</p>\n"
        )
        f.write(
            "<table>"
            "<tr><th></th><th>Exact</th><th>Avg Edit Sim</th><th>Avg Conf</th></tr>"
        )
        f.write(
            "<tr>"
            f"<td>{html.escape(args.model_a_name)}</td>"
            f"<td>{exact_a:.2f}%</td>"
            f"<td>{avg_edit_a:.3f}</td>"
            f"<td>{avg_conf_a:.3f}</td>"
            "</tr>"
        )
        f.write(
            "<tr>"
            f"<td>{html.escape(args.model_b_name)}</td>"
            f"<td>{exact_b:.2f}%</td>"
            f"<td>{avg_edit_b:.3f}</td>"
            f"<td>{avg_conf_b:.3f}</td>"
            "</tr>"
        )
        f.write("</table>\n")
        f.write(
            "<table><tr>"
            "<th>Image</th><th>GT</th>"
            f"<th>Pred ({html.escape(args.model_a_name)})</th>"
            "<th>Conf A</th><th>Edit A</th>"
            f"<th>Pred ({html.escape(args.model_b_name)})</th>"
            "<th>Conf B</th><th>Edit B</th><th>Winner</th>"
            "</tr>\n"
        )
        for row in results:
            cls = "tie"
            if row["winner"] == "A":
                cls = "win-a"
            elif row["winner"] == "B":
                cls = "win-b"
            f.write(f"<tr class='{cls}'>")
            f.write(f"<td><img src='{html.escape(row['image'])}'></td>")
            f.write(f"<td>{html.escape(row['gt'])}</td>")
            f.write(f"<td>{html.escape(row['pred_a'])}</td>")
            conf_a = f"{row['conf_a']:.3f}" if row["conf_a"] is not None else ""
            f.write(f"<td>{conf_a}</td>")
            f.write(f"<td>{row['edit_sim_a']:.3f}</td>")
            f.write(f"<td>{html.escape(row['pred_b'])}</td>")
            conf_b = f"{row['conf_b']:.3f}" if row["conf_b"] is not None else ""
            f.write(f"<td>{conf_b}</td>")
            f.write(f"<td>{row['edit_sim_b']:.3f}</td>")
            f.write(f"<td>{row['winner']}</td>")
            f.write("</tr>\n")
        f.write("</table></body></html>\n")

    print(f"Wrote report to {html_path}")
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()
