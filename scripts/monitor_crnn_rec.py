#!/usr/bin/env python3
import argparse
import csv
import html
import os
import pickle
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
PADDLE_DIR = ROOT_DIR / "PaddleOCR"


def read_label_entries(label_file):
    entries = []
    with open(label_file, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if not line or "\t" not in line:
                continue
            rel_path, text = line.split("\t", 1)
            entries.append((rel_path, text))
    return entries


def write_monitor_list(label_file, out_file, num_samples, seed):
    entries = read_label_entries(label_file)
    if not entries:
        raise SystemExit(f"No valid labels found in {label_file}")
    rng = random.Random(seed)
    if num_samples > 0 and num_samples < len(entries):
        entries = rng.sample(entries, num_samples)
    with open(out_file, "w", encoding="utf-8") as handle:
        for rel_path, text in entries:
            handle.write(f"{rel_path}\t{text}\n")
    return entries


def load_states(checkpoint_base):
    states_path = Path(f"{checkpoint_base}.states")
    if not states_path.exists():
        return None
    try:
        with states_path.open("rb") as handle:
            return pickle.load(handle)
    except Exception:
        return None


def levenshtein(a, b):
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def parse_predictions(preds_path, data_dir):
    preds = {}
    with open(preds_path, "r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            image_path = parts[0]
            pred_text = parts[1]
            pred_conf = parts[2] if len(parts) > 2 else ""
            rel_path = os.path.relpath(image_path, data_dir)
            preds[rel_path] = (pred_text, pred_conf, image_path)
    return preds


def build_report(entries, preds, data_dir, output_dir, copy_images):
    results = []
    total = 0
    matched = 0
    edit_sims = []
    confs = []
    missing = 0

    images_dir = Path(output_dir) / "images"
    if copy_images:
        images_dir.mkdir(parents=True, exist_ok=True)

    for rel_path, gt in entries:
        total += 1
        pred_text, pred_conf, image_path = preds.get(
            rel_path, ("", "", str(Path(data_dir) / rel_path))
        )
        if rel_path not in preds:
            missing += 1
        exact = pred_text == gt
        if exact:
            matched += 1
        dist = levenshtein(pred_text, gt)
        denom = max(len(gt), 1)
        edit_sim = 1.0 - (dist / denom)
        edit_sims.append(edit_sim)
        if pred_conf not in ("", None):
            try:
                confs.append(float(pred_conf))
            except ValueError:
                pass

        if copy_images:
            dst = images_dir / Path(rel_path).name
            if not dst.exists() and Path(image_path).exists():
                shutil.copy2(image_path, dst)
            img_ref = f"images/{dst.name}"
        else:
            img_ref = image_path

        results.append(
            {
                "rel_path": rel_path,
                "gt": gt,
                "pred": pred_text,
                "conf": pred_conf,
                "edit_sim": edit_sim,
                "exact": exact,
                "image": img_ref,
            }
        )

    exact_rate = (matched / total) * 100 if total else 0
    avg_edit = sum(edit_sims) / len(edit_sims) if edit_sims else 0
    avg_conf = sum(confs) / len(confs) if confs else 0

    csv_path = Path(output_dir) / "report.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "rel_path",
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

    html_path = Path(output_dir) / "index.html"
    with html_path.open("w", encoding="utf-8") as handle:
        handle.write("<!doctype html><html><head><meta charset='utf-8'>\n")
        handle.write(
            "<style>"
            "body{font-family:Arial,sans-serif;margin:16px;}"
            "table{border-collapse:collapse;width:100%;}"
            "th,td{border:1px solid #ccc;padding:6px;vertical-align:top;}"
            "img{max-height:64px;}"
            ".bad{background:#ffecec;}"
            ".text{white-space:pre-wrap;}"
            "</style></head><body>\n"
        )
        handle.write("<h2>CRNN Monitor Report</h2>\n")
        handle.write(
            "<p>"
            f"Total: {total} | Exact: {exact_rate:.2f}% | "
            f"Avg edit sim: {avg_edit:.3f} | Avg conf: {avg_conf:.3f} | "
            f"Missing preds: {missing}"
            "</p>\n"
        )
        handle.write(
            "<table><tr>"
            "<th>Image</th><th>GT</th><th>Pred</th>"
            "<th>Conf</th><th>Edit Sim</th><th>Exact</th>"
            "</tr>\n"
        )
        for row in results:
            cls = " class='bad'" if not row["exact"] else ""
            handle.write(f"<tr{cls}>")
            handle.write(f"<td><img src='{html.escape(row['image'])}'></td>")
            handle.write(f"<td class='text'>{html.escape(row['gt'])}</td>")
            handle.write(f"<td class='text'>{html.escape(row['pred'])}</td>")
            conf = row["conf"]
            handle.write(f"<td>{html.escape(str(conf))}</td>")
            handle.write(f"<td>{row['edit_sim']:.3f}</td>")
            handle.write(f"<td>{'yes' if row['exact'] else 'no'}</td>")
            handle.write("</tr>\n")
        handle.write("</table></body></html>\n")

    return html_path


def main():
    parser = argparse.ArgumentParser(
        description="Run CRNN inference on a small monitor set and write a report."
    )
    parser.add_argument(
        "--config",
        default=str(ROOT_DIR / "configs/rooter_crnn_rec.yml"),
        help="Training config file.",
    )
    parser.add_argument(
        "--checkpoint",
        default=str(ROOT_DIR / "PaddleOCR/output/rooter_crnn_rec/latest"),
        help="Checkpoint base path (without extension).",
    )
    parser.add_argument(
        "--data-dir",
        default=str(ROOT_DIR / "ocr_ground_truth_data_processed_appdict_space"),
        help="Root data dir containing images/",
    )
    parser.add_argument(
        "--labels",
        default=str(
            ROOT_DIR
            / "ocr_ground_truth_data_processed_appdict_space/rec_gt_val.txt"
        ),
        help="Label file for monitoring.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT_DIR / "PaddleOCR/output/rooter_crnn_rec/monitor"),
        help="Output directory for monitor runs.",
    )
    parser.add_argument("--num-samples", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--refresh-list",
        action="store_true",
        help="Regenerate monitor list from labels.",
    )
    parser.add_argument(
        "--copy-images",
        action="store_true",
        help="Copy images into the report folder.",
    )
    parser.add_argument(
        "--use-gpu",
        action="store_true",
        help="Use GPU for inference (default: CPU).",
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    monitor_list = output_dir / "monitor_list.txt"
    if args.refresh_list or not monitor_list.exists():
        entries = write_monitor_list(
            args.labels, monitor_list, args.num_samples, args.seed
        )
    else:
        entries = read_label_entries(monitor_list)

    states = load_states(args.checkpoint)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    if states and isinstance(states, dict):
        global_step = states.get("global_step")
        epoch = states.get("epoch")
        suffix = f"step_{global_step}_epoch_{epoch}" if global_step is not None else ""
    else:
        suffix = ""
    run_name = "_".join([p for p in [timestamp, suffix] if p])
    run_dir = output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    preds_path = run_dir / "preds.txt"

    env = os.environ.copy()
    env["PYTHONPATH"] = str(PADDLE_DIR)
    if not args.use_gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""

    cmd = [
        sys.executable,
        str(PADDLE_DIR / "tools/infer_rec.py"),
        "-c",
        args.config,
        "-o",
        f"Global.checkpoints={args.checkpoint}",
        f"Global.infer_img={args.data_dir}",
        f"Global.infer_list={monitor_list}",
        f"Global.save_res_path={preds_path}",
        f"Global.use_gpu={str(args.use_gpu)}",
    ]
    subprocess.run(cmd, env=env, check=True)

    preds = parse_predictions(preds_path, args.data_dir)
    html_path = build_report(
        entries, preds, args.data_dir, run_dir, args.copy_images
    )

    print(f"Wrote monitor report to {html_path}")


if __name__ == "__main__":
    main()
