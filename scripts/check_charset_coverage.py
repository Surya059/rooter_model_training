#!/usr/bin/env python3
import argparse
from collections import Counter
from pathlib import Path


def load_dict(path: Path):
    chars = []
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            ch = line.rstrip('\n')
            if ch == '':
                # empty line is valid (space) in some dicts; keep as empty string
                chars.append(ch)
            else:
                chars.append(ch)
    return set(chars)


def iter_labels(label_file: Path):
    with label_file.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\n')
            if not line:
                continue
            if '\t' not in line:
                continue
            _, text = line.split('\t', 1)
            yield text


def main():
    parser = argparse.ArgumentParser(description='Check charset coverage vs labels.')
    parser.add_argument('--dict', dest='dict_path', required=True, help='Path to dictionary file')
    parser.add_argument('--labels', dest='labels_path', required=True, help='Path to label file (rec_gt_train.txt etc)')
    parser.add_argument('--report-top', type=int, default=50, help='Top missing chars to display')
    args = parser.parse_args()

    dict_chars = load_dict(Path(args.dict_path))
    missing_counts = Counter()
    total_chars = 0
    covered_chars = 0

    for text in iter_labels(Path(args.labels_path)):
        for ch in text:
            total_chars += 1
            if ch in dict_chars:
                covered_chars += 1
            else:
                missing_counts[ch] += 1

    unique_missing = len(missing_counts)
    coverage = (covered_chars / total_chars * 100.0) if total_chars else 0.0

    print(f'Total chars: {total_chars}')
    print(f'Covered chars: {covered_chars}')
    print(f'Coverage: {coverage:.2f}%')
    print(f'Unique missing chars: {unique_missing}')

    if unique_missing:
        print('Top missing chars (char, count):')
        for ch, count in missing_counts.most_common(args.report_top):
            printable = ch
            if ch == ' ':
                printable = '<SPACE>'
            elif ch == '\t':
                printable = '<TAB>'
            elif ch == '\n':
                printable = '<NEWLINE>'
            print(f'{printable}\t{count}')


if __name__ == '__main__':
    main()
