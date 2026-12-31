#!/usr/bin/env python3
"""Split page-test lines into three runtest directories.

w1 latency goes to "single warp muilte instraction".
w2 latency goes to "muilte warp single instraction".
Read and write bandwidth go to "read write bandwidth".
Each split takes the next run number.
"""

import argparse
import re
import sys
from pathlib import Path

W1_DIR = "single warp muilte instraction"
W2_DIR = "muilte warp single instraction"
BW_DIR = "read write bandwidth"

PAGE_LAT = re.compile(r"^page_lat .*method=(w1|w2) ")
PAGE_BW = re.compile(r"^page_bw ")


def next_run_id(root):
    highest = 0
    if root.exists():
        for path in root.glob("*/*.log"):
            if path.stem.isdigit():
                highest = max(highest, int(path.stem))
    return highest + 1


def read_input(path):
    if path == "-":
        return sys.stdin.read()
    return Path(path).read_text(encoding="utf-8", errors="replace")


def classify(line):
    text = line.strip()
    match = PAGE_LAT.match(text)
    if match:
        return (W1_DIR if match.group(1) == "w1" else W2_DIR), text
    if PAGE_BW.match(text):
        return BW_DIR, text
    return None


def write_group(root, folder, run_name, source, rows):
    path = root / folder / f"{run_name}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        f"# run={run_name}",
        f"# type={folder}",
        f"# source={source}",
    ]
    path.write_text("\n".join(header + rows) + "\n", encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(
        description="Split page latency and bandwidth lines into runtest/"
    )
    parser.add_argument("logfile", help="benchmark log, or - for stdin")
    parser.add_argument("--root", default="runtest", help="data directory, default: runtest")
    args = parser.parse_args()

    grouped = {W1_DIR: [], W2_DIR: [], BW_DIR: []}
    for line in read_input(args.logfile).splitlines():
        item = classify(line)
        if item is None:
            continue
        folder, text = item
        grouped[folder].append(text)

    if not any(grouped.values()):
        print("no page_lat or page_bw lines found", file=sys.stderr)
        return 1

    root = Path(args.root)
    run_name = f"{next_run_id(root):03d}"
    source = "stdin" if args.logfile == "-" else str(Path(args.logfile))
    print(f"run={run_name}")
    for folder in (W1_DIR, W2_DIR, BW_DIR):
        if not grouped[folder]:
            continue
        print(write_group(root, folder, run_name, source, grouped[folder]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
