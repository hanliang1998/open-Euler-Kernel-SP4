#!/usr/bin/env python3
"""Split one gpu_ubmem_bench log into per-type files.

Each invocation takes the next run number. Every type folder gets that same
number, so run 002 is runtest/lat_rd/002.log, runtest/bw/002.log, and so on.

The bw_* types only appear in older logs that measured bandwidth per grain.
"""

import argparse
import re
import sys
from pathlib import Path

TYPE_ORDER = (
    "meta",
    "check",
    "lat_rd",
    "lat_wr",
    "traverse",
    "bw",
    "scatter",
    "page_lat",
    "page_bw",
    "bw_rd",
    "bw_wr",
    "bw_rdwr",
    "bw_frd",
    "bw_fwr",
    "bw_frdwr",
)

PATTERNS = (
    ("meta", re.compile(r"^first page numa node=")),
    ("meta", re.compile(r"^cuda clock_khz=")),
    ("meta", re.compile(r"^mlock warning:")),
    ("meta", re.compile(r"^page region_bytes=")),
    ("check", re.compile(r"^check gpu_(read|write) bad_words=")),
    ("lat_rd", re.compile(r"^lat_rd grain=")),
    ("lat_wr", re.compile(r"^lat_wr grain=")),
    ("traverse", re.compile(r"^traverse grain=")),
    ("bw", re.compile(r"^bw op=(?:rd|wr|rdwr) max_MBps=")),
    ("scatter", re.compile(r"^scatter op=(?:h2d|d2h) ")),
    ("page_lat", re.compile(r"^page_lat method=")),
    ("page_bw", re.compile(r"^page_bw method=")),
    ("bw_grain", re.compile(r"^bw op=(rd|wr|rdwr|frd|fwr|frdwr) grain=")),
)


def classify(line):
    text = line.strip()
    if not text:
        return None
    for kind, pattern in PATTERNS:
        match = pattern.match(text)
        if not match:
            continue
        if kind == "bw_grain":
            return "bw_" + match.group(1), text
        return kind, text
    return None


def next_run_id(root):
    highest = 0
    if root.exists():
        for path in root.glob("*/*.log"):
            if path.stem.isdigit():
                highest = max(highest, int(path.stem))
    return highest + 1


def format_run_id(run_id):
    return f"{run_id:03d}"


def read_input(path):
    if path == "-":
        return sys.stdin.read()
    return Path(path).read_text(encoding="utf-8", errors="replace")


def split_lines(text):
    grouped = {name: [] for name in TYPE_ORDER}
    ignored = 0
    for line in text.splitlines():
        item = classify(line)
        if item is None:
            if line.strip():
                ignored += 1
            continue
        kind, text_line = item
        grouped[kind].append(text_line)
    return grouped, ignored


def write_run(root, run_name, source, grouped):
    written = []
    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for kind in TYPE_ORDER:
        rows = grouped[kind]
        if not rows:
            continue
        folder = root / kind
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{run_name}.log"
        header = [
            f"# run={run_name}",
            f"# type={kind}",
            f"# source={source}",
        ]
        path.write_text("\n".join(header + rows) + "\n", encoding="utf-8")
        written.append(path)
    return written


def main():
    parser = argparse.ArgumentParser(
        description="Split gpu_ubmem_bench output into runtest/<type>/<run>.log"
    )
    parser.add_argument("logfile", help="benchmark log, or - for stdin")
    parser.add_argument(
        "--root",
        default="runtest",
        help="data directory, default: runtest",
    )
    args = parser.parse_args()

    text = read_input(args.logfile)
    grouped, ignored = split_lines(text)
    if not any(grouped[kind] for kind in TYPE_ORDER if kind != "meta"):
        print("no gpu_ubmem_bench result lines found", file=sys.stderr)
        return 1

    root = Path(args.root)
    run_id = next_run_id(root)
    run_name = format_run_id(run_id)
    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / f"{run_name}.log"
    raw_path.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")

    source = "stdin" if args.logfile == "-" else str(Path(args.logfile))
    written = write_run(root, run_name, source, grouped)

    print(f"run={run_name}")
    print(f"raw={raw_path}")
    for path in written:
        print(path)
    if ignored:
        print(f"ignored_lines={ignored}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
