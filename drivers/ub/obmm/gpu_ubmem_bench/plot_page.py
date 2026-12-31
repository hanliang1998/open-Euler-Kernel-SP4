#!/usr/bin/env python3
"""Draw w1 latency, w2 latency, and page bandwidth for one split run.

Latency is converted from ns to us. Bandwidth is converted from MB/s to GB/s.
Every point is labeled with its value.
"""

import argparse
import re
import sys
from pathlib import Path

W1_DIR = "single warp muilte instraction"
W2_DIR = "muilte warp single instraction"
BW_DIR = "read write bandwidth"

PAGE_LAT = re.compile(
    r"^page_lat grain=(\d+) method=(w1|w2) order=(\w+) ns=([0-9.]+) "
)
PAGE_BW = re.compile(
    r"^page_bw grain=(\d+) op=(rd|wr) .* MBps=([0-9.]+)"
)


def normalize_run(text):
    if not text.isdigit():
        raise SystemExit(f"run id must be a number, got {text}")
    return f"{int(text):03d}"


def data_lines(path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        rows.append(line.strip())
    return rows


def load_latency(path, method):
    series = {}
    if not path.exists():
        return series
    for line in data_lines(path):
        match = PAGE_LAT.match(line)
        if not match or match.group(2) != method:
            continue
        grain = int(match.group(1))
        order = match.group(3)
        series.setdefault(order, []).append((grain, float(match.group(4)) / 1000.0))
    return {name: sorted(points) for name, points in series.items()}


def load_bandwidth(path):
    series = {}
    if not path.exists():
        return series
    for line in data_lines(path):
        match = PAGE_BW.match(line)
        if not match:
            continue
        grain = int(match.group(1))
        op = "Read" if match.group(2) == "rd" else "Write"
        series.setdefault(op, []).append((grain, float(match.group(3)) / 1000.0))
    return {name: sorted(points) for name, points in series.items()}


def label_points(ax, series, positions):
    names = list(series)
    for index, name in enumerate(names):
        above = index % 2 == 0
        for grain, value in series[name]:
            ax.annotate(
                f"{value:.2f}",
                (positions[grain], value),
                textcoords="offset points",
                xytext=(0, 7 if above else -12),
                ha="center",
                fontsize=7,
            )


def draw_lines(plt, title, ylabel, series, out_path):
    if not series:
        return False
    grains = sorted({grain for points in series.values() for grain, _ in points})
    positions = {grain: index for index, grain in enumerate(grains)}
    fig, ax = plt.subplots(figsize=(10.4, 5.4))
    for name, points in series.items():
        ax.plot(
            [positions[grain] for grain, _ in points],
            [value for _, value in points],
            marker="o",
            linewidth=1.6,
            label=name,
        )
    label_points(ax, series, positions)
    ax.set_xticks(range(len(grains)))
    ax.set_xticklabels([str(grain) for grain in grains])
    ax.set_xlabel("Grain (bytes)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.7)
    ax.legend()
    ax.margins(x=0.04, y=0.18)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return True


def main():
    parser = argparse.ArgumentParser(description="Plot one split page-test run")
    parser.add_argument("run", help="run number, for example 001")
    parser.add_argument("--root", default="runtest", help="split data directory")
    parser.add_argument("--out", default="runplot", help="figure directory")
    args = parser.parse_args()

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is required: python3 -m pip install matplotlib", file=sys.stderr)
        return 1

    run_name = normalize_run(args.run)
    root = Path(args.root)
    out = Path(args.out)
    drawn = []

    charts = (
        (
            W1_DIR,
            load_latency(root / W1_DIR / f"{run_name}.log", "w1"),
            f"w1 latency  run {run_name}",
            "Latency (us)",
        ),
        (
            W2_DIR,
            load_latency(root / W2_DIR / f"{run_name}.log", "w2"),
            f"w2 latency  run {run_name}",
            "Latency (us)",
        ),
        (
            BW_DIR,
            load_bandwidth(root / BW_DIR / f"{run_name}.log"),
            f"Page bandwidth  run {run_name}",
            "Bandwidth (GB/s)",
        ),
    )
    for folder, series, title, ylabel in charts:
        path = out / folder / f"{run_name}.png"
        if draw_lines(plt, title, ylabel, series, path):
            drawn.append(path)
            print(path)

    if not drawn:
        print(f"no split page data for run {run_name}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
