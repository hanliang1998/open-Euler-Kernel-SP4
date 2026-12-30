#!/usr/bin/env python3
"""Draw one figure per result type for a split run number."""

import argparse
import re
import sys
from pathlib import Path

PLOT_TYPES = (
    "lat_rd",
    "lat_wr",
    "traverse",
    "bw",
)

# Per-grain bandwidth, only present in runs split from older logs.
OLD_BW_TYPES = (
    "bw_rd",
    "bw_wr",
    "bw_rdwr",
    "bw_frd",
    "bw_fwr",
    "bw_frdwr",
)

LAT_RD = re.compile(
    r"^lat_rd grain=(\d+) gpu_ops=(\d+) stride=(\d+) order=(\w+) "
    r"ns=([0-9.]+) steps=(\d+)$"
)
LAT_WR = re.compile(
    r"^lat_wr grain=(\d+) gpu_ops=(\d+) stride=(\d+) order=(\w+) "
    r"raw_ns=([0-9.]+) base_ns=([0-9.]+) ns=([0-9.]+) steps=(\d+)$"
)
TRAVERSE = re.compile(
    r"^traverse grain=(\d+) gpu_ops=(\d+) stride=(\d+) "
    r"total_us=([0-9.]+) ns_per_access=([0-9.]+) steps=(\d+)$"
)
BW_MAX = re.compile(r"^bw op=(\w+) max_MBps=([0-9.]+) threads=(\d+)$")
BW = re.compile(
    r"^bw op=(\w+) grain=(\d+) gpu_ops=(\d+) stride=(\d+) MBps=([0-9.]+)$"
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


def sorted_points(points):
    return sorted(points, key=lambda item: item[0])


def load_series(kind, path):
    series = {}
    for line in data_lines(path):
        if kind == "lat_rd":
            match = LAT_RD.match(line)
            if not match:
                continue
            grain = int(match.group(1))
            order = match.group(4)
            series.setdefault(order, []).append((grain, float(match.group(5))))
        elif kind == "lat_wr":
            match = LAT_WR.match(line)
            if not match:
                continue
            grain = int(match.group(1))
            series.setdefault("raw_ns", []).append((grain, float(match.group(5))))
            series.setdefault("base_ns", []).append((grain, float(match.group(6))))
            series.setdefault("ns", []).append((grain, float(match.group(7))))
        elif kind == "traverse":
            match = TRAVERSE.match(line)
            if not match:
                continue
            grain = int(match.group(1))
            series.setdefault("ns_per_access", []).append(
                (grain, float(match.group(5)))
            )
        else:
            match = BW.match(line)
            if not match:
                continue
            grain = int(match.group(2))
            series.setdefault("MBps", []).append((grain, float(match.group(5))))
    return {name: sorted_points(points) for name, points in series.items()}


def draw_bw(plt, run_name, path, out_path):
    names = {"rd": "Read", "wr": "Write", "rdwr": "Read then write\n(read + write bytes)"}
    rows = [match.groups() for match in map(BW_MAX.match, data_lines(path)) if match]
    if not rows:
        return False
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    bars = ax.bar(
        [names.get(op, op) for op, _, _ in rows],
        [float(mbps) / 1000 for _, mbps, _ in rows],
        width=0.55,
    )
    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.margins(y=0.12)
    ax.set_ylabel("Bandwidth (GB/s)")
    ax.set_title(f"Peak bandwidth  run {run_name}")
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return True


def ylabel_for(kind):
    if kind.startswith("bw_"):
        return "Bandwidth (MB/s)"
    if kind == "traverse":
        return "Latency per access (ns)"
    return "Latency (ns)"


def title_for(kind, run_name):
    names = {
        "lat_rd": "Read latency",
        "lat_wr": "Write latency",
        "traverse": "Traverse latency",
        "bw_rd": "Sparse read bandwidth",
        "bw_wr": "Sparse write bandwidth",
        "bw_rdwr": "Sparse read-write bandwidth",
        "bw_frd": "Full read bandwidth",
        "bw_fwr": "Full write bandwidth",
        "bw_frdwr": "Full read-write bandwidth",
    }
    return f"{names[kind]}  run {run_name}"


def draw_one(plt, kind, run_name, series, out_path):
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    grains = sorted({grain for points in series.values() for grain, _ in points})
    positions = {grain: index for index, grain in enumerate(grains)}
    for name, points in series.items():
        xs = [positions[grain] for grain, _ in points]
        ys = [value for _, value in points]
        ax.plot(xs, ys, marker="o", linewidth=1.6, label=name)
    ax.set_xlabel("Grain (bytes)")
    ax.set_ylabel(ylabel_for(kind))
    ax.set_title(title_for(kind, run_name))
    ax.set_xticks(range(len(grains)))
    ax.set_xticklabels([str(grain) for grain in grains])
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.7)
    if len(series) > 1:
        ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Plot one split run from runtest into runplot"
    )
    parser.add_argument("run", help="run number, for example 001 or 1")
    parser.add_argument("--data", default="runtest", help="split data directory")
    parser.add_argument("--out", default="runplot", help="figure directory")
    args = parser.parse_args()

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is required: python3 -m pip install matplotlib", file=sys.stderr)
        return 1

    run_name = normalize_run(args.run)
    data_root = Path(args.data)
    out_root = Path(args.out)
    drawn = []
    missing = []

    old_bw = [
        kind for kind in OLD_BW_TYPES if (data_root / kind / f"{run_name}.log").exists()
    ]
    for kind in PLOT_TYPES + tuple(old_bw):
        path = data_root / kind / f"{run_name}.log"
        if not path.exists():
            if kind != "bw" or not old_bw:
                missing.append(str(path))
            continue
        if kind == "bw":
            out_path = out_root / kind / f"{run_name}.png"
            if draw_bw(plt, run_name, path, out_path):
                drawn.append(out_path)
            else:
                missing.append(str(path))
            continue
        series = load_series(kind, path)
        if not series:
            missing.append(str(path))
            continue
        out_path = out_root / kind / f"{run_name}.png"
        draw_one(plt, kind, run_name, series, out_path)
        drawn.append(out_path)

    if not drawn:
        print(f"no plottable data for run {run_name}", file=sys.stderr)
        for path in missing:
            print(f"missing {path}", file=sys.stderr)
        return 1

    print(f"run={run_name}")
    for path in drawn:
        print(path)
    for path in missing:
        print(f"skipped {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
