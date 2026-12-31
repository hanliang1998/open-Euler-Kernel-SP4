#!/usr/bin/env python3
"""Draw the figures for a split run number.

Read and write latency share one figure. Write latency is the time of a chase
step with a store and a membar, minus the read latency of the same grain.
Older logs recorded raw_ns and base_ns only, so for those the read latency is
taken from the lat_rd rows of the same run.
"""

import argparse
import re
import sys
from pathlib import Path

PLOT_TYPES = (
    "traverse",
    "bw",
    "scatter",
    "page_lat",
    "page_bw",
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
    r"^lat_rd grain=(\d+) (?:threads=\d+ )?gpu_ops=(\d+) stride=(\d+) order=(\w+) "
    r"ns=([0-9.]+) steps=(\d+)$"
)
LAT_WR = re.compile(
    r"^lat_wr grain=(\d+) (?:threads=\d+ )?gpu_ops=(\d+) stride=(\d+) order=(\w+) "
    r"raw_ns=([0-9.]+) (rd_ns|base_ns)=[0-9.]+ ns=(-?[0-9.]+) steps=(\d+)$"
)
TRAVERSE = re.compile(
    r"^traverse grain=(\d+) (?:threads=\d+ )?gpu_ops=(\d+) stride=(\d+) "
    r"total_us=([0-9.]+) ns_per_access=([0-9.]+) steps=(\d+)$"
)
BW_MAX = re.compile(r"^bw op=(\w+) max_MBps=([0-9.]+) threads=(\d+)$")
SCATTER = re.compile(
    r"^scatter op=(\w+) record=\d+ slot=\d+ records=\d+ warps=(\d+) "
    r"MBps=([0-9.]+) ns_per_record=([0-9.]+) bad_bytes=\d+$"
)
PAGE_LAT = re.compile(
    r"^page_lat (?:grain=(\d+) )?method=(\w+) order=(\w+) ns=([0-9.]+) steps=\d+ warps=(\d+)$"
)
PAGE_BW = re.compile(
    r"^page_bw (?:grain=(\d+) )?(?:op=(\w+) )?method=(\w+) warps=\d+ (?:page_warps=\d+ )?(?:rounds=\d+ )?pages=\d+ "
    r"MBps=([0-9.]+) line_MBps=([0-9.]+)$"
)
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
        if kind == "traverse":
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


def read_latency(rows):
    """Return {order: {grain: ns}}."""
    result = {}
    for match in filter(None, map(LAT_RD.match, rows)):
        result.setdefault(match.group(4), {})[int(match.group(1))] = float(match.group(5))
    return result


def write_latency(rows, reads):
    """Return {order: {grain: ns}}, with ns = raw_ns - read latency."""
    result = {}
    for match in filter(None, map(LAT_WR.match, rows)):
        grain, order = int(match.group(1)), match.group(4)
        if match.group(6) == "rd_ns":
            value = float(match.group(7))
        elif grain in reads.get(order, {}):
            value = float(match.group(5)) - reads[order][grain]
        else:
            print(f"no {order} read latency for grain {grain}, write point left out")
            continue
        result.setdefault(order, {})[grain] = value
    return result


def pick_order(by_order, wanted):
    if wanted in by_order or not by_order:
        return wanted
    return next(iter(by_order))


def load_latency(data_root, run_name, wanted):
    def rows(kind):
        path = data_root / kind / f"{run_name}.log"
        return data_lines(path) if path.exists() else []

    # The unsplit log still has any rows that were deleted from lat_rd.
    reads = read_latency(rows("raw"))
    for order, points in read_latency(rows("lat_rd")).items():
        reads.setdefault(order, {}).update(points)
    writes = write_latency(rows("lat_wr"), reads)

    series = {}
    for name, by_order in (("Read", reads), ("Write", writes)):
        order = pick_order(by_order, wanted)
        if order in by_order:
            series[f"{name} ({order})"] = sorted(by_order[order].items())
    return series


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


def draw_scatter(plt, run_name, path, out_path):
    """Bandwidth and time per record against the number of warps, H2D and D2H."""
    names = {"h2d": "Remote -> GPU (h2d)", "d2h": "GPU -> remote (d2h)"}
    bandwidth, per_record = {}, {}
    for match in filter(None, map(SCATTER.match, data_lines(path))):
        op, warps = names.get(match.group(1), match.group(1)), int(match.group(2))
        bandwidth.setdefault(op, []).append((warps, float(match.group(3)) / 1000))
        per_record.setdefault(op, []).append((warps, float(match.group(4))))
    if not bandwidth:
        return False
    warps = sorted({w for points in bandwidth.values() for w, _ in points})
    positions = {w: index for index, w in enumerate(warps)}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    panels = (
        (axes[0], bandwidth, "Bandwidth (GB/s, payload)", False),
        (axes[1], per_record, "Time per record (ns, log scale)", True),
    )
    for ax, series, ylabel, log in panels:
        series = {name: sorted(points) for name, points in series.items()}
        for name, points in series.items():
            ax.plot([positions[w] for w, _ in points], [v for _, v in points],
                    marker="o", linewidth=1.6, label=name)
        if log:
            ax.set_yscale("log")
        label_points(ax, series, positions)
        ax.margins(x=0.05, y=0.12)
        ax.set_xticks(range(len(warps)))
        ax.set_xticklabels([str(w) for w in warps])
        ax.set_xlabel("Warps copying at the same time (one record per warp)")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.7)
        ax.legend(loc="best")
    fig.suptitle(f"Scatter copy of random 656B records  run {run_name}")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return True


def page_series(path, order, value_index, grain_index, method_index, order_index=None):
    series = {}
    grains = set()
    for match in filter(None, map(
            PAGE_LAT.match if order_index is not None else PAGE_BW.match, data_lines(path))):
        if order_index is not None and match.group(order_index) != order:
            continue
        grain = int(match.group(grain_index) or 656)
        method = match.group(method_index)
        if order_index is None:
            op = match.group(2) or "rd"
            method = f"{method} {op}"
        grains.add(grain)
        series.setdefault(method, []).append((grain, float(match.group(value_index))))
    return series, sorted(grains)


def draw_page_curve(plt, run_name, path, out_path, order, latency):
    if latency:
        series, grains = page_series(path, order, 4, 1, 2, 3)
        ylabel = "Latency per page (ns)"
        title = f"4K page chase ({order})  run {run_name}"
    else:
        series, grains = page_series(path, None, 4, 1, 3)
        ylabel = "Bandwidth (GB/s, payload)"
        title = f"4K page bandwidth, 6912 warps  run {run_name}"
        series = {name: [(g, v / 1000) for g, v in points] for name, points in series.items()}
    if not series:
        return False
    names = {
        "w1": "One warp",
        "w2": "One warp per 512B",
        "w1 rd": "Read, one warp",
        "w2 rd": "Read, one warp per 512B",
        "w1 wr": "Write, one warp",
        "w2 wr": "Write, one warp per 512B",
    }
    fig, ax = plt.subplots(figsize=(11, 5.6))
    positions = {grain: index for index, grain in enumerate(grains)}
    plotted = {}
    for method, points in series.items():
        points = sorted(points)
        plotted[names.get(method, method)] = points
        ax.plot([positions[g] for g, _ in points], [v for _, v in points],
                marker="o", linewidth=1.6, label=names.get(method, method))
    if latency:
        ax.set_yscale("log")
    label_points(ax, plotted, positions)
    ax.margins(x=0.05, y=0.12)
    ax.set_xticks(range(len(grains)))
    ax.set_xticklabels([str(g) for g in grains])
    ax.set_xlabel("Bytes read at the start of each 4K page")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.7)
    if len(plotted) > 1:
        ax.legend(loc="best")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return True


def draw_page_lat(plt, run_name, path, out_path, order):
    return draw_page_curve(plt, run_name, path, out_path, order, True)


def draw_page_bw(plt, run_name, path, out_path):
    return draw_page_curve(plt, run_name, path, out_path, None, False)


def ylabel_for(kind):
    if kind.startswith("bw_"):
        return "Bandwidth (MB/s)"
    if kind == "traverse":
        return "Latency per access (ns)"
    return "Latency (ns, log scale)"


def title_for(kind, run_name):
    names = {
        "latency": "Read and write latency",
        "traverse": "Traverse latency",
        "bw_rd": "Sparse read bandwidth",
        "bw_wr": "Sparse write bandwidth",
        "bw_rdwr": "Sparse read-write bandwidth",
        "bw_frd": "Full read bandwidth",
        "bw_fwr": "Full write bandwidth",
        "bw_frdwr": "Full read-write bandwidth",
    }
    return f"{names[kind]}  run {run_name}"


def label_points(ax, series, positions):
    """Print each value, above the highest curve at that grain and below the others."""
    from matplotlib.patheffects import withStroke

    # A white outline keeps the digits readable where a curve runs through them.
    outline = [withStroke(linewidth=3, foreground="white")]
    highest = {}
    for points in series.values():
        for grain, value in points:
            highest[grain] = max(value, highest.get(grain, value))
    for line, points in zip(ax.get_lines(), series.values()):
        for grain, value in points:
            above = value == highest[grain]
            ax.annotate(
                f"{value:.1f}",
                (positions[grain], value),
                xytext=(0, 7 if above else -7),
                textcoords="offset points",
                ha="center",
                va="bottom" if above else "top",
                fontsize=8,
                color=line.get_color(),
                path_effects=outline,
            )


def draw_one(plt, kind, run_name, series, out_path):
    fig, ax = plt.subplots(figsize=(11, 5.6))
    grains = sorted({grain for points in series.values() for grain, _ in points})
    positions = {grain: index for index, grain in enumerate(grains)}
    for name, points in series.items():
        xs = [positions[grain] for grain, _ in points]
        ys = [value for _, value in points]
        ax.plot(xs, ys, marker="o", linewidth=1.6, label=name)
    if kind == "latency":
        ax.set_yscale("log")
    label_points(ax, series, positions)
    ax.margins(x=0.05, y=0.1)
    ax.set_xlabel("Grain (bytes)")
    ax.set_ylabel(ylabel_for(kind))
    ax.set_title(title_for(kind, run_name))
    ax.set_xticks(range(len(grains)))
    ax.set_xticklabels([str(grain) for grain in grains])
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.7)
    if len(series) > 1:
        ax.legend(loc="upper left")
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
    parser.add_argument(
        "--order",
        choices=("seq", "random"),
        default="random",
        help="access order to draw in the latency figure, default: random",
    )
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

    latency = load_latency(data_root, run_name, args.order)
    if latency:
        out_path = out_root / "latency" / f"{run_name}.png"
        draw_one(plt, "latency", run_name, latency, out_path)
        drawn.append(out_path)
    else:
        missing.append(str(data_root / "lat_rd" / f"{run_name}.log"))

    old_bw = [
        kind for kind in OLD_BW_TYPES if (data_root / kind / f"{run_name}.log").exists()
    ]
    for kind in PLOT_TYPES + tuple(old_bw):
        path = data_root / kind / f"{run_name}.log"
        if not path.exists():
            if kind != "bw" or not old_bw:
                missing.append(str(path))
            continue
        if kind in ("bw", "scatter", "page_lat", "page_bw"):
            out_path = out_root / kind / f"{run_name}.png"
            if kind == "bw":
                drawn_ok = draw_bw(plt, run_name, path, out_path)
            elif kind == "scatter":
                drawn_ok = draw_scatter(plt, run_name, path, out_path)
            elif kind == "page_lat":
                drawn_ok = draw_page_lat(plt, run_name, path, out_path, args.order)
            else:
                drawn_ok = draw_page_bw(plt, run_name, path, out_path)
            if drawn_ok:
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
