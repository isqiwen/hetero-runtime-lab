#!/usr/bin/env python3
"""Plot Roofline model from `bench_gemm` CSV output.

Usage:
  ./build/cuda-release/benchmarks/bench_gemm
  python3 tools/plot_roofline.py --device SimNPU
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DEVICE_SPECS = {
    "CPU": {"peak_gflops": 800.0, "bw_gbps": 80.0},
    "SimNPU": {"peak_gflops": 16384.0, "bw_gbps": 512.0},
    "CUDA": {"peak_gflops": 22000.0, "bw_gbps": 288.0},
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Roofline chart from bench_gemm CSV")
    parser.add_argument(
        "--csv",
        default=Path("outputs/benchmarks/gemm.csv"),
        type=Path,
        help="Input CSV produced by bench_gemm (default: outputs/benchmarks/gemm.csv)",
    )
    parser.add_argument("--device", default="SimNPU", choices=list(DEVICE_SPECS.keys()))
    parser.add_argument(
        "--out",
        default=None,
        type=Path,
        help="Output PNG path (default: outputs/plots/roofline_<device>.png)",
    )
    args = parser.parse_args()

    out_path = args.out or Path(f"outputs/plots/roofline_{args.device.lower()}.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    with args.csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["device"] == args.device:
                rows.append(row)

    if not rows:
        raise SystemExit(f"No rows found for device={args.device} in {args.csv}")

    spec = DEVICE_SPECS[args.device]
    peak = spec["peak_gflops"]
    bw = spec["bw_gbps"]
    ridge = peak / bw

    ai_grid = np.logspace(-1, 3, 400)
    roof = np.minimum(peak, bw * ai_grid)

    fig, ax = plt.subplots(figsize=(8, 5), dpi=140)
    ax.loglog(ai_grid, roof, color="#1f77b4", linewidth=2.2, label=f"{args.device} Roofline")
    ax.axvline(ridge, color="#888888", linestyle="--", linewidth=1.0, label=f"Ridge={ridge:.1f} FLOPs/B")

    for r in rows:
        ai = float(r["ai_flops_per_byte"])
        perf = float(r["gflops"])
        ax.scatter([ai], [perf], s=60, zorder=5)
        ax.annotate(
            f"{r['case']} ({perf:.0f} GF/s)",
            xy=(ai, perf),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=8,
        )

    ax.set_xlabel("Arithmetic Intensity (FLOPs / Byte)")
    ax.set_ylabel("Performance (GFLOP/s)")
    ax.set_title(f"Roofline Analysis — {args.device} (Peak={peak:.0f} GF/s, BW={bw:.0f} GB/s)")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"Saved Roofline chart -> {out_path}")


if __name__ == "__main__":
    main()
