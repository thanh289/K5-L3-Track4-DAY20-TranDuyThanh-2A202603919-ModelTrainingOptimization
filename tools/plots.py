"""Look at training runs side by side, and get a first diagnosis.

    python tools/plots.py runs/base_s0                       # one run: curves + diagnosis
    python tools/plots.py runs/base_s0 runs/wsd_s0 runs/lpft_s0 --out docs/compare.png
    python tools/plots.py runs/base_s0 runs/base_s1 runs/auto_s0 runs/auto_s1 --bars   # needs eval_val.json

Curves panel: train box loss, val box loss, val mAP50-95, learning rate (lr/pg0) per epoch, from the
results.csv that Ultralytics writes. The diagnosis is a hint from simple rules, not a verdict: open the
curves and decide yourself.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from common import read_json

COLS = {"train box loss": "train/box_loss", "val box loss": "val/box_loss",
        "val mAP50-95": "metrics/mAP50-95(B)", "learning rate (lr/pg0)": "lr/pg0"}
SEG_COLS = {"train seg loss": "train/seg_loss", "val seg loss": "val/seg_loss",
            "val Mask mAP50-95": "metrics/mAP50-95(M)", "learning rate (lr/pg0)": "lr/pg0"}
PALETTE = ["#2b6cb0", "#c05621", "#2f855a", "#6b46c1", "#b83280", "#718096", "#d69e2e"]


def read_csv(run: Path) -> dict[str, list[float]]:
    f = run / "results.csv"
    with open(f) as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for k in rows[0]:
        try:
            out[k.strip()] = [float(r[k]) for r in rows]
        except ValueError:
            pass
    return out


def diagnose(r: dict[str, list[float]]) -> str:
    is_seg = "metrics/mAP50-95(M)" in r
    tl = r.get("train/seg_loss" if is_seg else "train/box_loss")
    vl = r.get("val/seg_loss" if is_seg else "val/box_loss")
    m = r.get("metrics/mAP50-95(M)" if is_seg else "metrics/mAP50-95(B)")
    if not (tl and vl and m) or len(m) < 4:
        return "too few epochs to say"
    n = len(m)
    tail = max(2, n // 4)
    best = max(range(n), key=lambda i: m[i])
    msgs = []
    if vl[-1] > min(vl) * 1.05 and tl[-1] < tl[-tail]:
        msgs.append("val loss rising while train loss falls: overfitting?")
    if best >= n - 2:
        gain = m[-1] - m[-tail]
        msgs.append(f"best mAP in the last 2 epochs (+{gain:.3f} over the last {tail}): "
                    + ("still climbing, more epochs should pay" if gain > 0.01 else "slowing down, more epochs may still pay a little"))
    if max(m) < 0.05:
        msgs.append("mAP near 0: check labels/classes and LR first (underfit or broken pipeline)")
    if not msgs:
        msgs.append(f"best epoch {best + 1}/{n}, curves flat at the end: looks converged for this setup")
    return "; ".join(msgs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", help="png path (default: <first run>/n20_curves.png)")
    ap.add_argument("--bars", action="store_true", help="val mAP50-95 bars per run from eval_val.json")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = [Path(r) for r in a.runs]
    out = Path(a.out) if a.out else runs[0] / ("n20_bars.png" if a.bars else "n20_curves.png")
    out.parent.mkdir(parents=True, exist_ok=True)

    if a.bars:
        names, vals = [], []
        is_seg = False
        for r in runs:
            e = read_json(r / "eval_val.json")
            names.append(r.name)
            vals.append(e["map50_95"])
            if e.get("task") == "segment":
                is_seg = True
        fig, ax = plt.subplots(figsize=(max(5, 1.1 * len(runs) + 2), 3.8), dpi=150)
        x = range(len(runs))
        ax.bar(list(x), vals, 0.6, color="#2b6cb0")
        for i in x:
            ax.text(i, vals[i] + 0.005, f"{vals[i]:.3f}", ha="center", fontsize=8)
        ax.set_xticks(list(x), names, rotation=20, fontsize=8)
        ax.set_ylabel("val Mask mAP50-95" if is_seg else "val mAP50-95")
        ax.set_ylim(0, max(vals) * 1.22)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(out)
        print("plot:", out)
        return

    fig, axs = plt.subplots(2, 2, figsize=(10, 6.2), dpi=150)
    for j, r in enumerate(runs):
        d = read_csv(r)
        cols = SEG_COLS if "metrics/mAP50-95(M)" in d else COLS
        ep = d.get("epoch", list(range(1, len(next(iter(d.values()))) + 1)))
        for ax, (title, col) in zip(axs.flat, cols.items()):
            if col in d:
                ax.plot(ep, d[col], color=PALETTE[j % len(PALETTE)], lw=1.8, label=r.name)
                ax.set_title(title, fontsize=9)
                ax.grid(alpha=0.25)
        print(f"{r.name}: {diagnose(d)}")
    axs[0, 0].legend(fontsize=7)
    for ax in axs[1]:
        ax.set_xlabel("epoch", fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    print("plot:", out)


if __name__ == "__main__":
    main()
