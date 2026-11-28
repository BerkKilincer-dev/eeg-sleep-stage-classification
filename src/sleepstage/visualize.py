"""Hypnogram (expert vs model) for a test night and example EEG epochs per stage.

    python -m sleepstage.visualize --data-root data --run runs/cnn_gru
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import EPOCH_SEC, SFREQ, STAGE_NAMES, STAGES
from .evaluate import test_nights
from .utils import get_device, load_checkpoint

# Conventional hypnogram order, top to bottom: Wake, REM, N1, N2, N3.
HYPNO_ORDER = [0, 4, 1, 2, 3]
STAGE_COLORS = ["#f2c94c", "#56ccf2", "#2f80ed", "#1b3a8a", "#eb5757"]


def hypnogram(ax, y: np.ndarray, color: str, label: str, lw: float = 1.2) -> None:
    level = np.array([HYPNO_ORDER.index(s) for s in y])
    hours = np.arange(len(y)) * EPOCH_SEC / 3600
    ax.step(hours, level, where="post", color=color, lw=lw, label=label)
    ax.set_yticks(range(5), [STAGES[s] for s in HYPNO_ORDER])
    ax.set_ylim(4.5, -0.5)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--run", default="runs/cnn_gru")
    args = ap.parse_args(argv)

    run = Path(args.run)
    (run / "figures").mkdir(parents=True, exist_ok=True)
    _, ckpt = load_checkpoint(run, get_device())
    metrics = json.loads((run / "metrics.json").read_text())
    preds = np.load(run / "test_predictions.npz")
    nights = {f"SC{n['subject']:02d}_night{n['night']}": n for n in test_nights(args.data_root, ckpt)}

    # Figure 1: hypnogram of the median test night.
    per_night = sorted(metrics["per_night"], key=lambda r: r["accuracy"])
    key = per_night[len(per_night) // 2]["night"]
    y, probs = preds[f"{key}_y"], preds[f"{key}_probs"]
    pred = probs.argmax(1)
    hours = np.arange(len(y)) * EPOCH_SEC / 3600

    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True, gridspec_kw={"height_ratios": [2, 2, 1.3]})
    hypnogram(axes[0], y, "black", "expert")
    axes[0].set_title(f"Expert-scored hypnogram - {key} (unseen test subject)", loc="left")
    hypnogram(axes[1], pred, "tab:blue", "model")
    wrong = pred != y
    axes[1].scatter(hours[wrong], [HYPNO_ORDER.index(s) for s in pred[wrong]], s=6, color="tab:red", zorder=3,
                    label="disagrees with expert")
    acc = (~wrong).mean()
    axes[1].set_title(f"Model hypnogram - {acc:.1%} of 30-s epochs agree with the expert", loc="left")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.005, 1), fontsize=8)
    axes[2].stackplot(hours, probs.T, colors=STAGE_COLORS, labels=STAGES, step="post")
    axes[2].set(ylabel="P(stage)", xlabel="hours since recording window start", ylim=(0, 1))
    axes[2].legend(loc="upper left", bbox_to_anchor=(1.005, 1), fontsize=8)
    axes[2].set_title("Model confidence per stage", loc="left")
    fig.tight_layout()
    fig.savefig(run / "figures" / "hypnogram.png", dpi=150)
    plt.close(fig)

    # Figure 2: one confidently and correctly classified 30-s EEG epoch per stage.
    night = nights[key]
    t = np.arange(night["X"].shape[1]) / SFREQ
    fig, axes = plt.subplots(5, 2, figsize=(14, 11), gridspec_kw={"width_ratios": [5, 1]})
    for k, stage in enumerate(STAGES):
        ax_sig, ax_bar = axes[k]
        ok = np.where((y == k) & (pred == k))[0]
        if len(ok) == 0:
            ax_sig.text(0.5, 0.5, f"no correct {stage} epoch in this night", ha="center", transform=ax_sig.transAxes)
            ax_sig.axis("off")
            ax_bar.axis("off")
            continue
        i = ok[np.argmax(probs[ok, k])]
        ax_sig.plot(t, night["X"][i], color="black", lw=0.6)
        ax_sig.set_title(f"{stage} - {STAGE_NAMES[stage]}   (epoch {i}, {i * EPOCH_SEC / 3600:.1f} h)", loc="left",
                         fontsize=10, color=STAGE_COLORS[k] if k else "goldenrod", fontweight="bold")
        ax_sig.set_ylabel("EEG Fpz-Cz (z)")
        ax_sig.set_xlim(0, t[-1])
        ax_bar.barh(STAGES, probs[i], color=STAGE_COLORS)
        ax_bar.set_xlim(0, 1)
        ax_bar.invert_yaxis()
        ax_bar.tick_params(labelsize=8)
    axes[-1, 0].set_xlabel("time (s)")
    axes[-1, 1].set_xlabel("predicted probability")
    fig.suptitle("Example 30-second EEG epochs the model classified correctly", y=1.0)
    fig.tight_layout()
    fig.savefig(run / "figures" / "epoch_examples.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figures to {run / 'figures'}")


if __name__ == "__main__":
    main()
