"""Evaluate on the held-out test subjects (whole nights).

    python -m sleepstage.evaluate --data-root data --run runs/cnn_gru
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score, precision_recall_fscore_support

from .data import SLEEP_EDF_20, STAGE_NAMES, STAGES, prepare, split_subjects
from .utils import get_device, load_checkpoint, predict_night


def test_nights(data_root: str, ckpt: dict) -> list[dict]:
    a = ckpt["args"]
    nights = prepare(data_root, SLEEP_EDF_20[: a["subjects"]])
    n_test, n_val = (4, 2) if a["subjects"] >= 10 else (1, 1)
    return split_subjects(nights, n_val=n_val, n_test=n_test, seed=a["seed"])["test"]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data")
    p.add_argument("--run", default="runs/cnn_gru")
    args = p.parse_args(argv)

    device = get_device()
    run = Path(args.run)
    (run / "figures").mkdir(parents=True, exist_ok=True)
    model, ckpt = load_checkpoint(run, device)
    nights = test_nights(args.data_root, ckpt)

    per_night, y_true, y_pred, saved = [], [], [], {}
    for n in nights:
        probs = predict_night(model, n["X"], device)
        pred = probs.argmax(1)
        key = f"SC{n['subject']:02d}_night{n['night']}"
        saved[f"{key}_probs"], saved[f"{key}_y"] = probs, n["y"]
        per_night.append({"night": key, "epochs": int(len(pred)), "accuracy": float((pred == n["y"]).mean()),
                          "macro_f1": float(f1_score(n["y"], pred, average="macro", labels=range(5)))})
        y_true.append(n["y"])
        y_pred.append(pred)
    np.savez(run / "test_predictions.npz", **saved)
    y_true, y_pred = np.concatenate(y_true), np.concatenate(y_pred)

    prec, rec, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=range(5), zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=range(5))
    metrics = {
        "checkpoint_epoch": ckpt["epoch"],
        "test_subjects": sorted({n["subject"] for n in nights}),
        "n_test_epochs": int(len(y_true)),
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(f1.mean()),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "per_stage": {s: {"precision": float(prec[k]), "recall": float(rec[k]), "f1": float(f1[k]),
                          "support": int(support[k])} for k, s in enumerate(STAGES)},
        "per_night": per_night,
    }
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2))

    cmn = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
    fig, ax = plt.subplots(figsize=(6, 5.2))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{cmn[i, j]:.0%}\n({v})", ha="center", va="center", fontsize=8,
                color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xticks(range(5), STAGES)
    ax.set_yticks(range(5), STAGES)
    ax.set(xlabel="predicted stage", ylabel="expert-scored stage",
           title=f"Test subjects - acc {metrics['accuracy']:.3f}, kappa {metrics['cohen_kappa']:.3f}")
    fig.tight_layout()
    fig.savefig(run / "figures" / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    print(f"Test subjects {metrics['test_subjects']}: {metrics['n_test_epochs']} epochs\n")
    print(f"Accuracy {metrics['accuracy']:.3f} | macro F1 {metrics['macro_f1']:.3f} | Cohen's kappa {metrics['cohen_kappa']:.3f}\n")
    print("| Stage | Precision | Recall | F1 | Epochs |\n|---|---:|---:|---:|---:|")
    for s, m in metrics["per_stage"].items():
        print(f"| {s} - {STAGE_NAMES[s]} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['support']} |")


if __name__ == "__main__":
    main()
