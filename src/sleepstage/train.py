"""Train the CNN + BiGRU sleep stager on Sleep-EDF-20.

    python -m sleepstage.train --data-root data --out runs/cnn_gru
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from .data import SLEEP_EDF_20, STAGES, SequenceDataset, prepare, split_subjects
from .model import SleepStager
from .utils import get_device, predict_night, set_seed


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data")
    p.add_argument("--out", default="runs/cnn_gru")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seq-len", type=int, default=20, help="consecutive 30-s epochs per training sequence")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--subjects", type=int, default=len(SLEEP_EDF_20), help="debug: use the first N subjects")
    return p.parse_args(argv)


def evaluate_nights(model, nights, device) -> tuple[float, float]:
    y_true, y_pred = [], []
    for n in nights:
        y_pred.append(predict_night(model, n["X"], device).argmax(1))
        y_true.append(n["y"])
    y_true, y_pred = np.concatenate(y_true), np.concatenate(y_pred)
    return float((y_true == y_pred).mean()), float(f1_score(y_true, y_pred, average="macro", labels=range(5)))


def main(argv=None) -> None:
    args = parse_args(argv)
    set_seed(args.seed)
    device = get_device()
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name()})" if device.type == "cuda" else ""))

    nights = prepare(args.data_root, SLEEP_EDF_20[: args.subjects])
    n_test, n_val = (4, 2) if args.subjects >= 10 else (1, 1)
    s = split_subjects(nights, n_val=n_val, n_test=n_test, seed=args.seed)
    for k, v in s.items():
        print(f"{k:5s}: subjects {sorted({n['subject'] for n in v})}, {sum(len(n['y']) for n in v)} epochs")

    y_train = np.concatenate([n["y"] for n in s["train"]])
    freq = np.bincount(y_train, minlength=5) / len(y_train)
    class_weights = torch.tensor((1 / np.sqrt(freq + 1e-6)) / (1 / np.sqrt(freq + 1e-6)).mean(), dtype=torch.float32)
    print("class weights:", dict(zip(STAGES, class_weights.numpy().round(2))))

    train_loader = DataLoader(
        SequenceDataset(s["train"], args.seq_len, augment=True), batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
    )
    model = SleepStager().to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(train_loader), pct_start=0.2)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights.to(device))

    history, best = [], -1.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            loss = loss_fn(logits.float().reshape(-1, 5), y.reshape(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
        train_loss = running / len(train_loader)
        val_acc, val_f1 = evaluate_nights(model, s["val"], device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_acc": val_acc, "val_macro_f1": val_f1})

        flag = ""
        if epoch == 1 or val_f1 > best:
            best, flag = val_f1, "  *best*"
            torch.save({"model_state": model.state_dict(), "epoch": epoch, "val_macro_f1": val_f1, "args": vars(args)},
                       out / "best.pt")
        print(f"epoch {epoch:3d}/{args.epochs} | loss {train_loss:.4f} | val acc {val_acc:.4f} "
              f"| val macro F1 {val_f1:.4f} | {time.time() - t0:.0f}s{flag}", flush=True)

    (out / "history.json").write_text(json.dumps(history, indent=2))
    ep = [h["epoch"] for h in history]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(ep, [h["train_loss"] for h in history])
    a1.set(xlabel="epoch", ylabel="weighted cross-entropy", title="Training loss")
    a2.plot(ep, [h["val_acc"] for h in history], label="accuracy")
    a2.plot(ep, [h["val_macro_f1"] for h in history], label="macro F1")
    a2.set(xlabel="epoch", title="Validation (held-out subjects)")
    a2.legend()
    for a in (a1, a2):
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "figures" / "training_curves.png", dpi=150)
    plt.close(fig)
    print(f"Best validation macro F1: {best:.4f}  ->  {out / 'best.pt'}")


if __name__ == "__main__":
    main()
