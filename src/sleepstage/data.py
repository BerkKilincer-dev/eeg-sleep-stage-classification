"""Sleep-EDF (Sleep Cassette) download, 30-second epoching, subject-level split, sequence dataset."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

STAGES = ["W", "N1", "N2", "N3", "REM"]
STAGE_NAMES = {"W": "Wake", "N1": "Light sleep N1", "N2": "Light sleep N2", "N3": "Deep sleep N3", "REM": "REM sleep"}
# AASM merges the old R&K stages 3 and 4 into N3. Movement and unscored epochs are dropped.
ANNOTATION_TO_STAGE = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,
    "Sleep stage R": 4,
}
CHANNEL = "EEG Fpz-Cz"
SFREQ = 100
EPOCH_SEC = 30
EPOCH_LEN = SFREQ * EPOCH_SEC
SLEEP_EDF_20 = list(range(20))  # subjects 0-19 (SC4001-SC4192); subject 13 has only one night


def night_id(psg_path: str | Path) -> tuple[int, int]:
    """SC4ssNE0-PSG.edf -> (subject ss, night N)."""
    name = Path(psg_path).name
    return int(name[3:5]), int(name[5])


def download(root: str | Path = "data", subjects=SLEEP_EDF_20) -> list[tuple[str, str]]:
    from mne.datasets.sleep_physionet.age import fetch_data

    Path(root).mkdir(parents=True, exist_ok=True)
    return [tuple(f) for f in fetch_data(subjects=list(subjects), recording=[1, 2], path=str(root),
                                         on_missing="warn", verbose="error")]


def load_night(psg: str | Path, hypnogram: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (X, y): X is (n_epochs, 3000) z-scored Fpz-Cz EEG, y the stage index per epoch.

    Following common practice, the long wake periods are trimmed to 30 minutes before and after sleep.
    """
    import mne

    raw = mne.io.read_raw_edf(psg, stim_channel="Event marker", infer_types=False, preload=True, verbose="error")
    raw.pick([CHANNEL])
    ann = mne.read_annotations(hypnogram)
    ann.crop(ann[1]["onset"] - 30 * 60, ann[-2]["onset"] + 30 * 60, verbose="error")
    raw.set_annotations(ann, emit_warning=False)
    event_id = {k: v + 1 for k, v in ANNOTATION_TO_STAGE.items()}  # mne event ids must be > 0
    events, _ = mne.events_from_annotations(raw, event_id=event_id, chunk_duration=float(EPOCH_SEC), verbose="error")

    signal = raw.get_data()[0] * 1e6  # volts -> microvolts
    starts = events[:, 0] - raw.first_samp
    keep = starts + EPOCH_LEN <= len(signal)
    starts, labels = starts[keep], events[keep, 2] - 1
    X = np.stack([signal[s : s + EPOCH_LEN] for s in starts]).astype(np.float32)
    X = (X - X.mean()) / (X.std() + 1e-6)
    return X, labels.astype(np.int64)


def prepare(root: str | Path = "data", subjects=SLEEP_EDF_20) -> list[dict]:
    """Download (if needed) and epoch every night; cached as .npz files."""
    cache = Path(root) / "processed"
    cache.mkdir(parents=True, exist_ok=True)
    nights = []
    for psg, hyp in download(root, subjects):
        subject, night = night_id(psg)
        f = cache / f"SC{subject:02d}_night{night}.npz"
        if f.exists():
            d = np.load(f)
            X, y = d["X"], d["y"]
        else:
            X, y = load_night(psg, hyp)
            np.savez(f, X=X, y=y)
        nights.append({"subject": subject, "night": night, "X": X, "y": y})
    return nights


def split_subjects(nights: list[dict], n_val: int = 2, n_test: int = 4, seed: int = 42) -> dict:
    """Subject-level split: both nights of a person always stay together."""
    subjects = np.array(sorted({n["subject"] for n in nights}))
    np.random.default_rng(seed).shuffle(subjects)
    groups = {"test": set(subjects[:n_test]), "val": set(subjects[n_test : n_test + n_val]),
              "train": set(subjects[n_test + n_val :])}
    return {k: [n for n in nights if n["subject"] in v] for k, v in groups.items()}


class SequenceDataset(Dataset):
    """Windows of ``seq_len`` consecutive 30-s epochs, so the model can use sleep-stage context."""

    def __init__(self, nights: list[dict], seq_len: int = 20, stride: int | None = None, augment: bool = False):
        self.nights = nights
        self.seq_len = seq_len
        self.augment = augment
        stride = stride or seq_len // 2
        self.index = [
            (n, s) for n, night in enumerate(nights) for s in range(0, len(night["y"]) - seq_len + 1, stride)
        ]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i):
        n, s = self.index[i]
        x = torch.from_numpy(self.nights[n]["X"][s : s + self.seq_len])
        y = torch.from_numpy(self.nights[n]["y"][s : s + self.seq_len])
        if self.augment:
            x = x * torch.empty(1).uniform_(0.9, 1.1) + 0.05 * torch.randn_like(x)
        return x, y


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Download Sleep-EDF-20 from PhysioNet and epoch it.")
    p.add_argument("--root", default="data")
    args = p.parse_args()
    nights = prepare(args.root)
    y = np.concatenate([n["y"] for n in nights])
    print(f"{len(nights)} nights from {len({n['subject'] for n in nights})} subjects, {len(y)} epochs")
    for k, stage in enumerate(STAGES):
        print(f"  {stage:4s} {np.mean(y == k):6.1%}")
