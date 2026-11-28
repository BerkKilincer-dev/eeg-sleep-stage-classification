"""Seeding, whole-night inference, checkpoint loading."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

from .model import SleepStager


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def predict_night(model: torch.nn.Module, X: np.ndarray, device: torch.device, chunk: int = 400) -> np.ndarray:
    """Stage probabilities (n_epochs, 5) for a whole night, processed in overlapping chunks."""
    model.eval()
    n = len(X)
    probs = np.zeros((n, 5), np.float32)
    counts = np.zeros(n, np.float32)
    step = chunk // 2
    starts = list(range(0, max(n - chunk, 0) + 1, step))
    if starts[-1] + chunk < n:
        starts.append(n - chunk)
    for s in starts:
        x = torch.from_numpy(X[s : s + chunk])[None].to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            p = torch.softmax(model(x).float(), dim=-1)[0].cpu().numpy()
        probs[s : s + len(p)] += p
        counts[s : s + len(p)] += 1
    return probs / counts[:, None]


def load_checkpoint(run_dir: str | Path, device: torch.device):
    ckpt = torch.load(Path(run_dir) / "best.pt", map_location=device, weights_only=False)
    model = SleepStager().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt
