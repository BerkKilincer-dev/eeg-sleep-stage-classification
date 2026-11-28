import numpy as np
import torch

from sleepstage.data import EPOCH_LEN, SequenceDataset, night_id, split_subjects
from sleepstage.model import SleepStager
from sleepstage.utils import predict_night


def fake_night(subject, night, n=60):
    rng = np.random.default_rng(subject * 10 + night)
    return {"subject": subject, "night": night, "X": rng.normal(size=(n, EPOCH_LEN)).astype(np.float32),
            "y": rng.integers(0, 5, n)}


def test_night_id_parsing():
    assert night_id("data/SC4012E0-PSG.edf") == (1, 2)
    assert night_id("SC4191E0-PSG.edf") == (19, 1)


def test_model_shapes():
    out = SleepStager()(torch.randn(2, 7, EPOCH_LEN))
    assert out.shape == (2, 7, 5)


def test_sequence_dataset_windows():
    ds = SequenceDataset([fake_night(0, 1, n=50)], seq_len=20, stride=10)
    assert len(ds) == 4
    x, y = ds[0]
    assert x.shape == (20, EPOCH_LEN) and y.shape == (20,)


def test_subject_split_keeps_nights_together():
    nights = [fake_night(s, n) for s in range(10) for n in (1, 2)]
    s = split_subjects(nights, n_val=2, n_test=2)
    subj = {k: {n["subject"] for n in v} for k, v in s.items()}
    assert not (subj["train"] & subj["test"]) and not (subj["train"] & subj["val"])
    assert len(s["test"]) == 4


def test_predict_night_covers_every_epoch():
    model = SleepStager().eval()
    probs = predict_night(model, fake_night(0, 1, n=130)["X"], torch.device("cpu"), chunk=50)
    assert probs.shape == (130, 5)
    assert np.allclose(probs.sum(1), 1, atol=1e-4)
