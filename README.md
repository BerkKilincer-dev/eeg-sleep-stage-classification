# Sleep Stage Classification from EEG (Sleep-EDF)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BerkKilincer-dev/eeg-sleep-stage-classification/blob/main/notebooks/sleep_staging_colab.ipynb)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)

Reading overnight brain waves and telling **wake, light sleep (N1, N2), deep sleep (N3) and REM** apart, 30 seconds at a time, from a single EEG channel. The model is a two-branch CNN, which reads each 30-second epoch, followed by a bidirectional GRU, which reads the night as a sequence. It is evaluated on people it has never seen.

## Task

Sleep technicians score polysomnography recordings by hand: every 30-second window gets one of five stages under the AASM rules. Scoring one night takes about two hours.

This project uses the **Sleep-EDF-20** benchmark: the first 20 subjects (39 nights) of the Sleep Cassette study in [Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/1.0.0/), with the Fpz-Cz EEG channel at 100 Hz. Old R&K stages 3 and 4 are merged into N3. Long wake periods are trimmed to 30 minutes before and after sleep, as is standard for this benchmark.

## Approach

- **Split by subject:** 14 train / 2 validation / 4 test subjects. Both nights of a person stay in the same split.
- **Epoch encoder:** two parallel CNN branches in the style of DeepSleepNet. Small filters (0.5 s) capture waveform shapes such as spindles and K-complexes. Large filters (4 s) capture frequency content such as delta and alpha rhythms.
- **Sequence model:** a bidirectional GRU over 20 consecutive epochs (10 minutes). Sleep stages follow each other in predictable patterns, and human scorers also look at neighboring epochs.
- **Training:** cross-entropy with inverse-sqrt-frequency class weights (N1 is rare and hard), AdamW, one-cycle LR, gradient clipping, amplitude and noise augmentation. 1.5M parameters.
- **Inference:** whole nights are processed in overlapping chunks and the probabilities averaged.
- **Metrics:** accuracy, macro F1, Cohen's kappa, and per-stage precision, recall and F1.

## Results

_Results will be added after the training run._ The run produces:

- `hypnogram.png` - expert-scored vs model hypnogram for a full test night, with disagreements marked and the model's stage probabilities over time
- `epoch_examples.png` - a correctly classified 30-s EEG epoch for each stage with predicted probabilities
- `confusion_matrix.png`, `training_curves.png`

## Run it

**Colab (recommended):** click the badge above, select a GPU runtime and run all cells.

**Locally:**

```bash
git clone https://github.com/BerkKilincer-dev/eeg-sleep-stage-classification.git
cd eeg-sleep-stage-classification
pip install -e ".[dev]"

python -m sleepstage.data --root data             # download 39 nights from PhysioNet and epoch them
python -m sleepstage.train --data-root data       # train, saves runs/cnn_gru/best.pt
python -m sleepstage.evaluate --data-root data    # test metrics
python -m sleepstage.visualize --data-root data   # hypnogram and example epochs
pytest
```

## Project structure

```
src/sleepstage/
  data.py       PhysioNet download (via MNE), 30-s epoching, subject split, sequence dataset
  model.py      two-branch CNN epoch encoder + BiGRU
  train.py      training loop
  evaluate.py   test metrics, confusion matrix
  visualize.py  hypnogram and example epochs
  utils.py      whole-night inference, checkpoint loading
notebooks/      Colab notebook running the full pipeline
tests/          unit tests
```

## Data and citation

Sleep-EDF Expanded is published on PhysioNet under the [Open Data Commons Attribution License v1.0](https://physionet.org/content/sleep-edfx/view-license/1.0.0/). It is downloaded at runtime and not stored in this repository.

> Kemp, B., Zwinderman, A.H., Tuk, B., Kamphuisen, H.A.C., Oberye, J.J.L. (2000). Analysis of a sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG. *IEEE Transactions on Biomedical Engineering*, 47(9), 1185-1194.
>
> Goldberger, A. et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation*, 101(23), e215-e220.

## Disclaimer

This is a research and portfolio project. It is not a medical device and must not be used for clinical decisions.
