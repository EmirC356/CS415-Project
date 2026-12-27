# CS415 Group 21: Uncertainty-Aware Music Emotion Recognition on DEAM

This is the CS415 (Intro to Deep Learning, Fall 2026–27) group project of Can Yüzbey, Cem Özkul, Efe Kumru and Emir Ceylan.

**Task.** We predict static valence and arousal for the 1,744 45-second DEAM clips from 2013–2014. We use frozen pretrained audio encoders (MERT-v1-95M and PANNs CNN14) and compare them with an openSMILE baseline. A heteroscedastic regression head predicts an uncertainty σ for each clip.

**What σ means in this project:**

> σ estimates the predictive error of the *mean* rating. It covers model approximation error plus the averaging noise in the mean rating (≈ s²/n). It is **not** the spread of individual listeners. A single network's σ also leaves out epistemic uncertainty, which we look at through the spread across a seed ensemble.

The full research framework (hypotheses, criteria, protocol, roles) is in [`docs/framework.md`](docs/framework.md).

## Scope of the final report (due 2026-12-31)

1. **Data and splits:** the 2013 label fix, artist identifiers, and zero artist overlap across folds.
2. **Encoders with the same ridge head:** openSMILE, MERT and PANNs. RMSE, R², CCC and Pearson are reported separately for valence and arousal.
3. **Heteroscedastic head** on openSMILE and MERT: accuracy against an MSE twin, calibration, and ranking of errors, with the loss of Stirn et al. (2023) as a secondary condition.
4. **What σ and listener disagreement contain:** the layer probe on the listener std (H2b) and the head trained on individual ratings (H2c).

The criteria C1–C7 are defined in [`docs/framework.md`](docs/framework.md) §4.4. Results are in [`results/`](results/). Open tasks per person are in [issue 14](https://github.com/EmirC356/CS415-Project/issues/14).

## Repository layout

```
data/            how to obtain DEAM; raw data stays local (git-ignored)
splits/          committed fold files (artist-grouped, quadrant-stratified 10-fold)
features/        feature / embedding extraction code; caches go to cache/ (ignored)
models/          regression heads: baseline, ridge/MLP, heteroscedastic
eval/            shared metrics script; reads prediction files only
results/
  predictions/   one CSV per model run, in the shared format (committed)
docs/            framework, data contracts
```

Each folder has a short README naming its owner and its input/output contract.

## Shared contracts

Workstreams connect only through three files:

| Contract | Spec | Owner |
|---|---|---|
| Fold file | [`docs/contracts.md#fold-file`](docs/contracts.md#fold-file) | Emir |
| Embedding cache | [`docs/contracts.md#embedding-cache`](docs/contracts.md#embedding-cache) | Can |
| Prediction file | [`docs/contracts.md#prediction-file`](docs/contracts.md#prediction-file) | Emir |

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Then follow [`data/README.md`](data/README.md) to download DEAM.

## Working rules

- Work on a branch and open a PR into `main`. Do not push directly to `main`.
- Never commit DEAM audio, annotations or caches. The data licence is CC BY-NC, and the files are large.
- Choose hyperparameters and layers on each fold's validation part only. Never tune on test folds.
- Every model writes a prediction file. All metrics come from the single script in `eval/`.
- Fix the seeds and record them in the prediction file.

---

## Legacy prototype (pre-contract)

> **Not the contract protocol.** The prototype files are `outputs/`, the root `splits.csv`, `analysis_report.ipynb`, `src/make_splits.py` and the prototype `src/evaluate.py` / `src/visualize.py` (`GroupKFold`, seed 42, uncorrected labels). Their numbers are **not comparable** to the contract protocol in [`docs/contracts.md`](docs/contracts.md) and must not be cited in the report.
>
> `src/train.py`, `src/data.py` and `src/models.py` follow the contract protocol. Run the training from the repo root with `python -m src.train`.
