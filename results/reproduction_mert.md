# Main result reproduced on a second machine

The comparison of MERT with openSMILE (C2) came from one feature cache. On 2026-12-30 the MERT features were extracted again from the audio, with `features/extract_mert.py`, on
another computer (Apple GPU and CPU instead of an NVIDIA GPU, torch 2.11.0), and the ridge was run again with `models/baseline_mert.py`.

| folds | dim | pooled R², committed | pooled R², reproduced | largest difference of a prediction | folds won against openSMILE ridge |
|---|---|---|---|---|---|
| artist | V | 0.5730 | 0.5730 | 1.3e-4 | 10/10 |
| artist | A | 0.7577 | 0.7577 | 1.6e-4 | 10/10 |
| random | V | 0.5908 | 0.5908 | 1.1e-4 | 10/10 |
| random | A | 0.7653 | 0.7653 | 1.3e-4 | 10/10 |

- The same layer and alpha were chosen in all 40 cases (2 fold files × 10 folds × 2 dimensions).
- The heads with σ (`mert_hetero_b0`, seeds 0-4) were trained again from the new features. Predictions differ from the committed ones by at most 0.009, σ by at most 0.004.
- This checks the extraction, the ridge and the training. It is not an independent test of the finding: data, labels, folds and code are the same.
