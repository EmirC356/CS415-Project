# features/ (owners: Efe for openSMILE, Can for MERT)

This folder holds extraction code. Outputs go to `cache/` (git-ignored). The format is in [`docs/contracts.md#embedding-cache`](../docs/contracts.md#embedding-cache).

| Encoder | Input | Settings | When |
|---|---|---|---|
| openSMILE | `data/raw/features/` (DEAM's 500 ms frames) | Per-clip mean and std | Now |
| MERT-v1-95M | `data/raw/DEAM_audio/` | 24 kHz, 5 s windows, **all 13 layers in one pass** | Now |
| Random-init MERT | Same as MERT | Same architecture, untrained weights | After the report |
| PANNs CNN14 | Audio | 32 kHz, same 5 s windows as MERT; embedding before the classifier (2048-d) | After the report |

MERT extraction needs a GPU (Colab is fine). Extracting all 13 layers costs no more than extracting one.

## MERT extraction

```bash
python features/extract_mert.py --audio data/raw/DEAM_audio --labels data/interim/labels.csv --out cache/mert95m
```

- The run is resumable: existing `.npy` files are skipped. Run `--limit 5` first as a smoke test.
- Output: `cache/mert95m/<song_id>.npy` with shape (windows, 13, 768), float16, plus `meta.json`.
- A trailing window shorter than 5 s is dropped, so a 45 s clip gives 9 windows.
- On a CUDA machine, install the CUDA build of torch first (https://pytorch.org/get-started/locally/).
- `--random-init --out cache/mert95m_random` builds the H2b null model, after the report.
- Tested on 2026-11-21 with torch 2.11.0+cu128, transformers 4.57.6 and an RTX 3070 Laptop GPU. transformers 5.x breaks MERT's remote code: `hidden_states` comes back as `None`. That is why requirements pins `<5`.

## openSMILE aggregation

```bash
python features/aggregate_opensmile.py --features data/raw/features/features \
    --metadata-2013 data/raw/metadata/metadata/metadata_2013.csv
```

- Output: `cache/opensmile/clip_features.parquet` (1,744 × 520: mean and std of the 260 descriptors) plus `meta.json`.
- **2013 clips must be cropped.** For the 744 clips of 2013 DEAM's feature files cover the *full song* (up to 585 s), while the audio and the ratings cover a 45 s excerpt. The script keeps only the frames of that excerpt, using `start of the segment (min.sec)` from `metadata_2013.csv` (`1.29` = 89 s, `0.2` = 20 s). The offsets were checked on 21 clips by matching the excerpt's RMS energy to the full-song features (all within 0.5 s).
- Without `--metadata-2013` the 2013 clips are aggregated over the full song; this is only kept as an ablation.

## PANNs extraction

```bash
curl -L -o "cache/weights/Cnn14_mAP=0.431.pth" "https://zenodo.org/api/records/3987831/files/Cnn14_mAP=0.431.pth/content"
python features/extract_panns.py
```

- The weights (327 MB, CC BY 4.0) are checked against the MD5 on Zenodo before loading.
- Output: `cache/panns_cnn14/<song_id>.npy` (windows, 2048), plus `clip_features.parquet` (window mean per clip), which can be read like the openSMILE file.
- Sanity check printed at the end: the model's own probability of the AudioSet class "Music".
