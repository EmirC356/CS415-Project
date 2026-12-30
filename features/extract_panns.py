"""Extract frozen PANNs CNN14 embeddings for every DEAM clip (input for C2b).

For each clip, writes <out>/<song_id>.npy with shape (n_windows, 2048), float32:
  - audio is loaded mono and resampled to 32 kHz (CNN14's rate);
  - it is cut into the same non-overlapping 5 s windows as the MERT cache
    (features/extract_mert.py), partial tail dropped, so MERT and PANNs see
    the same audio and differ only in the encoder;
  - the embedding is the 2048-d layer before the AudioSet classifier.
<out>/clip_features.parquet holds the window mean per clip (clip x 2048,
indexed by song_id, same layout as cache/opensmile/clip_features.parquet).
The run is resumable; meta.json records the settings.

Model: Kong et al. 2020, "PANNs", CNN14 trained on AudioSet at 32 kHz. The
network below follows the authors' release (MIT); loading is strict, so a
mismatch with the checkpoint raises an error. Get the weights (327 MB, CC BY 4.0):
  curl -L -o "cache/weights/Cnn14_mAP=0.431.pth" \
      "https://zenodo.org/api/records/3987831/files/Cnn14_mAP=0.431.pth/content"

Usage:
  python features/extract_panns.py --limit 5     # smoke test
  python features/extract_panns.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchlibrosa.stft import LogmelFilterBank, Spectrogram

from extract_mert import WIN_SEC, load_audio, windows

SR = 32_000
WEIGHTS_MD5 = "541141fa2ee191a88f24a3219fff024e"  # Zenodo record 3987831
MUSIC = 137  # AudioSet class index of "Music", used as a sanity check


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.bn2 = nn.BatchNorm2d(c_out)

    def forward(self, x, pool: int):
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        return F.avg_pool2d(x, pool) if pool > 1 else x


class Cnn14(nn.Module):
    """Inference path only (the training-time dropout and augmentation are no-ops in eval mode)."""

    def __init__(self):
        super().__init__()
        self.spectrogram_extractor = Spectrogram(n_fft=1024, hop_length=320, win_length=1024,
                                                 window="hann", center=True, pad_mode="reflect",
                                                 freeze_parameters=True)
        self.logmel_extractor = LogmelFilterBank(sr=SR, n_fft=1024, n_mels=64, fmin=50, fmax=14_000,
                                                 ref=1.0, amin=1e-10, top_db=None, freeze_parameters=True)
        self.bn0 = nn.BatchNorm2d(64)
        ch = [1, 64, 128, 256, 512, 1024, 2048]
        for i in range(6):
            setattr(self, f"conv_block{i + 1}", ConvBlock(ch[i], ch[i + 1]))
        self.fc1 = nn.Linear(2048, 2048)
        self.fc_audioset = nn.Linear(2048, 527)

    def forward(self, wav):
        """(batch, samples) -> embedding (batch, 2048), AudioSet probabilities (batch, 527)."""
        x = self.logmel_extractor(self.spectrogram_extractor(wav))  # (B, 1, frames, mels)
        x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
        for i in range(6):
            x = getattr(self, f"conv_block{i + 1}")(x, pool=2 if i < 5 else 1)
        x = x.mean(dim=3)
        x = x.max(dim=2).values + x.mean(dim=2)
        emb = F.relu(self.fc1(x))
        return emb, torch.sigmoid(self.fc_audioset(emb))


def load_model(weights: Path, device: str) -> Cnn14:
    md5 = hashlib.md5(weights.read_bytes()).hexdigest()
    if md5 != WEIGHTS_MD5:
        raise SystemExit(f"{weights}: md5 {md5}, expected {WEIGHTS_MD5}; download it again")
    model = Cnn14()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["model"], strict=True)
    return model.to(device).eval()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", type=Path, default=Path("data/raw/DEAM_audio"))
    ap.add_argument("--labels", type=Path, default=Path("data/interim/labels_fixed.csv"))
    ap.add_argument("--weights", type=Path, default=Path("cache/weights/Cnn14_mAP=0.431.pth"))
    ap.add_argument("--out", type=Path, default=Path("cache/panns_cnn14"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=None, help="process only the first N clips (smoke test)")
    a = ap.parse_args()

    files = {int(p.stem): p for p in a.audio.rglob("*.mp3") if p.stem.isdigit()}
    ids = pd.read_csv(a.labels)["song_id"].astype(int).tolist()[: a.limit]
    missing = [i for i in ids if i not in files]
    if missing:
        raise SystemExit(f"{len(missing)} labelled clips have no audio, e.g. {missing[:10]}")
    a.out.mkdir(parents=True, exist_ok=True)
    todo = [i for i in ids if not (a.out / f"{i}.npy").exists()]
    print(f"device={a.device} clips={len(ids)} to_do={len(todo)} out={a.out}", flush=True)

    model = load_model(a.weights, a.device)
    t0, music = time.time(), []
    for k, sid in enumerate(todo, 1):
        w = torch.from_numpy(windows(load_audio(files[sid], SR), SR)).to(a.device)
        with torch.inference_mode():
            emb, prob = model(w)
        music.append(float(prob[:, MUSIC].mean()))
        np.save(a.out / f"{sid}.npy", emb.cpu().numpy())
        if k % 100 == 0 or k == len(todo):
            rate = (time.time() - t0) / k
            print(f"{k}/{len(todo)}  {rate:.2f} s/clip  eta {(len(todo) - k) * rate / 60:.1f} min", flush=True)
    if music:
        print(f"P(Music), mean over windows: median {np.median(music):.2f}, "
              f"clips below 0.5: {int(np.sum(np.array(music) < 0.5))}/{len(music)}")

    X = np.stack([np.load(a.out / f"{i}.npy").mean(axis=0) for i in ids])
    pd.DataFrame(X, index=pd.Index(ids, name="song_id"),
                 columns=[f"panns_{j:04d}" for j in range(X.shape[1])]).to_parquet(a.out / "clip_features.parquet")
    (a.out / "meta.json").write_text(json.dumps({
        "model": "PANNs CNN14", "weights": a.weights.name, "weights_md5": WEIGHTS_MD5,
        "source": "https://zenodo.org/records/3987831", "sample_rate": SR, "window_sec": WIN_SEC,
        "window_overlap": 0, "partial_window": "dropped", "layer": "fc1 after ReLU (2048)",
        "shape": "(n_windows, 2048)", "dtype": "float32", "clip_features": "mean over windows",
        "clips": len(ids), "torch": torch.__version__}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
