"""Demo: one song in, valence and arousal with sigma out.

    python demo/predict.py path/to/song.mp3
    python demo/predict.py --clip 1296 --audio data/raw/DEAM_audio

The song goes through the same steps as in the report: 24 kHz audio, 5 s windows, frozen MERT-v1-95M, mean of layer 7,
and the small network with sigma (beta = 0). Five seeds are combined as in the report.

A clip of the dataset (--clip, or a file named <song_id>.mp3 inside --audio) is scored only by the models of its test
fold, which never saw the clip or its artist, and the listeners' rating is shown next to the prediction. Any other song
is scored by the models of all ten folds.

The weights in cache/demo_weights (20 MB, not in git) are all the demo needs. To make them, with cache/mert95m:
    for s in 0 1 2 3 4; do python -m src.train --features mert --beta 0 --seed $s --device cpu --save-weights cache/demo_weights; done
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "features")]
from extract_mert import SR, build_model, embed_clip, load_audio  # noqa: E402

from src.models import HeteroscedasticMLP  # noqa: E402

LAYER, SEEDS, MODEL = 7, range(5), "mert_hetero_b0"
CLIP_SECONDS = 45


def excerpt(path: Path, start: float | None) -> tuple[np.ndarray, float]:
    """The 45 s the model listens to (the middle of the song by default) and where they start."""
    y = load_audio(path)
    seconds = len(y) / SR
    if start is None:
        start = max(0.0, (seconds - CLIP_SECONDS) / 2) if seconds > CLIP_SECONDS + 1 else 0.0
    y = y[int(start * SR):]
    if seconds > CLIP_SECONDS + 1:
        y = y[: CLIP_SECONDS * SR]
    return y, start


def play(y: np.ndarray, seconds: float) -> None:
    """Play the first seconds of the excerpt (macOS afplay or ffplay), with a short fade-out."""
    import shutil
    import subprocess
    import tempfile

    import soundfile as sf
    player = ["afplay"] if shutil.which("afplay") else ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"]
    if not shutil.which(player[0]):
        return
    y = y[: int(seconds * SR)].copy()
    n = min(len(y), SR // 2)
    y[len(y) - n:] *= np.linspace(1, 0, n)
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        sf.write(f.name, y, SR)
        subprocess.run([*player, f.name], check=False)


def embed(y: np.ndarray, device: str) -> np.ndarray:
    """Mean of the layer-7 embedding over the 5 s windows."""
    processor, model = build_model(False, 0, device)
    return embed_clip(y, processor, model, device, 9)[:, LAYER].astype(np.float32).mean(axis=0)


def load_heads(weights: Path, use: list[int]) -> list:
    """(scaler mean, scaler sd, network) for every requested fold and seed."""
    heads = []
    for k in use:
        for s in SEEDS:
            w = torch.load(weights / f"{MODEL}__artist__seed{s}__fold{k}.pt", map_location="cpu", weights_only=True)
            net = HeteroscedasticMLP(in_features=w["in_features"], hidden_dim=w["hidden_dim"])
            net.load_state_dict(w["state"])
            heads.append((w["scaler_mean"].numpy(), w["scaler_scale"].numpy(), net.eval()))
    return heads


def members(x: np.ndarray, heads: list) -> tuple[np.ndarray, np.ndarray]:
    """Mean and sigma (V, A) of every single network, two arrays (networks, 2)."""
    with torch.no_grad():
        out = [net(torch.tensor(((x - m) / sd)[None], dtype=torch.float32)) for m, sd, net in heads]
    return tuple(np.stack([o[i][0].numpy() for o in out]) for i in (0, 1))


def combine(mu: np.ndarray, sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The ensemble: mean of the means; mean variance plus variance of the means."""
    return mu.mean(0), np.sqrt((sigma ** 2).mean(0) + mu.var(0))


def predict(x: np.ndarray, heads: list) -> tuple[np.ndarray, np.ndarray]:
    return combine(*members(x, heads))


def words(mu: np.ndarray) -> str:
    def pick(v, low, high, middle):
        return middle if abs(v) < 0.1 else ("slightly " if abs(v) < 0.25 else "") + (high if v > 0 else low)
    return f"{pick(mu[0], 'negative', 'positive', 'neutral')} in mood and {pick(mu[1], 'calm', 'energetic', 'neither calm nor energetic')}"


def bar(v: float, s: float, true: float | None, width: int = 41) -> str:
    at = lambda q: int(round((np.clip(q, -1, 1) + 1) / 2 * (width - 1)))  # noqa: E731
    line = ["·"] * width
    for i in range(at(v - s), at(v + s) + 1):
        line[i] = "─"
    line[at(v)] = "●"
    if true is not None:
        line[at(true)] = "◆" if at(true) == at(v) else "◇"
    return "".join(line)


def figure(path: Path, title: str, mu, sigma, true) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.axhline(0, color="#c9c8c2", lw=1)
    ax.axvline(0, color="#c9c8c2", lw=1)
    ax.add_patch(Ellipse(mu, 2 * sigma[0], 2 * sigma[1], fc="#eb683433", ec="#eb6834", lw=1.2))
    ax.plot(*mu, "o", color="#eb6834", ms=9, label="prediction, ± 1 σ")
    if true is not None:
        ax.plot(*true, "D", mfc="none", mec="#2a78d6", mew=2, ms=13, label="mean rating of the listeners")
    for x, y, t in ((-.95, .93, "tense, angry"), (.95, .93, "happy, excited"), (-.95, -.93, "sad, gloomy"), (.95, -.93, "calm, content")):
        ax.text(x, y, t, ha="left" if x < 0 else "right", va="center", color="#8a8983", fontsize=9)
    ax.set(xlim=(-1, 1), ylim=(-1, 1), xlabel="valence (negative to positive)", ylabel="arousal (calm to energetic)", title=title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False, fontsize=9)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("song", nargs="?", type=Path, help="audio file")
    ap.add_argument("--clip", type=int, help="song_id of a DEAM clip instead of a file")
    ap.add_argument("--audio", type=Path, default=ROOT / "data/raw/DEAM_audio")
    ap.add_argument("--start", type=float, help="start of the 45 s excerpt in seconds (default: the middle of the song)")
    ap.add_argument("--labels", type=Path, default=ROOT / "data/interim/labels_fixed.csv")
    ap.add_argument("--weights", type=Path, default=ROOT / "cache/demo_weights")
    ap.add_argument("--play", type=float, default=0, metavar="S", help="play the first S seconds of what the model hears")
    ap.add_argument("--plot", type=Path, help="also save a picture of the valence-arousal plane")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if (a.song is None) == (a.clip is None):
        ap.error("give either an audio file or --clip")
    warnings.filterwarnings("ignore")

    folds = pd.read_csv(ROOT / "splits/folds_artist.csv").sort_values("song_id").reset_index(drop=True)
    clip = a.clip
    if clip is not None:
        a.song = next(iter(a.audio.rglob(f"{clip}.mp3")), None)
        if a.song is None or clip not in set(folds["song_id"]):
            raise SystemExit(f"clip {clip} not found")
    elif a.song.stem.isdigit() and a.audio.exists() and a.audio.resolve() in a.song.resolve().parents:
        clip = int(a.song.stem) if int(a.song.stem) in set(folds["song_id"]) else None
    use = [int(folds.loc[folds["song_id"] == clip, "fold"].iloc[0])] if clip is not None else list(range(10))

    true, title = None, a.song.stem
    if clip is not None:
        row = pd.read_csv(a.labels).set_index("song_id").loc[clip]
        true, title = row[["mu_V", "mu_A"]].to_numpy(float), f"{row['title']} ({row['artist_raw']})".replace("\t", "")

    y, start = excerpt(a.song, a.start)
    print(f"\n  INPUT    {a.song.name}   {title if clip is not None else f'45 s from {start:.0f} s'}", flush=True)
    if a.play > 0:
        play(y, a.play)
    print(f"  MODEL    MERT layer {LAYER} + network with sigma, " + (f"5 seeds of fold {use[0]}, which never saw this artist" if clip is not None
                                                                       else "5 seeds of all 10 folds"), flush=True)
    mu, sigma = predict(embed(y, a.device), load_heads(a.weights, use))
    print("\n  OUTPUT         value     ± σ      −1" + " " * 37 + "+1" + ("      listeners" if true is not None else ""))
    for j, name in enumerate(("Valence", "Arousal")):
        print(f"  {name}       {mu[j]:+.2f}    {sigma[j]:.2f}      {bar(mu[j], sigma[j], None if true is None else true[j])}"
              + (f"    {true[j]:+.2f}" if true is not None else ""))
    print(f"\n  The song sounds {words(mu)}.")
    print("  ● prediction   ─ ± 1 σ" + ("   ◇ mean rating of the listeners (◆ if both fall together)" if true is not None else ""))
    print("  σ is the expected error of the prediction, not the disagreement between listeners.\n")
    if a.plot:
        figure(a.plot, title if len(title) < 60 else title[:57] + "...", mu, sigma, true)
        print(f"  picture: {a.plot}\n")


if __name__ == "__main__":
    main()
