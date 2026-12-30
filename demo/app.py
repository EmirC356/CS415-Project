"""Demo page: drop a song, watch the prediction form while the song plays.

    python demo/app.py --songs folder/with/songs --clips 1296 1010 --audio data/raw/DEAM_audio

Opens http://127.0.0.1:8415. Nothing is stored or precomputed: every song, also the ones offered as buttons, goes through
MERT and the networks when it is chosen. The page shows the estimate after 5, 10, ... 45 s, i.e. the networks applied to the mean of
the windows heard so far. The last one is the prediction of demo/predict.py and of the report.
"""

from __future__ import annotations

import argparse
import io
import json
import tempfile
import threading
import time
import warnings
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
import pandas as pd
import soundfile as sf
import torch

import predict as p

MAX_BYTES = 60_000_000
PAGE = Path(__file__).with_name("app.html")


class Demo:
    def __init__(self, a):
        self.a, self.lock, self.wav = a, threading.Lock(), b""
        self.folds = pd.read_csv(p.ROOT / "splits/folds_artist.csv").set_index("song_id")["fold"]
        self.labels = pd.read_csv(a.labels).set_index("song_id") if a.labels.exists() else None
        self.mert = p.build_model(False, 0, a.device)
        self.heads = {k: p.load_heads(a.weights, [k]) for k in range(10)}
        self.songs = {f"s{i}": f for i, f in enumerate(sorted(f for f in a.songs.iterdir() if f.suffix.lower() in (".mp3", ".ogg", ".wav", ".flac")))} if a.songs else {}
        self.clips = {f"c{c}": c for c in a.clips}

    def title(self, clip: int) -> str:
        if self.labels is None:
            return f"DEAM clip {clip}"
        r = self.labels.loc[clip]
        return f"{r['title']} ({r['artist_raw']})".replace("\t", "").strip()

    def menu(self) -> list[dict]:
        return ([{"id": k, "name": f.stem.lstrip("0123456789").replace("_", " ").replace("-", " ").strip(), "kind": "new song"} for k, f in self.songs.items()]
                + [{"id": k, "name": self.title(c), "kind": f"dataset clip {c}"} for k, c in self.clips.items()])

    def run(self, path: Path, name: str, clip: int | None) -> dict:
        with self.lock:
            t0 = time.time()
            y, start = p.excerpt(path, None)
            emb = p.embed_clip(y, *self.mert, self.a.device, 9)[:, p.LAYER].astype(np.float32)
            t1 = time.time()
            use = [int(self.folds[clip])] if clip is not None else list(range(10))
            heads = [h for k in use for h in self.heads[k]]
            steps = []
            for n in range(1, len(emb) + 1):
                mu, sigma = p.members(emb[:n].mean(axis=0), heads)
                m, s = p.combine(mu, sigma)
                steps.append({"t": n * 5, "mu": m.tolist(), "sigma": s.tolist()})
            buf = io.BytesIO()
            sf.write(buf, y, p.SR, format="WAV", subtype="PCM_16")
            self.wav = buf.getvalue()
            peaks = np.array([np.abs(b).max() for b in np.array_split(y, 240)])
            true = self.labels.loc[clip, ["mu_V", "mu_A"]].astype(float).tolist() if clip is not None and self.labels is not None else None
            return {"name": name, "start": round(start), "seconds": len(y) / p.SR, "windows": len(emb), "steps": steps, "nets": mu.tolist(),
                    "words": p.words(m), "true": true, "fold": use[0] if clip is not None else None, "peaks": (peaks / max(peaks.max(), 1e-6)).round(3).tolist(),
                    "time_mert": round(t1 - t0, 1), "time_heads": round(time.time() - t1, 2), "audio": f"/audio.wav?{time.time():.0f}"}

    def by_id(self, key: str) -> dict:
        if key in self.songs:
            return self.run(self.songs[key], next(m["name"] for m in self.menu() if m["id"] == key), None)
        c = self.clips[key]
        path = next(self.a.audio.rglob(f"{c}.mp3"), None)
        if path is None:
            raise FileNotFoundError(f"clip {c} is not in {self.a.audio}")
        return self.run(path, self.title(c), c)


def handler(demo: Demo):
    class H(BaseHTTPRequestHandler):
        def send(self, body: bytes, kind: str, code: int = 200, extra: dict | None = None):
            self.send_response(code)
            for k, v in {"Content-Type": kind, "Content-Length": str(len(body)), "Cache-Control": "no-store", **(extra or {})}.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def answer(self, f):
            try:
                self.send(json.dumps(f()).encode(), "application/json")
            except sf.LibsndfileError:
                self.send(b'{"error": "This file could not be read as audio. Try an mp3, wav, ogg or flac file."}', "application/json", 400)
            except Exception as e:  # shown on the page
                self.send(json.dumps({"error": f"{type(e).__name__}: {e}"[:300]}).encode(), "application/json", 400)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif u.path == "/menu":
                self.answer(demo.menu)
            elif u.path == "/song":
                self.answer(lambda: demo.by_id(parse_qs(u.query)["id"][0]))
            elif u.path == "/audio.wav":
                w, rng = demo.wav, self.headers.get("Range", "")
                if rng.startswith("bytes="):          # Safari insists on ranges
                    lo, _, hi = rng[6:].partition("-")
                    lo, hi = int(lo or 0), min(int(hi or len(w) - 1), len(w) - 1)
                    self.send(w[lo:hi + 1], "audio/wav", 206, {"Content-Range": f"bytes {lo}-{hi}/{len(w)}", "Accept-Ranges": "bytes"})
                else:
                    self.send(w, "audio/wav", 200, {"Accept-Ranges": "bytes"})
            else:
                self.send(b"not found", "text/plain", 404)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            if self.path != "/upload" or not 0 < n <= MAX_BYTES:
                return self.send(b'{"error": "file missing or larger than 60 MB"}', "application/json", 400)
            data, name = self.rfile.read(n), Path(unquote(self.headers.get("X-Name", "song.mp3")))

            def f():
                with tempfile.NamedTemporaryFile(suffix=name.suffix[:6]) as t:
                    t.write(data)
                    t.flush()
                    return demo.run(Path(t.name), name.stem, None)
            self.answer(f)

        def log_message(self, *_):
            pass
    return H


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--songs", type=Path, help="folder with songs to offer as buttons")
    ap.add_argument("--clips", type=int, nargs="*", default=[], help="DEAM clips to offer as buttons")
    ap.add_argument("--audio", type=Path, default=p.ROOT / "data/raw/DEAM_audio")
    ap.add_argument("--labels", type=Path, default=p.ROOT / "data/interim/labels_fixed.csv")
    ap.add_argument("--weights", type=Path, default=p.ROOT / "cache/demo_weights")
    ap.add_argument("--port", type=int, default=8415)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    print("loading MERT and the networks ...", flush=True)
    demo = Demo(a)
    server = ThreadingHTTPServer(("127.0.0.1", a.port), handler(demo))
    print(f"ready: http://127.0.0.1:{a.port}   (Ctrl+C stops it)", flush=True)
    if not a.no_browser:
        webbrowser.open(f"http://127.0.0.1:{a.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
