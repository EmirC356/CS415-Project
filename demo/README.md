# Demo: one song in, valence and arousal ± σ out

## Demo page

```bash
python demo/app.py --songs folder/with/songs --clips 1296 1010 --audio data/raw/DEAM_audio
```

Opens http://127.0.0.1:8415. Drop any song, or pick one of the buttons. Nothing is precomputed: MERT and the networks run when a song is chosen, which takes 1-2 s. The page plays the
45 s the model used and shows the estimate after every 5 s. The last estimate is the prediction of the report. Every dark dot is one network, σ combines their own σ and their spread.

## Command line

```bash
python demo/predict.py song.mp3 --plot song.png                       # any song, middle 45 s
python demo/predict.py song.mp3 --start 30                            # another 45 s
python demo/predict.py song.mp3 --play 4                              # play the first 4 s of what the model hears
python demo/predict.py --clip 1296 --audio data/raw/DEAM_audio        # a DEAM clip, with the listeners' rating
```

- **Same pipeline as in the report:** 24 kHz audio, 5 s windows, frozen MERT-v1-95M, mean of layer 7, network with σ (β = 0), five seeds.
- **No leakage:** a DEAM clip is scored only by the models of its test fold, which never saw the clip or its artist. Any other song is scored by the models of all ten folds.
- **Weights:** `cache/demo_weights`, 50 files, about 20 MB, not in git. The docstring of `predict.py` shows how to make them; copying the folder is enough.
- The first run downloads MERT (about 400 MB). After that, a song takes 10-20 s on a laptop.

## Checked examples

| input | valence | arousal | listeners |
|---|---|---|---|
| DEAM 1296, *Everybody Loves Me*: smallest error in the final report | 0.00 ± 0.18 | +0.22 ± 0.14 | 0.00 / +0.23 |
| DEAM 1010, *Bad Trip*: largest error in the final report | −0.31 ± 0.26 | −0.10 ± 0.21 | +0.38 / +0.38 |
| *Gymnopédie No. 1*, dark version by SamuelFJohanns (Pixabay) | −0.37 ± 0.18 | −0.55 ± 0.19 | not rated |
| *The Entertainer*, orchestral remix by nesrality (Pixabay) | −0.07 ± 0.21 | −0.06 ± 0.21 | not rated |
| *Energetic Sport Rock Music* by HitsLab (Pixabay) | +0.07 ± 0.17 | +0.13 ± 0.17 | not rated |

The two DEAM rows agree with the table of best and worst clips in the report. *The Entertainer* stays close to neutral in every 45 s section of the song (V −0.11 to +0.02,
A −0.12 to +0.02), although it sounds cheerful. There is no listener rating for it, so this is an impression, not a measured error.

The rock track is placed above the other two, but lower than it sounds: +0.13 is the 70th percentile of the arousal predictions for the DEAM clips, and every section of the song gives
+0.08 to +0.16. The heads predict less extreme values than listeners give, and highly energetic songs suffer from this most visibly.
