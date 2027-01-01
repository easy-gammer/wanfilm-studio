# Results and Benchmarks

All runs on Kaggle Notebooks, 2x Tesla T4 (16 GB each), 4 vCPU, ~31 GB RAM, internet on.
Machine-readable summaries are in `samples/`.

## Demo film: THE LAST EMBER (studio validation run)

2 chapters x 4 shots, 49 frames per shot, 8 clips total, 64.17 s, 1540 frames.

| Metric | Value |
|---|---|
| Final file | `samples/the_last_ember.mp4`, 23.8 MB (23,809,741 bytes) |
| Video | H.264 High, 1280x720, 24 fps, ~2.77 Mbps, faststart |
| Audio | AAC-LC stereo 48 kHz ~194 kbps |
| Duration / frames | 64.170 s / 1540 frames (verified by decode) |
| Clips | 8/8 generated, 8/8 processed, 0 missing |
| md5 | `d83ab47a5997b0650946c740b05854bf` |
| End-to-end notebook time | 798.1 s (13.3 min), QA passed with 0 problems |

Phase breakdown:

| Phase | Time |
|---|---|
| pip install (diffusers 0.44.0, transformers 5.27.1, torch 2.11.0+cu130) | 64.3 s |
| encode 8 prompt embeddings (cold UMT5 load from mounted input) | 163.4 s |
| worker cold load (transformer + VAE from mounted input, both GPUs) | 198.2 s |
| 8 clips generation | 541.1 s total GPU time (~71-75 s per clip per GPU) |
| postproc (3 workers, overlapped with generation) | kept up; 345.3 s total CPU time |
| assemble (cards 5.9 s, chapter clips 17.0 s parallel, score 3.9 s, mux/QA) | 40.0 s |
| QA, logs copy, studio zip | ~56 s |

Note the cold-load cost of the mounted 16.5 GB pipeline (~3.3 min for workers + ~2.7 min
for the text encoder) is paid once per notebook session; a relaunched worker loaded in
1.7 s from OS page cache.

## Reference film: THE WARRIOR'S OATH (10 minutes)

94 shots (64 essential + 30 extra), 11 chapters, 600.0 s, 14400 frames.
This was produced by the predecessor pipeline (`film_reference/`); `configs/warriors_oath.json`
is the studio config that reproduces its exact plan (same 14400-frame timeline, same shot
frames and job order).

| Metric | Value |
|---|---|
| Final file | `warrior_war_10min.mp4`, 324.1 MB (324,103,979 bytes) |
| Video | H.264 ~4.1 Mbps, 1280x720, 24 fps, faststart |
| Audio | AAC stereo 48 kHz 192 kbps |
| Duration / frames | 600.000 s / 14400 frames |
| md5 | `63c071143fab3f8eca5db4bfd65748a3` |
| Clips | 94/94 generated, 94/94 processed, 0 failed |
| Saved pipeline | `wan2.1-t2v-1.3b-distill-fp16` (16.49 GB) |
| Total notebook time | 4290.3 s (71.5 min) |

Phase breakdown:

| Phase | Time |
|---|---|
| pip install | 53.2 s |
| download base model + distill weights + build | 93.5 s |
| encode 94 prompts (batch 8) | 51.7 s in-cell (373.9 s cumulative checkpoint) |
| save fp16 pipeline + reload check | 49.1 s |
| generation wall time (94 clips, 2 GPUs) | 3465.5 s |
| assemble | 400.1 s (assemble_s 381.1 in summary) |
| Soundtrack compose | 31.6 s (peak_before 3.611, rms_after 0.1543) |
| Final | 600.000 s, 14400 frames, audio=True, 324.1 MB |

Per-clip generation averaged ~33.5 s/clip wall across 2 GPUs (~67-74 s/clip/GPU).

## Historical failure worth knowing

An earlier version (v7) generated and processed all 94 clips successfully, verified a
600.000 s / 14400-frame silent cut, then crashed at the very last soundtrack step:

```
ValueError: operands could not be broadcast together with shapes (2672000,) (2671999,)
```

Cause: two duration-to-sample conversions in `score.py` used `int(dur * sr)` while a
helper rounded `int(round(dur * sr))`. Fix: all 14 sites now use `int(round(dur * sr))`.
The full 600 s compose was validated locally before the next Kaggle run (171.8 s on 8
CPU cores; rms_after 0.1543). Assembly now also catches soundtrack exceptions and falls
back to a safe ambient drone, so a film is never lost at that stage.

## Speed estimation model used by the studio

`estimate_minutes()` predicts per-clip generation time from latent frame count
`L = (num_frames - 1) / 4 + 1`:

```
seconds_per_clip(L) = 0.19 * L^2 + 2.1 * L
L = 13 (49 frames) -> 59.4 s
L = 9  (33 frames) -> 34.3 s   ("quality": "draft", ~1.7x faster)
```

Reference points measured: 49-frame clip 71-75 s per GPU including encode/write overhead,
aggregate ~33.5 s/clip wall on 2 GPUs for the 10-minute film.
