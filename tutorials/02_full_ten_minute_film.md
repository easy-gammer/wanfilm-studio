# Tutorial 2 - Making a 10-Minute Film (THE WARRIOR'S OATH)

This tutorial explains how the 10-minute reference film was produced and how to reproduce
or adapt it with the studio. The reference numbers are in `docs/RESULTS.md`; the raw
pipeline scripts that originally produced it are in `film_reference/`.

## Film shape

- 94 shots: 64 essential (`prio: "E"`) + 30 extra (`prio: "X"`)
- 11 chapters (prologue + 10 chapters), 11 chapter cards, title and end cards
- 600.0 s = 14400 frames @ 24 fps
- 83 cross-dissolves (within chapters only `n_shots - 1` per chapter)
- Shot output frames: essentials 149; extras 148, with the last 12 extras at 147 so the
  exact 14400-frame budget balances
- Procedural soundtrack: one music style per chapter (`prologue`, `village`, `tension`,
  `oath`, `gathering`, `march`, `battle`, `battle_heavy`, `dark`, `duel`, `dawn`)

`configs/warriors_oath.json` encodes all of this. The studio planner reproduces the
original plan **exactly**: same `total_f` (14400), same per-shot frames, same chapter
boundaries, same generation order. Verify offline:

```python
import sys; sys.path.insert(0, ".")
from filmstudio import engine as EN
cfg = EN.load_config("configs/warriors_oath.json")
plan, prompts = EN.build_plan(cfg)
assert plan["total_f"] == 14400 and len(plan["order"]) == 94
print(len(prompts), "prompts;", len(plan["chapters"]), "chapters;",
      plan["total_f"] / plan["fps"], "seconds")
```

## How the shot budget works

The original trick was balancing frames so the edit lands on an exact runtime:

```
target_clip_frames = TOTAL_F - (TITLE_F + n_chapters * CHCARD_F + END_F)
                     + XFADE_F * (n_shots - n_chapters)
```

With 14400 total, 168 title, 78 per chapter card (x11), 240 end, 10 per dissolve (x83):

```
target_clip_frames = 14400 - (168 + 858 + 240) + 830 = 13964
```

64 essentials at 149 frames + 30 extras at 148 would be 13976, 12 frames too many, so the
last 12 extras were set to 147 frames. In the studio config every non-149 shot carries an
explicit `"frames"` value; the planner derives chapter boundaries and totals from them.

With the studio you usually don't need this hand-tuning:

- `total_f` is **derived** from chapter cards + shots + end card. Set the end card length
  (`timeline.end_s`) to absorb remainder, or
- set `keep_total: true` and the end card flexes to keep the planned runtime if any clip
  goes missing during assembly.

## How the film was generated in one Kaggle version

Timeline of the successful run (v8, 71.5 min total):

| Step | Time | Notes |
|---|---|---|
| install | 53.2 s | diffusers, transformers, imageio, ftfy, etc. |
| download + build model | 93.5 s | base Wan2.1-T2V-1.3B-Diffusers + distill weights |
| encode 94 prompts | 51.7 s encode time | batch 8, embeds 394 MB on disk |
| save fp16 pipeline | 49.1 s | 16.49 GB saved + reload check |
| generation | 3465.5 s | 94/94 raw, 0 fail; 2 T4 GPUs |
| postproc | overlapped | 94/94 processed; 3 CPU workers |
| assembly | 400.1 s | cards, 11 chapter segments, 83 xfades, soundtrack, mux |

Generation was split across GPUs by parity of the job order (`order[g::2]`): essentials
were placed first in narrative order, then extras interleaved round-robin across chapters.
That way both GPUs stayed busy and the "skeleton" of the film was complete early.

Each worker process:

1. Sets `CUDA_VISIBLE_DEVICES`, loads the fp16 transformer + VAE (tiling off) and casts
   the norm/embedding/rope/`scale_shift_table` modules to fp32 (95 params).
2. For each job: checks cache -> generates with 4-step distilled scheduler
   (shift 5.0, guidance 1.0, 49 frames at 832x480) -> runs QC -> writes raw clip atomically.
3. Retries failed/QC-failed clips with a new deterministic seed (up to 2 retries).
4. Writes `<id>.fail.json` if all attempts fail (not retried forever).

Postproc slaves ran concurrently: slow down + motion-interpolate 16 fps -> 24 fps,
upscale 832x480 -> 1280x720, apply grade, encode x264 crf 17. A 3-level fallback chain
prevents a single clip from stalling the movie.

## The failure that cost a run, and the fixes

The previous attempt (v7) finished generation, postproc, cards, every chapter xfade and a
verified 600.000 s silent film, then failed in the last soundtrack step:

```
ValueError: operands could not be broadcast together with shapes (2672000,) (2671999,)
```

A 1-sample mismatch in two synth helpers (`int(dur * sr)` vs `int(round(dur * sr))`).
Because `/tmp` was wiped when the kernel ended, the clips could not be re-assembled;
everything had to be regenerated.

What changed:

1. All sample-count conversions use `int(round(dur * sr))` (14 sites fixed).
2. The full 600 s score compose was tested before the next Kaggle run (validated locally
   on CPU: 171.8 s, 8 workers, rms_after 0.1543, WAV 115.2 MB).
3. The soundtrack step in assembly is wrapped in try/except with an ambient-drone
   fallback, so the film still ships even if composition fails.
4. The score engine can be parallelized (`workers=4`) and takes per-chapter music meta.

Lesson: test the long-tail step offline, and never let one optional stage be able to lose
the whole run.

## Reproducing with the studio

Option A - in a notebook after extracting the studio package and locating the model:

```python
import sys; sys.path.insert(0, "/tmp/work/studio")
from filmstudio import engine as EN
from filmstudio.run import Studio
cfg = EN.load_config("/tmp/work/studio/configs/warriors_oath.json")
st = Studio(cfg, work="/tmp/work/warrior", model_dir=MODEL_DIR,
            outdir="/kaggle/working", ngpu=2)
st.encode()
st.generate(deadline_hours=3.5)
st.assemble(crf="17", par=2)
```

Option B - CLI inside a Kaggle cell or terminal with the repo present:

```bash
python -m filmstudio.run --config configs/warriors_oath.json \
  --work /tmp/work/warrior --outdir /kaggle/working \
  --ngpu 2 --phases plan,encode,generate,assemble --deadline-h 3.5
```

Expect roughly:

- encode ~1-3 min (+ text encoder cold load)
- generation ~1 h (94 clips / 2 GPUs x ~70 s) plus one-time worker load
- assembly ~7 min incl. 32 s soundtrack
- total well within `-t 14400` (4 h)

Budget 2-3 GPU-session hours of editing iterations: drafts, prompt fixes, a few retries.

The original implementation lives in `film_reference/film/` (`shots.py` with all 94
prompts, `cards.py`, `score.py`, `filmplan.py`, `worker.py`, `postproc.py`,
`assemble.py`). `film_reference/build_run2.py` builds the original 9-cell notebook
(`film_reference/run2/ten-minute-film.ipynb`). Use it read-only as a reference for how
the first version worked; new films should use the studio.

## Prompting a long film consistently

- **Repeat the character description verbatim** in every shot prompt (hair, beard, armor,
  cloak colors, face). The original film's warrior/villager/warlord remain visually
  consistent through text repetition alone.
- **Give every shot a job**: establishing, reaction, action, detail. Do not use generic
  filler shots.
- **One camera idea per shot** (slow push-in, aerial drift, low tracking shot, close-up).
- **Light continuity**: same time of day and color language inside a chapter.
- **Extras are for texture**: after the essential story is solid, add `"prio": "X"` shots
  for slow aerial scenery, crowds, banners, fire details. They fill runtime without
  risking story comprehension.
- **Avoid on-screen text** (banners with writing, signs). Say "no text, no watermark".
- **Night scenes need practical light**: torches, lanterns, campfires, moonlit snow;
  pure black frames fail QC (`mean > 12`) and are retried.

## Music mapping

Each chapter's `music` preset drives tempo, key register, loudness and arrangement
(style). For an escalating war film the original used low→high level and bpm across
chapters (0.22 @ 64 bpm prologue -> 1.00 @ 132 bpm duel -> 0.42 @ 76 bpm major dawn).
The soundtrack is synthesized from the actual assembled timeline, so chapter mark drift
is impossible; cadence impacts and braams land on chapter boundaries.
