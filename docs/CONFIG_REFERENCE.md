# Config Reference

A film is fully described by one JSON file (see `configs/demo_the_last_ember.json` and
`configs/warriors_oath.json`). Missing fields fall back to the defaults in
`filmstudio/engine.py`.

## Top-level keys

| Key | Meaning |
|---|---|
| `quality` | `"final"` (default) or `"draft"` (sets `video.num_frames = 33` unless you set it explicitly) |
| `meta` | All on-screen text, seeds for cards and soundtrack |
| `video` | Generation size/frames/steps and output size/fps |
| `timeline` | Card durations, cross-dissolve length, slow-down factor, missing-clip policy |
| `style` | Optional prompt suffix appended to every shot |
| `grade` | ffmpeg filters applied to every post-processed clip |
| `score` | Soundtrack switch, seed, parallel workers |
| `output` | `name` of the final MP4 in `/kaggle/working` |
| `chapters` | List of chapters; each has title, tagline, music, shots |

## `meta`

```json
{
  "title": "THE LAST EMBER",
  "subtitle": "A Short Chronicle of Fire and Hope",
  "kicker": "A WAN 2.1 TEXT-TO-VIDEO FILM",
  "footer": "GENERATED ENTIRELY ON KAGGLE  ·  1:04",
  "end_title": "THE END",
  "end_line": "What the dark takes, the fire remembers.",
  "end_footer1": "WAN 2.1 T2V 1.3B DISTILL  ·  FOUR-STEP FLOW MATCHING",
  "end_footer2": "TEXT-TO-VIDEO  ·  GENERATED ON KAGGLE  ·  2026",
  "card_seed": 7,
  "seed": 11
}
```

- `card_seed` controls background glow/embers/scratch textures on title/end cards.
- `seed` is the base seed for procedural soundtrack composition.
- Every text is auto-fitted: long titles/subtitles/taglines shrink to fit the 1280x720 card
  instead of overflowing.

## `video`

```json
{
  "width": 832, "height": 480,
  "num_frames": 49, "steps": 4, "guidance": 1.0,
  "native_fps": 16, "fps": 24,
  "out_width": 1280, "out_height": 720
}
```

- Generation resolution 832x480 with 49 frames at 16 fps is the sweet spot for T4 x2
  (~71-75 s per clip per GPU).
- `quality: "draft"` uses 33 frames (latent length 9 instead of 13) -> ~34 s/clip/GPU,
  about 1.7x faster; the studio still slows/interpolates to 24 fps 720p.
- `steps: 4` matches the distilled model; `guidance: 1.0` (distillation needs no CFG).
- Output frames per shot at 24 fps:
  `round(num_frames * fps / native_fps * slow)`.
  Defaults: `round(49 * 24 / 16 * 2.03) = 149` frames (6.208 s) per shot.
- A shot can override its length with `"frames": 148` (see `warriors_oath.json`).
- 1280x720 output is fixed by `out_width`/`out_height`; set 960x540 for smaller files.

## `timeline`

```json
{
  "title_s": 7.0, "chapter_card_s": 3.25, "end_s": 10.0,
  "xfade_frames": 10, "slow": 2.03, "keep_total": false
}
```

- `title_s`, `chapter_card_s`, `end_s` are converted to frames at `fps` (24):
  `TITLE_F = round(title_s * fps)`, etc.
- Within a chapter, consecutive shots cross-dissolve over `xfade_frames`.
  No cross-dissolve between chapters (chapter card separates them).
- Chapter duration = card frames + sum(shot frames) - xfade*(n_shots - 1).
- `keep_total: true` keeps the planned total duration even if some clips are missing:
  the end card stretches to absorb missing clip frames. Essential for published films
  and for keeping music marks aligned.
- With `keep_total: false` the timeline shrinks when clips are missing (useful while
  iterating).

## `style`

```json
{"suffix": "cinematic film still, epic fantasy, ..., no text, no watermark, no captions"}
```

- Appended to every `shot.prompt` (comma separated) at plan time.
- Set `""` if your prompts already carry their style (`warriors_oath.json`).
- A single shot can opt out with `"no_style": true`.
- Keep "no text, no watermark" in the suffix: text-free frames cut cleanly into cards.

## `grade`

ffmpeg filter fragments applied in post-processing (`vf` level 0):

```json
{
  "eq": "eq=contrast=1.03:saturation=1.05",
  "unsharp": "unsharp=5:5:0.30:5:5:0.0",
  "vignette": "vignette=PI/7"
}
```

If the graded filter chain fails, postproc falls back to plain motion interpolation and
then to frame duplication, recording `vf_level` (0/1/2) in the clip metadata.

## `score`

```json
{"enabled": true, "seed": 11, "workers": 4}
```

The soundtrack is synthesized from scratch in numpy (no samples, no downloads) with one
style per chapter. If anything fails, assembly falls back to a soft ambient drone and
still delivers the film.

## `output`

```json
{"name": "my_film.mp4"}
```

Written to `outdir` (default `/kaggle/working`). Poster, contact sheet, README and
`assemble_summary.json` are written next to it.

## `chapters` and `shots`

```json
{
  "number": "CHAPTER I",
  "title": "THE COLD HEARTH",
  "tagline": "When the last fire died, the dark came down the mountain.",
  "music": {"style": "village", "root": 38, "mode": "minor", "level": 0.34, "bpm": 74},
  "shots": [
    {"id": "E1_01", "prio": "E", "prompt": "wide establishing shot ..."},
    {"id": "E1_02", "prio": "X", "prompt": "...", "frames": 147, "no_style": true}
  ]
}
```

- `number`: optional; defaults to `CHAPTER I`, `CHAPTER II`, ... (set `"number": "PROLOGUE"`
  or `"prologue": true` for the first chapter).
- `title`, `tagline`: card text, auto-fitted.
- `music`: `style` picks a preset; `root` (MIDI note), `mode` (`minor`/`major`),
  `level` (0..1 loudness) and `bpm` override it. Presets:

| style | root | mode | level | bpm |
|---|---|---|---|---|
| prologue | 38 | minor | 0.22 | 64 |
| village | 38 | minor | 0.36 | 74 |
| tension | 34 | minor | 0.46 | 84 |
| oath | 38 | minor | 0.50 | 72 |
| gathering | 43 | minor | 0.58 | 100 |
| march | 34 | minor | 0.66 | 108 |
| battle | 36 | minor | 0.80 | 116 |
| battle_heavy | 38 | minor | 0.92 | 124 |
| dark | 33 | minor | 0.55 | 60 |
| duel | 38 | minor | 1.00 | 132 |
| dawn | 38 | minor | 0.42 | 76 |

- `shots[].id`: optional; auto ids are `C01_S01` style. Must be unique; used for cache
  filenames.
- `shots[].prio`: `"E"` essential, `"X"` extra. Generation order: all essentials in
  narrative order, then extras interleaved round-robin across chapters. Workers split
  jobs by index parity, so both GPUs stay busy and essentials land first.
- `shots[].prompt`: required. For character consistency across shots, repeat the full
  character description in every prompt (see `warriors_oath.json`).
- `shots[].frames`: optional override for that shot's output frames at 24 fps.
- `shots[].no_style`: optional, don't append `style.suffix`.

## Derived plan (what the engine computes)

For each chapter:

```
card_f0 = pos ; pos += chapter_card_frames
for each shot: frames = shot.frames or round(num_frames * fps / native_fps * slow)
               clip.f0 = pos ; pos += frames - (xfade if not last shot)
ch.f0 = card_f0 ; ch.f1 = pos
end.f0 = pos ; end.frames = round(end_s * fps) ; total_f = end.f0 + end.frames
```

Everything is deterministic: seed for a shot = `10000 + md5(shot_id) % 90000 + 7919 * attempt`.
Re-running the same config reproduces the same film.

## Tuning cheatsheet

| Goal | Change |
|---|---|
| Faster draft | `"quality": "draft"` (33 frames) or fewer shots |
| Shorter/cheaper final | 49 frames, `"out_width": 960, "out_height": 540`, `assemble(crf="20")` |
| Longer film | add shots or chapters; timeline auto-derives |
| Exact fixed runtime | set `keep_total: true` (end card absorbs missing shots) |
| More consistent characters | repeat identical character description + wardrobe in every prompt |
| Different mood per chapter | change `music.style` / key / `bpm` |
| No music | `"score": {"enabled": false}` (falls back to safe ambient drone) |
