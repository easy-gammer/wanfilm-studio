# Architecture

The studio is intentionally small and boring: pure Python + numpy + PIL + ffmpeg, no
services, no databases. Every artifact is a file in the work directory, so every phase can
be inspected, resumed or deleted independently.

```
              config.json
                   |
            engine.build_plan()  -> filmplan.json + prompts.json
                   |
   +---------------+----------------+---------------------------+
   |               |                |                           |
 encode.py     worker.py x N   postproc.py x M              score.py
 (embeds.pt)   (raw clips)     (720p24 clips)               (score.wav)
                   |                |                           |
                   +-----------+----+---------------------------+
                               |
                         assemble.py
                 cards + xfade chapters + concat + mux
                               |
       final.mp4, poster.png, contact_sheet.jpg, README.md, summary.json
```

## Work directory layout

```
/tmp/work/<film>/
  filmplan.json          resolved timeline, chapters, shot frames, order
  prompts.json           shot id -> full prompt
  embeds.pt              shot id -> fp16 tensor (1, 512, 4096)
  jobs_g0.json, jobs_g1.json
  clips/raw/<id>.mp4     generated 16 fps clip
  clips/raw/<id>.json    {"id","ok", "gen_s", "seed", "attempt", QC stats}
  clips/raw/<id>.fail.json  only when all attempts failed
  clips/proc/<id>.mp4    slowed/interpolated/graded 24 fps clip
  clips/proc/<id>.json   {"id","frames","proc_s","w","h","fps","ok","vf_level"}
  cards/*.png            title / chapter / end cards
  segments/*.mp4         encoded cards + chapter clip segs + end card
  concat.txt, silent.mp4, score.wav, final.mp4
  generate_summary.json, assemble_summary.json
  logs/worker_g*.log, postproc_*.log, assemble.log
```

### Caching and resume

- **encode**: skips if `embeds.pt` exists and contains every shot id.
- **generate**: workers skip a shot if raw `<id>.json` or `<id>.fail.json` exists.
  Postproc skips if processed `<id>.json` exists (or a fresh `.done` marker per its own
  lock logic). Re-running `Studio.generate()` only does missing work.
- **assemble**: always rebuilds from available processed clips.

## engine.py

- Merges config with defaults; applies draft preset.
- Validates unique shot ids, non-empty prompts and chapters.
- Computes card/timeline/shots in frames at 24 fps using exact integer arithmetic.
- Builds deterministic job order: essentials narrative order, extras round-robin by
  chapter.
- `estimate_minutes()` predicts wall time from the measured per-clip cost model
  `t(L) = 0.19 * L^2 + 2.1 * L` (L = latent frames = (num_frames - 1)/4 + 1).

## encode.py

Loads only `tokenizer` and `text_encoder` (UMT5-XXL, fp16) from the saved pipeline and
replicates `WanPipeline._get_t5_prompt_embeds` exactly:

```python
texts = [prompt_clean(p) for p in chunk]             # ftfy + html unescape + whitespace
ti = tok(texts, padding="max_length", max_length=512, truncation=True,
         add_special_tokens=True, return_attention_mask=True, return_tensors="pt")
seq_lens = ti.attention_mask.gt(0).sum(dim=1).long()
emb = te(ti.input_ids.cuda(), ti.attention_mask.cuda()).last_hidden_state.to(torch.float16)
emb = [u[:v] for u, v in zip(emb, seq_lens)]
emb = torch.stack([torch.cat([u, u.new_zeros(512 - u.size(0), u.size(1))]) for u in emb])
# per shot: e.unsqueeze(0) -> shape (1, 512, 4096)
```

Batch size 8. Loading the text encoder from the read-only kernel mount is the slow part
(~160 s cold); encoding itself is a few seconds. (A classic bug is accidentally storing
`e[0]` -> (1, 4096); the code asserts the (batch, 512, 4096) shape.)

## worker.py

One process per GPU, `CUDA_VISIBLE_DEVICES` set before torch import. Loads from the saved
pipeline:

- `WanTransformer3DModel.from_pretrained(model_dir, subfolder="transformer", torch_dtype=torch.float16)`
- `AutoencoderKLWan.from_pretrained(model_dir, subfolder="vae", torch_dtype=torch.float16)`
  then `vae.use_tiling = False` (untiled decode is much faster and fits in 16 GB).
- Explicit fp32 restore: `rope`, `condition_embedder.time_embedder`, top-level
  `scale_shift_table`, and per-block `scale_shift_table`, `norm1`, `norm2`, `norm3`.
  A sanity check requires `fp32_params >= 50` (measured 95 fp32 / 730 fp16 params).
- `WanPipeline(tokenizer=None, text_encoder=None, vae=vae, scheduler=sched, transformer=transformer)`
  is enough for sampling with precomputed embeds.

### Distilled 4-step scheduler

```python
class WanDistillScheduler(FlowMatchEulerDiscreteScheduler):
    def set_timesteps(self, num_inference_steps=None, device=None, sigmas=None, mu=None, timesteps=None):
        n = int(num_inference_steps or 4)
        base = 1.0 - np.arange(n, dtype=np.float64) / n
        shift = float(self.config.shift)            # 5.0
        s = shift * base / (1.0 + (shift - 1.0) * base)
        self.timesteps = torch.tensor(s * self.config.num_train_timesteps, dtype=torch.float32, device=device)
        s_t = torch.tensor(s, dtype=torch.float32, device=device)
        self.sigmas = torch.cat([s_t, torch.zeros(1, dtype=torch.float32, device=device)])
        self.num_inference_steps = n
        self._step_index = None
        self._begin_index = None
```

Sampling call:

```python
out = pipe(prompt_embeds=emb.cuda(), height=480, width=832, num_frames=49,
           guidance_scale=1.0, num_inference_steps=4, generator=gen, output_type="np")
```

Output numpy array (frames, H, W, 3) in [0, 1]; written with
`imageio.mimwrite(tmp, list(arr), fps=16, codec="libx264", quality=8, pixelformat="yuv420p", macro_block_size=1)`
and atomically renamed to `<id>.mp4`.

### QC and retries

Each raw clip is QC'd on uint8 frames: finite, `std > 8`, `12 < mean < 243`,
motion `mean(|diff of every 3rd frame|) > 0.25`. Failures retry with seed
`10000 + md5(id) % 90000 + 7919 * attempt` (up to 2 retries). Successful clips write
metadata + mp4; exhausted clips write `<id>.fail.json` so they are not retried forever.
Typical clip: 71-75 s on 49 frames, ~8 GB VRAM peak.

## postproc.py

CPU workers (default 3) run concurrently with generation and pull from the same job
order. For each raw clip of N frames:

- Target intermediate fps:
  `f_inter = (N * native_fps / num_frames) * 1.015 + 0.4`
  (the 1.5% stretch compensates minterpolate rounding, +0.4 fps guard).
- `fps_arg = int(round(f_inter * 1000))` passed as `"%d/1000"`.
- `setpts=(f_inter/24)*PTS, fps=24, scale=OW:OH:flags=lanczos`, then grade filters,
  format yuv420p; `-frames:v N`; x264 veryfast crf 17; moov faststart.
- Three-level fallback:
  0. full motion interpolation (`minterpolate ... mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=0`) + grade
  1. plain motion interpolation (no grade)
  2. frame duplication (pure `setpts`/`fps`)
  `vf_level` is saved in metadata.

Atomic locks (`<id>.lock` created `O_EXCL`, stale after 900 s) let multiple postproc
processes cooperate safely. `--finish GEN_DONE` tells them to exit once nothing progressed.
Wall time: ~35-50 s per clip per process; with 3 processes they keep up with 2 GPUs.

## score.py

Original procedural soundtrack, no samples:

- 48 kHz stereo float64 -> int16 WAV.
- 11 chapter styles built from drones, plucked strings, brass/braam stacks, horns,
  low percussion/march drums, bells and noise textures; shared helpers (`_saw`, filters,
  and mixing buses), seeded per section.
- `compose(total, marks, out_wav, seed, sr, workers)` fans sections out to a
  `ProcessPoolExecutor` via top-level `_compose_render(task)`; chapter marks are
  `(ch_idx, start_s, end_s, meta_dict)` where `meta_dict` is the chapter's music preset
  (style, root, mode, level, bpm). Title/end sections are generated independently.
- Master bus: gain so the peak reaches 1.15, per-5 s tanh soft-clip, rescale to 0.90 peak,
  0.8 s fade-in / 3.0 s fade-out. Measured output rms_after 0.154 (600 s film) and 0.252
  (64 s demo). Timing: 600 s film in ~32 s with 4 workers; 64 s demo in ~4 s.

## cards.py

PIL-drawn 1280x720 cards using Liberation/Noto serif fonts:

- `background(seed, glow_center, glow_strength)`: dark gradient with warm glow, grain.
- `add_embers`, `add_scratches`, `border`, `divider` (small diamond ornaments).
- `font(style, size)`, `tracked_width`, `draw_tracked` (letter-spaced text),
  `fit_font(style, text, max_size, min_size, max_width, tracking_ratio)`.
- `card_title(path, title, subtitle, kicker, footer, seed)` – all parameters optional
  with the original film defaults.
- `card_chapter(path, number_label, title, tagline, seed)` – title/tagline auto-fit.
- `card_end(path, title, line, footer1, footer2, seed)`.

Title/end cards are rendered once, chapter cards per chapter (`seed = 31 + ch * 7`).

## assemble.py

Runs with `--work`, `--outdir`, `--par` (parallel encoders, default 2).

1. Render cards (PIL).
2. Check processed clips; compute availability per chapter.
3. Encode cards in parallel: title with fade 0.7/0.7 s, chapter cards 0.35/0.45 s.
4. Encode chapter clip segments in a `ThreadPoolExecutor`:
   - single clip -> simple re-encode (`crf 17`)
   - multiple clips -> one ffmpeg filtergraph of `xfade=transition=fade` with cumulative
     offsets `(cum_frames - xfade_frames * k) / fps` (`crf 16`).
5. Concatenate segments with `-f concat -c copy` plus a concat list; verify exact frame
   count and duration by full decode (`-f null -`); if mismatched, re-encode concat and
   verify again.
6. End card: `plan.end.frames`; if `keep_total` and missing clips created a gap, the end
   card stretches to preserve the planned total.
7. Soundtrack via `score.compose` (marks built from *actual* chapter positions, with music
   meta); on any failure, synthesize a safe ambient drone and continue.
8. Mux: `-c:v copy -c:a aac -b:a 192k -ar 48000 -ac 2 -t <total_s> -movflags +faststart`.
9. QA: duration, full-decode frame count, `Audio: aac` present.
10. Copy final MP4, poster, contact sheet (16 tiles `select='not(mod(n, total/16))'`,
    `tile=4x4`), write `assemble_summary.json` and README.

Measured: 64 s demo assembled in 40 s (cards 5.9 s, chapter clips 17 s, score 3.9 s);
600 s film assembled in ~7 min.

## run.py

`Studio(cfg, work, model_dir, outdir, ngpu)` orchestrates:

- `encode()`, `generate()`, `assemble()`, and `run_all()` (encode -> generate -> assemble
  with a timing summary).
- `generate()`: splits job order by parity across GPUs, launches worker GPUs and
  postproc processes with logs under `logs/`, polls every 20 s printing
  `gen x/N proc y/N`, relaunches dead workers up to 2 times, prints worker log tails on
  relaunch/failure, exits when no runnable jobs remain or all raw are done, writes
  `GEN_DONE`, waits for postproc to drain. A deadline stops everything cleanly before the
  Kaggle timeout.
- `find_model_dir()` scans `/kaggle/input` and `/kaggle/working` (depth <= 5) for a
  directory with `model_index.json` + `transformer/config.json` + `text_encoder/` + `vae/`.
- CLI: `python -m filmstudio.run --config ... --work ... --phases plan,encode,generate,assemble`.

## Known failure modes and design responses

| Failure | Response |
|---|---|
| Kernel ends mid-run, `/tmp` wiped | everything re-runnable; caches persist only within a session, but a resumed push regenerates only missing pieces; use `keep_total` if publishing partial |
| One GPU worker crashes | auto-relaunched up to 2 times; QC/seed determinism keeps caches consistent |
| minterpolate unsupported/failing | 3-level fallback chain |
| Score compose exception | safe ambient drone fallback |
| Missing clips | assembly drops them; end card flexes if `keep_total` |
| Odd/even offset in audio length | every synth stage uses `int(round(dur * sr))` |
| Worker embed shape wrong | assertion in encode and QC failure in worker; visible in logs |
