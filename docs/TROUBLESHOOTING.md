# Troubleshooting

Real problems hit while building and running this studio, with the exact symptoms and
fixes.

## Credentials and GitHub / Kaggle tokens

- **Never** paste tokens into notebooks, configs, repos, logs or chat. Keep them in files
  such as `~/.kaggle/kaggle.json` or `~/.githubtoken.txt` (mode 600) and load them into
  environment variables when needed:
  ```bash
  export KAGGLE_API_TOKEN="$(tr -d '\r\n' < ~/kaggle.txt)"
  ```
- Don't `cat` token files in terminals that log output; read them into variables only.
- For git, use a header instead of embedding a token in the remote URL, so the token is
  never written to `.git/config`:
  ```bash
  git -c http.extraheader="Authorization: Bearer $GH_TOKEN" push origin main
  ```
- **Symptom:** `401 Bad credentials` from GitHub APIs even though the token file exists.
  A classic PAT begins with `ghp_` and is 40 characters. If it is expired/revoked, create
  a new fine-grained or classic token with `repo` scope and replace the file. Check
  validity safely:
  ```bash
  curl -s -o /dev/null -w '%{http_code}\n' -H "Authorization: Bearer $GH_TOKEN" https://api.github.com/user
  # 200 = valid, 401 = expired/revoked/wrong
  ```

## Kaggle

### Only 1 GPU / "Tesla P100" / no GPU
- Omit `docker_image` from `kernel-metadata.json` and pass the accelerator explicitly:
  ```bash
  kaggle kernels push -p my_kernel -t 7200 --accelerator NvidiaTeslaT4
  ```
  This reliably yields 2x Tesla T4.

### `saved fp16 pipeline not found under /kaggle/input`
- `kernel_sources` is missing or points at the wrong kernel. Check what is actually
  mounted:
  ```python
  import os
  os.listdir("/kaggle/input")          # e.g. ['notebooks']
  # then walk: find model_index.json with transformer/ next to it
  ```
  Kernel outputs mount at `/kaggle/input/notebooks/OWNER/SLUG/...`.
- Alternatively set `STUDIO_MODEL_DIR=/path/to/pipeline` or pass `model_dir=` to `Studio`.

### Kernel ends, `/tmp` is gone
- Only `/kaggle/working` persists as output. `/tmp` (where all clips live) is wiped when a
  version ends. This is why the film is assembled inside the same version that generated
  the clips, and why the fp16 pipeline is saved to `/kaggle/working` for reuse.
- If assembly fails after generation, you must regenerate clips in the next run; with
  `keep_total` and fewer shots you can still ship a shorter cut.

### Worker exits with no clips / immediate relaunch loop
- **Old bug fixed in this repo:** prompt embeddings were accidentally stored with shape
  `(1, 4096)` instead of `(1, 512, 4096)`, so every generation raised inside the worker.
  `encode.py` now asserts the correct shape.
- **Old bug fixed in this repo:** when jobs were marked failed (`.fail.json`), the
  orchestrator kept relaunching and spinning until the deadline. `Studio.generate()` now
  stops when no runnable jobs remain and prints worker log tails.
- Always read the actual logs in `/kaggle/working/logs/` (`worker_g*.log`,
  `postproc_*.log`, `assemble.log`). The orchestrator now echoes worker log tails to the
  kernel log on failure.

### First clip takes ~4-5 minutes, then clips take ~70 s
- Cold reads of the 16.5 GB mounted pipeline over Kaggle's input storage: worker load
  ~198 s and text-encoder load ~163 s were measured on the first run (per notebook
  session), while a relaunched worker loaded in **1.7 s** from page cache.
- Plan for ~3-4 minutes of one-time overhead at the start of a session. It is not a
  generation slowdown.

### QC failures (`QCfail ... mean/std/motion`)
- Thresholds: finite, `std > 8`, `12 < mean < 243`, motion `> 0.25`.
- A prompt that produces near-black frames (`mean <= 12`) or a completely static shot
  fails QC and is retried with a new seed (up to 2 retries), then marked `.fail.json`.
- For night scenes keep some visible light source and motion in the prompt; the demo's
  night/dawn shots all passed (means ~42-72).

### `minterpolate` errors
- Postproc falls back automatically: graded interpolation -> plain interpolation ->
  frame duplication (`vf_level` 0/1/2 in `clips/proc/<id>.json`). A `vf_level` of 2 means
  motion interpolation failed for that clip but the film still assembled.

### Assembly fails with `silent frames X != Y`
- The concat is verified by a full decode; mismatch triggers a full re-encode. If the
  re-encode still mismatches, inspect `assemble.log` and `clips/proc/*.json` for a clip
  with unexpected `frames`/`vf_level`.

### Kaggle log/duration limits
- Kernel max runtime is set by `-t` (seconds). The studio takes `deadline_hours` and stops
  generation cleanly; anything generated is cached for a resume in a new version (within
  the same session only for `/tmp`).
- Don't let generation run past the remaining budget: assembly needs ~40 s (64 s film)
  to ~7 min (600 s film).

## Downloads from Kaggle

- `kaggle kernels output` with `--file-pattern` works for small files but is slow and
  sometimes interrupted for hundreds of MB. Use `tools/download_kaggle_output.py`:
  - fetches fresh signed URLs from `list_kernel_session_output`
  - sends `Range: bytes=N-` and resumes from a `.part` file
  - writes only when complete
- Signed URLs support HTTP 206 partial content.

## Local scripting pitfalls (Termux/Linux)

- **Never** run `pkill -f PATTERN` when PATTERN appears in your own shell command line:
  it matches and kills the shell running it. Kill specific PIDs instead.
- `/tmp` can be read-only on Android/Termux; use `$TMPDIR` (e.g.
  `/data/data/com.termux/files/usr/tmp`). The studio itself runs on Kaggle; local Python
  is only for staging, config testing and downloads.
- `write`-style tool truncation: large generated text files should be written in pieces.

## Audio

- **Off-by-one in synthesized audio:** mixing buffers with `int(dur * sr)` while a helper
  rounded `int(round(dur * sr))` produced shapes like `(2672000,)` vs `(2671999,)` and
  crashed a 600 s score at the very end. All duration-to-sample conversions must use the
  same rounding (`int(round(dur * sr))`).
- If `score.compose` raises for any reason, assembly writes a safe ambient drone instead
  and still produces a complete film (`assemble_summary.json` records the fallback).

## Package / notebook state

- Inputs (`kernel_sources`) are read-only; never try to write inside `/kaggle/input`.
- The studio notebook embeds its code as a base64 zip. If you edit `filmstudio/`, re-run
  `python tools/build_studio_kernel.py` so the notebook payload and `filmstudio/` match.
- If pushing a brand-new kernel, remove `id_no` (if present) and use the `id` slug in your
  own namespace; Kaggle creates it on first push.
