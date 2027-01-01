# Tutorial 1 - Your First Film in ~15 Minutes

This walks you through making a complete, scored short film from a single JSON file,
starting from a fresh clone of this repo. You only need a Kaggle account and the Kaggle CLI
(phone or laptop).

## 0. What you need

- This repo (private until you publish it).
- Kaggle CLI + API token: `pip install -U kaggle`, token in `~/.kaggle/kaggle.json` or
  `export KAGGLE_API_TOKEN=...`.
- A saved fp16 Wan 2.1 T2V 1.3B Distill pipeline on Kaggle. If you don't have one yet,
  follow `03_zero_to_model.md` once. You only need the **folder**
  `/kaggle/working/wan2.1-t2v-1.3b-distill-fp16` and the kernel name (OWNER/SLUG) that
  produced it.

## 1. Inspect the demo config

Open `configs/demo_the_last_ember.json`. It describes a 64-second film:

- Title card: "THE LAST EMBER" (5 s)
- Chapter I "THE COLD HEARTH": 4 shots (~23 s of clips + 2.5 s card)
- Chapter II "THE KINDLING": 4 shots (~23 s + 2.5 s card)
- End card 7 s
- Total 1540 frames @ 24 fps = 64.17 s

Verify the plan locally (no GPU, no torch needed):

```bash
python - <<'PY'
import sys
sys.path.insert(0, ".")
from filmstudio import engine as EN
cfg = EN.load_config("configs/demo_the_last_ember.json")
plan, prompts = EN.build_plan(cfg)
print("total_f", plan["total_f"], "seconds", plan["total_f"] / plan["fps"], "clips", len(plan["order"]))
print("estimate", EN.estimate_minutes(plan, ngpu=2))
print("first prompt:", prompts[plan["order"][0]][:160], "...")
PY
```

Expected: `total_f 1540 seconds 64.1666... clips 8`.

## 2. Write your own config

Copy the demo and edit. The important parts:

1. **meta**: title, subtitle, kicker, footer, end card texts. All optional except title.
2. **chapters[].title / tagline**: card text (auto-shrinks to fit).
3. **chapters[].music.style**: pick from `prologue, village, tension, oath, gathering,
   march, battle, battle_heavy, dark, duel, dawn` (full table in
   `docs/CONFIG_REFERENCE.md`).
4. **shots[].prompt**: describe ONE shot as a short film-still sentence:
   - subject + wardrobe/character description (repeat it in every shot for consistency)
   - action / camera move
   - location and light (time of day, color temperature)
   - the global `style.suffix` adds the cinematic look automatically
   - end with "no text, no watermark, no captions" in the suffix (already in the demo)
5. **prio**: `"E"` = must have, `"X"` = extra. Essentials render first.
6. **keep_total**: `true` keeps the planned runtime even if a shot fails, by stretching the
   end card. Keep it true for films you intend to publish.

A new 8-shot film of your own is just 8 edited prompts and 2 chapter titles.

## 3. Stage the notebook

The demo notebook (`notebooks/wan-film-studio.ipynb`) renders
`configs/demo_the_last_ember.json` from its embedded package. The easiest way to make a
different film is to regenerate the notebook from your edited repo:

```bash
# 1. regenerate notebook payload from filmstudio/ and configs/
python tools/build_studio_kernel.py

# 2. create metadata from the template and edit the placeholders
cp notebooks/kernel-metadata.template.json notebooks/kernel-metadata.json
#    id:            YOUR_KAGGLE_USERNAME/wan-film-studio
#    kernel_sources: ["YOUR_KAGGLE_USERNAME/YOUR-SAVED-MODEL-KERNEL"]

# 3. push a GPU run (max runtime 2 h is plenty for the demo)
kaggle kernels push -p notebooks -t 7200 --accelerator NvidiaTeslaT4
```

If your own film has a different config name, edit the `EN.load_config(...)` line in cell
4 of the builder (`tools/build_studio_kernel.py`, search for `demo_the_last_ember.json`)
and rebuild. Or use the phase-style cell from the studio README directly in your notebook:

```python
import sys, json
sys.path.insert(0, "/tmp/work/studio")
from filmstudio import engine as EN
from filmstudio.run import Studio

cfg = json.load(open("/tmp/work/studio/configs/demo_the_last_ember.json"))
cfg["meta"]["title"] = "MY FILM"
# ... edit meta/chapters/shots programmatically or load your own file ...
st = Studio(cfg, work="/tmp/work/myfilm", outdir="/kaggle/working", ngpu=2)
st.run_all(deadline_hours=1.5)
```

## 4. Monitor the run

```bash
kaggle kernels status YOUR_KAGGLE_USERNAME/wan-film-studio
kaggle kernels logs YOUR_KAGGLE_USERNAME/wan-film-studio -f
```

What you should see in the log:

```
[studio] THE LAST EMBER | clips=8 film=64.2s | est gen=5.3 min ...
[studio] model_dir=/kaggle/input/notebooks/OWNER/SLUG/wan2.1-t2v-1.3b-distill-fp16
[encode] encoded 8 prompts in 163.4s shapes [(1, 512, 4096)] -> ...
[studio] worker g0 started pid=... jobs=4
[studio]   20s gen 0/8 proc 0/8 gpualive=[0, 1] need=8
...
[studio]  440s gen 6/8 proc 4/8 gpualive=[0, 1] need=2
[studio] generate done {"gen_s": 536.6, "raw_ok": 8, "proc_ok": 8, "total": 8}
[studio] assemble rc=0 in 40.0s
silent: duration 64.170 frames 1540
final: duration 64.170 frames 1540 audio=True size=23.8MB
ASSEMBLE_OK {...}
STUDIO_DONE {"total_s": 798.1}
```

Remember: the first ~5-6 minutes after install are cold reads of the mounted model and
load; generation then runs at ~70 s per clip per GPU (49 frames), and postproc overlaps.

## 5. Download the result

```bash
# small artifacts (poster, contact sheet, README, JSON, zip)
kaggle kernels output YOUR_KAGGLE_USERNAME/wan-film-studio -p out_demo \
  --file-pattern '^(README\.md|poster\.png|contact_sheet\.jpg|.*\.json|wan_film_studio\.zip)$'

# the film itself (works well for ~tens of MB; for hundreds of MB use the resumable tool)
kaggle kernels output YOUR_KAGGLE_USERNAME/wan-film-studio -p out_demo \
  --file-pattern '^the_last_ember\.mp4$'
# or:
python tools/download_kaggle_output.py YOUR_KAGGLE_USERNAME wan-film-studio the_last_ember.mp4 out_demo/the_last_ember.mp4
```

The demo reference output is already in `samples/` (`the_last_ember.mp4`, `poster.png`,
`contact_sheet.jpg`). The poster and contact sheet are the finest tools for quickly
verifying text fitting and shot consistency.

## 6. Practical first-run tips

- **Draft mode**: add `"quality": "draft"` to your config to generate 33-frame clips
  (~34 s/clip/GPU, about 1.7x faster). Great for prompt testing before a final pass.
- **Test prompts with a tiny film first**: 2 chapters x 2 shots (4 clips, ~5 min).
- **Keep shot prompts consistent**: same character words, same wardrobe, same "epic
  historical war film" style suffix. The 10-minute film managed continuity purely through
  repeated character descriptions.
- **No on-screen text**: text in generated frames clashes with cards; keep "no text, no
  watermark" in the style suffix.
- **One retry is free**: QC rejects black/flat/static clips and retries with a new seed
  automatically; check `logs/worker_g*.log` for `QCfail` lines.
- **Don't kill the version**: if you stop a run mid-way, `/tmp` is discarded and clips are
  lost. Let `deadline_hours` stop generation cleanly instead.
- **Download promptly**: kernel outputs are temporary; copy your final MP4 and zip out
  of Kaggle once you are happy.

## 7. Where to go next

- `docs/CONFIG_REFERENCE.md` - every config key, defaults, formulas, music styles.
- `docs/ARCHITECTURE.md` - how generation, postproc, score and assembly work.
- `Tutorial 2` - how the 10-minute film was planned and produced.
- `Tutorial 3` - building the fp16 distilled model pipeline from scratch.
