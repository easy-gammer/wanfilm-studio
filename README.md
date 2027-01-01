<div align="center">

![Wan Film Studio](assets/wan-film-studio-banner.svg)

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=IBM+Plex+Mono&weight=500&size=16&duration=2800&pause=900&color=E56B55&center=true&vCenter=true&width=650&lines=PLAN+%E2%86%92+GENERATE+%E2%86%92+EDIT+%E2%86%92+EXPORT;ONE+CONFIG.+A+COMPLETE+AI-DIRECTED+FILM.;BUILT+FOR+KAGGLE+%2B+DUAL+TESLA+T4" alt="Animated project tagline" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white" alt="Python 3.13" />
  <img src="https://img.shields.io/badge/PyTorch-2.11.0%2Bcu130-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.11.0 CUDA 13.0" />
  <img src="https://img.shields.io/badge/Diffusers-0.44.0-FFD21E?logo=huggingface&logoColor=black" alt="Diffusers 0.44.0" />
  <img src="https://img.shields.io/badge/Platform-Kaggle-20BEFF?logo=kaggle&logoColor=white" alt="Kaggle" />
  <img src="https://img.shields.io/badge/GPU-2×_Tesla_T4-76B900?logo=nvidia&logoColor=white" alt="Two Tesla T4 GPUs" />
  <img src="https://img.shields.io/github/license/easy-gammer/wanfilm-studio?style=for-the-badge&label=License" alt="MIT License" />
  <img src="https://img.shields.io/github/stars/easy-gammer/wanfilm-studio?style=for-the-badge&logo=github" alt="GitHub stars" />
  <img src="https://img.shields.io/github/forks/easy-gammer/wanfilm-studio?style=for-the-badge&logo=github" alt="GitHub forks" />
  <img src="https://img.shields.io/github/last-commit/easy-gammer/wanfilm-studio?style=for-the-badge" alt="Last commit" />
</p>

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=IBM+Plex+Mono&weight=500&size=14&duration=2200&pause=700&color=E56B55&center=true&vCenter=true&width=720&lines=RESUMABLE+BY+DESIGN;TWO+GPUS.+ONE+FILM.;FROM+JSON+TO+FINAL+CUT." alt="Animated studio capabilities" />
</p>

**Turn one JSON config into a complete, music-scored AI film — no PC required.**

[Quick Start](#quick-start) · [What It Does](#what-the-studio-does) · [Benchmarks](#measured-speed-2x-tesla-t4) · [Configuration](#config-example)

</div>

---

# Wan Film Studio
_By -_ **Easy_gammer**

Turn a single JSON file into a finished, music-scored AI film on **Kaggle** (2x Tesla T4),
powered by **Wan 2.1 T2V 1.3B Distill** (4-step flow matching, fp16) __No PC required__!

This repo contains the reusable studio package, ready-to-push Kaggle notebooks, full
tutorials, reference configurations (including a 10-minute film), and sample outputs:

| Sample | File |
|---|---|
| Demo film, 64 s, 2 chapters x 4 shots, generated end-to-end in 13.3 min | [`samples/the_last_ember.mp4`](samples/the_last_ember.mp4) |
| Demo poster / 16-still contact sheet | [`samples/poster.png`](samples/poster.png), [`samples/contact_sheet.jpg`](samples/contact_sheet.jpg) |
| Demo + 10-minute film run summaries | [`samples/*.json`](samples/) |

## Project facts

| Detail | Value |
|---|---|
| License | [MIT](LICENSE) |
| Python | **3.13** (Kaggle runtime documented in the setup guide) |
| GPU target | 2 × NVIDIA Tesla T4 |
| Video model | Wan 2.1 T2V 1.3B Distill |
| PyTorch | 2.11.0 + CUDA 13.0 (Kaggle environment) |
| Diffusers | 0.44.0 (Kaggle environment) |
| Runtime | Kaggle Notebooks |
| Main interface | JSON configuration + Python API |

> The notebook installs its ML dependencies at runtime rather than using a pinned `requirements.txt`; the versions above describe the tested Kaggle environment, not a local install lockfile.

## Quick start

1. Read [`docs/KAGGLE_SETUP.md`](docs/KAGGLE_SETUP.md) for Kaggle tokens, GPU choice,
   `kernel-metadata.json` and the model-mount (`kernel_sources`) workflow.
2. Need the fp16 pipeline first? Follow [`tutorials/03_zero_to_model.md`](tutorials/03_zero_to_model.md).
3. Make your first film with [`tutorials/01_hello_first_film.md`](tutorials/01_hello_first_film.md).

Short version (after you have a saved-model kernel `YOUR_KAGGLE_USERNAME/wan-base-model`):

```bash
cp notebooks/kernel-metadata.template.json notebooks/kernel-metadata.json
# edit id -> YOUR_KAGGLE_USERNAME/wan-film-studio
#      kernel_sources -> ["YOUR_KAGGLE_USERNAME/wan-base-model"]
kaggle kernels push -p notebooks -t 7200 --accelerator NvidiaTeslaT4
kaggle kernels logs YOUR_KAGGLE_USERNAME/wan-film-studio -f
```

Inside a notebook (or CLI) the whole studio is:

```python
import sys
sys.path.insert(0, "/tmp/work/studio")
from filmstudio import engine as EN
from filmstudio.run import Studio, find_model_dir

cfg = EN.load_config("/tmp/work/studio/configs/demo_the_last_ember.json")
st = Studio(cfg, work="/tmp/work/demo", model_dir=find_model_dir(),
            outdir="/kaggle/working", ngpu=2)
res = st.run_all(deadline_hours=1.5)     # encode + generate + postproc + assemble
```

## What the studio does

From one JSON config it:

1. **Plans** the film deterministically: title/chapter/end cards, shots, cross-dissolves,
   exact timeline in frames, shot ids, seeds, chapter music.
2. **Encodes** text embeddings once from the saved fp16 pipeline (no full WanPipeline load,
   no 30 GB rebuild).
3. **Generates** shots on 2 T4 GPUs (raw clips cached, QC-checked, auto-retried).
4. **Post-processes** each clip to 1280x720 24 fps with motion interpolation and a film
   grade, in parallel on CPU while generation runs.
5. **Assembles** the film: cards, chapter segments with xfade (parallel), frame-exact
   concatenation check, original numpy-synthesized soundtrack, AAC mux, poster, contact
   sheet, README and summary JSON.

Everything is file-based and resumable per phase (`encode`, `generate`, `assemble`).
Re-running the same config reproduces the same film.

## Measured speed (2x Tesla T4)

| What | Cost |
|---|---|
| pip install | ~1 min |
| load saved fp16 pipeline from mounted input (cold) | ~2-3 min once per session; ~2 s when cached |
| encode prompts (8-16 prompts, cold text encoder) | ~2.5 min first time, seconds after |
| 49-frame 832x480 shot | ~70-75 s/clip/GPU (~33 s/clip wall with 2 GPUs) |
| 33-frame draft shot (`"quality": "draft"`) | ~34 s/clip/GPU (~1.7x faster) |
| postproc | overlaps generation, keeps up |
| assemble | ~40 s for a 64 s film, ~7 min for 600 s |

Full numbers: [`docs/RESULTS.md`](docs/RESULTS.md).

## Config example

```jsonc
{
  "quality": "final",                 // "draft" = 33-frame clips, ~1.7x faster
  "meta": {
    "title": "THE LAST EMBER",
    "subtitle": "A Short Chronicle of Fire and Hope",
    "kicker": "A WAN 2.1 TEXT-TO-VIDEO FILM",
    "footer": "GENERATED ENTIRELY ON KAGGLE  ·  1:04",
    "end_title": "THE END",
    "end_line": "What the dark takes, the fire remembers."
  },
  "video": {
    "width": 832, "height": 480, "num_frames": 49, "steps": 4,
    "native_fps": 16, "fps": 24, "out_width": 1280, "out_height": 720
  },
  "timeline": {
    "title_s": 5.0, "chapter_card_s": 2.5, "end_s": 7.0,
    "xfade_frames": 10, "slow": 2.03, "keep_total": true
  },
  "style": { "suffix": "cinematic film still, epic fantasy, ..., no text, no watermark" },
  "chapters": [
    {
      "title": "THE COLD HEARTH",
      "tagline": "When the last fire died, the dark came down the mountain.",
      "music": { "style": "village", "level": 0.34, "bpm": 74 },
      "shots": [
        { "id": "E1_01", "prio": "E", "prompt": "wide establishing shot of ..." },
        { "id": "E1_02", "prio": "E", "prompt": "..." }
      ]
    }
  ]
}
```

- `prio`: `"E"` essential (rendered first in narrative order), `"X"` extra (fills in after,
  interleaved round-robin across chapters).
- Output frames per shot default to `round(num_frames * fps / native_fps * slow)`
  (149 frames for 49-frame clips at 24 fps with slow 2.03); override per shot with `"frames"`.
- `timeline.keep_total: true` lets the end card absorb missing clips so runtime and music
  marks stay exact.
- Music styles: `prologue, village, tension, oath, gathering, march, battle,
  battle_heavy, dark, duel, dawn`.

Full schema and defaults: [`docs/CONFIG_REFERENCE.md`](docs/CONFIG_REFERENCE.md).

### Included configs

- [`configs/demo_the_last_ember.json`](configs/demo_the_last_ember.json) - 64 s demo film
  (2 chapters x 4 shots), the exact config used for the sample video.
- [`configs/warriors_oath.json`](configs/warriors_oath.json) - the full 10-minute,
  94-shot, 11-chapter reference film; reproduces the original 14400-frame / 600.0 s plan
  exactly.

## Repository layout

```
filmstudio/            the studio package (pure Python + numpy + PIL + ffmpeg)
  engine.py            config defaults/validation, timeline + plan builder, estimates
  encode.py            UMT5 prompt embeddings from the saved pipeline
  worker.py            GPU generation worker (distill scheduler, QC, retries)
  postproc.py          CPU ffmpeg slow/interpolate/grade with 3-level fallback
  score.py             procedural soundtrack engine (11 styles, parallel mix)
  cards.py             PIL title/chapter/end cards (auto-fit text)
  assemble.py          editor: cards, parallel chapter xfades, concat verify, mux, QA
  run.py               Studio orchestrator + CLI + model dir finder
configs/               ready-to-run JSON configs (demo + full 10-minute film)
notebooks/             the self-contained demo notebook + metadata template
  wan-film-studio.ipynb
  kernel-metadata.template.json
film_reference/        the original 10-minute film pipeline (for reading/learning)
  film/                shots.py, cards.py, score.py, filmplan.py, worker.py, ...
  build_run2.py        builds the original 9-cell notebook from film/ sources
docs/
  KAGGLE_SETUP.md      Kaggle account, CLI, GPU selection, model mounting, downloads
  CONFIG_REFERENCE.md  every config field, formulas, music presets, tuning table
  ARCHITECTURE.md      how each phase works internally
  TROUBLESHOOTING.md   real failures and fixes (cold reads, token 401, shape bugs, ...)
  RESULTS.md           benchmark tables for demo and 10-minute films
tutorials/
  01_hello_first_film.md
  02_full_ten_minute_film.md
  03_zero_to_model.md
tools/
  build_studio_kernel.py    re-embeds filmstudio/ + configs/ into the notebook
  download_kaggle_output.py resumable Range downloader for large Kaggle outputs
samples/               demo mp4 (23.8 MB), poster, contact sheet, run summaries
```

## Model reuse (the fast path)

The saved fp16 pipeline from the reference film was produced as the output of a Kaggle
kernel (16.5 GB). Mount any kernel that holds it read-only from your own kernel:

```json
"kernel_sources": ["OWNER/SAVED_MODEL_KERNEL"]
```

`find_model_dir()` scans `/kaggle/input` for `model_index.json` + `transformer/config.json`
+ `text_encoder/` + `vae/`. Nothing is downloaded and no pipeline is rebuilt. Build the
pipeline once with [`tutorials/03_zero_to_model.md`](tutorials/03_zero_to_model.md), or
pass `model_dir=` to `Studio` / `--model-dir` to the CLI.

## Resume and failure behavior

- Every phase is idempotent: embeds, raw clips and processed clips are cached on disk.
- Worker crashes are auto-relaunched (up to 2 times); worker log tails are printed on
  failure.
- Postproc has a 3-level ffmpeg fallback (graded interpolation -> plain interpolation ->
  frame duplication), recorded per clip as `vf_level`.
- The soundtrack has a safe ambient-drone fallback so a failed score never loses a film.
- Missing clips do not crash assembly: chapters use available clips, and with
  `keep_total: true` the end card stretches to keep the planned runtime.
- `deadline_hours` stops generation cleanly before Kaggle's time limit.

Remember: Kaggle wipes `/tmp` when a kernel version ends; only `/kaggle/working` is kept
as output. Assemble in the same version that generated the clips.

## Security and hygiene

- Never commit tokens. Use environment variables read from files outside the repo:
  ```bash
  export KAGGLE_API_TOKEN="$(tr -d '\r\n' < ~/kaggle.txt)"
  ```
- `.gitignore` excludes token files, work dirs, outputs and caches.
- The Kaggle kernel and this repository stay **private** until you choose to publish.

## Status and roadmap

- [x] Reusable config-driven studio (plan/encode/generate/postproc/assemble)
- [x] Self-contained demo notebook validated end-to-end on Kaggle (13.3 min, QA clean)
- [x] 10-minute reference film produced (94 shots, 600.0 s, 324 MB)
- [x] Saved fp16 pipeline reuse via `kernel_sources`
- [x] Resumable outputs, draft mode, soundtrack fallback, missing-clip handling
- [ ] Publish this repo publicly after verification
- [ ] Add a second tutorial film config and more prompt examples

## License

This project is licensed under the **MIT License**. See [`LICENSE`](LICENSE) for the full text.

## Credits and licenses

- Base model: [Wan-AI/Wan2.1-T2V-1.3B-Diffusers](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers)
- Distilled weights: [lightx2v/Wan2.1-T2V-1.3B-Distill-Models](https://huggingface.co/lightx2v/Wan2.1-T2V-1.3B-Distill-Models)
- Inference stack: Hugging Face diffusers / transformers, PyTorch, imageio-ffmpeg, PIL, numpy
- Review the upstream model licenses before commercial or public use of generated films.
