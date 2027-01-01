# Kaggle Setup Guide

Everything in this repo runs on **Kaggle Notebooks** with the free **NVIDIA Tesla T4 x2** GPU
accelerator. No local GPU is needed; a phone or laptop can stage and monitor the runs.

## 1. Prerequisites

- A Kaggle account (phone verification is required to unlock GPU).
- A Kaggle API token: Kaggle -> Account -> **Create New Token** (`kaggle.json`).
- The Kaggle CLI on your machine/phone:

```bash
pip install -U kaggle
# either place the token at ~/.kaggle/kaggle.json,
# or export it as an environment variable:
export KAGGLE_API_TOKEN="$(tr -d '\r\n' < path/to/kaggle.txt)"
```

Notes that save hours:

- Kaggle gives about **30 GPU-hours/week** on T4 x2. The demo film uses ~0.25 h,
  the full 10-minute film ~1.2 h.
- Each kernel version has a **fresh** `/kaggle/working` and `/tmp`.
  Only `/kaggle/working` survives as kernel output; `/tmp` is wiped when the version ends.
  That is why the studio exists: the 16.5 GB fp16 pipeline is saved to `/kaggle/working`
  once and **mounted read-only** by later kernels through `kernel_sources`.

## 2. Getting the fp16 Wan 2.1 T2V 1.3B Distill pipeline

The studio needs a diffusers-style directory containing:

```
model_index.json
transformer/      (WanTransformer3DModel, fp16 with fp32 norm/embed modules)
vae/              (AutoencoderKLWan, fp16, untiled)
text_encoder/     (UMT5-XXL, fp16)
tokenizer/        (T5 tokenizer)
scheduler/        (config with shift = 5.0)
```

### Option A (fast, recommended): mount a kernel that already saved it

Any kernel whose `/kaggle/working` contains the saved fp16 pipeline can be attached as a
**source** to your notebook. In `kernel-metadata.json`:

```json
{
  "kernel_sources": ["OWNER/SAVED_MODEL_KERNEL_SLUG"]
}
```

At runtime the files appear under `/kaggle/input/notebooks/OWNER/SLUG/...`.
`filmstudio.run.find_model_dir()` scans `/kaggle/input` and finds the directory containing
`model_index.json` + `transformer/config.json` + `text_encoder/` + `vae/` automatically.

Tested timings (first run of the demo notebook, cold mount):

| Step | Time |
|---|---|
| pip install | ~64 s |
| encode 8 prompts (loads UMT5 from mounted input) | ~163 s |
| 2 workers load transformer + VAE from mounted input | ~198 s |
| later relaunch in the same session (OS page cache) | ~2 s |

### Option B: build and save it yourself once

Run the base film builder (`film_reference/build_run2.py`) once on Kaggle. It downloads
`Wan-AI/Wan2.1-T2V-1.3B-Diffusers`, swaps in the distilled transformer weights from
`lightx2v/Wan2.1-T2V-1.3B-Distill-Models` (`model_iter6000.pt`), casts the right modules to
fp16/fp32, saves the pipeline to

```
/kaggle/working/wan2.1-t2v-1.3b-distill-fp16
```

and does a reload check. If you only want the model, copy cells 0-5 of the generated
notebook (env, install, write sources, download/build, save + reload check) and delete the
generation/assembly cells. Details of the exact recipe and scheduler are in
`tutorials/03_zero_to_model.md` and `docs/ARCHITECTURE.md`.

The resulting kernel's output can then be mounted with `kernel_sources` as in Option A.
Keep that kernel private; only your own kernels need to reference it.

### Option C: build inside the same notebook

The studio accepts any local `--model-dir` (or `STUDIO_MODEL_DIR` env var), so you can run
the build code, save to `/kaggle/working/wan2.1-t2v-1.3b-distill-fp16`, and pass that path to
`Studio(...)`. You pay the build cost every run, but it is only ~1.5-4 minutes on Kaggle's
fast network and avoids cross-kernel sourcing.

## 3. Pushing a notebook from the command line

A Kaggle kernel folder needs two files:

```
my_kernel/
  my-kernel.ipynb            # the notebook (nbformat 4)
  kernel-metadata.json        # settings
```

Example `kernel-metadata.json` for the studio demo (edit the placeholders):

```json
{
  "id": "YOUR_KAGGLE_USERNAME/wan-film-studio",
  "title": "wan-film-studio",
  "code_file": "wan-film-studio.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": true,
  "enable_tpu": false,
  "enable_internet": true,
  "keywords": [],
  "dataset_sources": [],
  "kernel_sources": ["YOUR_KAGGLE_USERNAME/wan-base-model"],
  "competition_sources": [],
  "model_sources": [],
  "machine_shape": "NvidiaTeslaT4"
}
```

Important details:

- **Do NOT set `docker_image`.** Removing it and passing `--accelerator NvidiaTeslaT4`
  is what reliably gives **2x Tesla T4 (15.64 GB each)** instead of 1 GPU.
- Do **not** put `id_no` for a brand-new kernel; Kaggle assigns it on first push.
- `is_private: true` keeps the notebook private. Public/private is independent of this repo.

```bash
# push (the -t flag is the max runtime in seconds; --accelerator picks GPU shape)
kaggle kernels push -p my_kernel -t 7200 --accelerator NvidiaTeslaT4

# check status
kaggle kernels status YOUR_KAGGLE_USERNAME/wan-film-studio
# statuses: KernelWorkerStatus.QUEUED / RUNNING / COMPLETE / ERROR

# live logs (streaming; kill with Ctrl+C, it is read-only)
kaggle kernels logs YOUR_KAGGLE_USERNAME/wan-film-studio -f

# download small outputs
kaggle kernels output YOUR_KAGGLE_USERNAME/wan-film-studio -p out_dir \
  --file-pattern '^(README\.md|poster\.png|contact_sheet\.jpg|.*\.json|wan_film_studio\.zip)$'

# download a large output file reliably (resumable Range requests)
python tools/download_kaggle_output.py YOUR_KAGGLE_USERNAME wan-film-studio the_last_ember.mp4 out/the_last_ember.mp4
```

Queue wait is typically 0-10 minutes; the T4 x2 shapes are the most contended.

## 4. Using the pre-built demo notebook

`notebooks/wan-film-studio.ipynb` is the exact notebook that produced `samples/the_last_ember.mp4`
in 13.3 minutes end-to-end. It:

1. Locates the mounted fp16 pipeline under `/kaggle/input` (cell 1).
2. Installs diffusers/transformers/etc. (cell 2).
3. Extracts the embedded studio package (`filmstudio/`, `configs/`, `README.md`) to
   `/tmp/work/studio` (cell 3). The payload is a base64 zip inside the notebook, so the
   notebook is fully self-contained and does not need internet access to GitHub at runtime.
4. Runs the demo film `THE LAST EMBER` with `Studio(...).run_all()` (cell 4).
5. Verifies the MP4 (frames, H.264, AAC), copies logs, zips the studio package and writes
   `wan_film_studio.zip`, `STUDIO_DONE` and QA results (cell 5).

To run it:

```bash
cp notebooks/kernel-metadata.template.json notebooks/kernel-metadata.json
# edit notebooks/kernel-metadata.json: replace YOUR_KAGGLE_USERNAME and
# kernel_sources with the kernel that holds your saved fp16 pipeline
kaggle kernels push -p notebooks -t 7200 --accelerator NvidiaTeslaT4
```

If you changed `filmstudio/` sources, regenerate the notebook so the embedded zip is
current:

```bash
python tools/build_studio_kernel.py
```

## 5. Environment facts (measured)

| Resource | Value |
|---|---|
| GPU | 2x Tesla T4, 16 GB VRAM each (use ~8 GB per worker) |
| CPU | 4 vCPU |
| RAM | ~31 GB |
| `/kaggle/working` | ~20 GB (holds outputs + saved model) |
| `/tmp` | very large local disk, **wiped at end of version** |
| Python | 3.13 (Jan 2027), torch 2.11.0+cu130, diffusers 0.44.0 (installed fresh) |

## 6. Troubleshooting quick links

See `docs/TROUBLESHOOTING.md` for:

- `Bad credentials` / token handling (never commit tokens)
- `saved fp16 pipeline not found`
- workers exiting with no clips, failed jobs, QC thresholds
- cold mount reads vs warm cache
- output download interruptions
- kernel time limits and deadlines
