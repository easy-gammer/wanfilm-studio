# Tutorial 3 - Building the fp16 Distilled Wan Model From Scratch

If you don't already have a saved fp16 pipeline kernel to mount, follow this once. It takes
about 4 minutes on a Kaggle T4 x2 session (plus pip install) and produces the reusable
16.5 GB folder:

```
/kaggle/working/wan2.1-t2v-1.3b-distill-fp16/
```

## What is being built and why

- Base model: `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` (diffusers format; tokenizer, UMT5-XXL
  text encoder, VAE, transformer config, scheduler).
- Distilled weights: `lightx2v/Wan2.1-T2V-1.3B-Distill-Models`, file `model_iter6000.pt`
  - already in diffusers key layout (strict `load_state_dict` works), so we only need
    the base VAE/text encoder/tokenizer plus the base transformer config.
- Distillation lets us sample in **4 steps at guidance 1.0** with a flow-matching shift
  of 5.0. That is roughly 30x faster than the base 50-step model and fits on two T4s.
- We store the pipeline in **fp16** to cut disk/IO from ~30 GB to 16.5 GB, while keeping
  the numerically sensitive modules in fp32 (rope, time embedder, all norm layers and
  `scale_shift_table`). On reload diffusers preserves those fp32 params automatically.

## Step 1 - Create a Kaggle notebook that builds and saves the model

Create a new notebook folder with this metadata (`YOUR_KAGGLE_USERNAME` replaced, no
`docker_image`, no `id_no`):

```json
{
  "id": "YOUR_KAGGLE_USERNAME/wan-base-model",
  "title": "wan-base-model",
  "code_file": "build-model.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": true,
  "enable_tpu": false,
  "enable_internet": true,
  "dataset_sources": [],
  "kernel_sources": [],
  "competition_sources": [],
  "model_sources": [],
  "machine_shape": "NvidiaTeslaT4"
}
```

Notebook cell 1 - install:

```python
!pip install -q -U pip
!pip install -q -U diffusers transformers accelerate safetensors hf_transfer imageio imageio-ffmpeg ftfy sentencepiece protobuf
import torch, diffusers, transformers
print(torch.__version__, diffusers.__version__, transformers.__version__, torch.cuda.is_available())
```

Notebook cell 2 - download + build (this is the exact code from the reference build; it
ran in 93.5 s on Kaggle):

```python
import os, time, gc, json, shutil, collections
os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import numpy as np, torch
from transformers import AutoTokenizer, UMT5EncoderModel
from diffusers import WanPipeline, WanTransformer3DModel, AutoencoderKLWan, FlowMatchEulerDiscreteScheduler
from huggingface_hub import snapshot_download, hf_hub_download

BASE = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
DISTILL = "lightx2v/Wan2.1-T2V-1.3B-Distill-Models"
t = time.time()
base_dir = snapshot_download(BASE, allow_patterns=[
    "model_index.json", "scheduler/*", "tokenizer/*", "text_encoder/*", "vae/*", "transformer/config.json"])
print("base downloaded in", round(time.time() - t, 1), "s ->", base_dir, flush=True)
t = time.time()
pt_path = hf_hub_download(DISTILL, "model_iter6000.pt")
print("distill downloaded in", round(time.time() - t, 1), "s ->", pt_path, flush=True)

t0 = time.time()
tokenizer = AutoTokenizer.from_pretrained(base_dir, subfolder="tokenizer")
text_encoder = UMT5EncoderModel.from_pretrained(base_dir, subfolder="text_encoder",
                                                torch_dtype=torch.float16, low_cpu_mem_usage=True)
print("tokenizer+text encoder loaded", round(time.time() - t0, 1), flush=True)
vae = AutoencoderKLWan.from_pretrained(base_dir, subfolder="vae", torch_dtype=torch.float16, low_cpu_mem_usage=True)
vae.eval()
with open(os.path.join(base_dir, "transformer", "config.json")) as f:
    tcfg = json.load(f)
transformer = WanTransformer3DModel.from_config(tcfg)
sd = torch.load(pt_path, map_location="cpu", weights_only=True)
print("ckpt keys:", len(sd), "dtypes:", sorted({str(v.dtype) for v in sd.values()}), flush=True)
sd = {k: v.to(torch.float16) for k, v in sd.items()}
missing, unexpected = transformer.load_state_dict(sd, strict=True, assign=True)
print("load_state_dict missing:", missing, "unexpected:", unexpected, flush=True)
del sd
gc.collect()
transformer = transformer.to(torch.float16)
# keep sensitive modules in fp32
transformer.rope.float()
transformer.condition_embedder.time_embedder.to(torch.float32)
transformer.scale_shift_table.data = transformer.scale_shift_table.data.float()
for blk in transformer.blocks:
    blk.scale_shift_table.data = blk.scale_shift_table.data.float()
    blk.norm1.float(); blk.norm2.float(); blk.norm3.float()

scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=5.0, use_dynamic_shifting=False)
pipe = WanPipeline(vae=vae, text_encoder=text_encoder, tokenizer=tokenizer,
                   transformer=transformer, scheduler=scheduler)
pipe.vae.use_tiling = False
pipe.set_progress_bar_config(disable=True)
print("pipeline built in", round(time.time() - t0, 1), "s", flush=True)
print("transformer dtypes:", dict(collections.Counter(str(p.dtype) for p in pipe.transformer.parameters())))
print("vae dtype:", pipe.vae.dtype, "tiling:", pipe.vae.use_tiling, "text encoder:", pipe.text_encoder.dtype, flush=True)
shutil.rmtree("/tmp/hf_cache", ignore_errors=True)
```

Notebook cell 3 - save + reload check (49.1 s, 16.49 GB):

```python
import time, os, json, shutil, gc, torch, diffusers
from diffusers import WanPipeline, WanTransformer3DModel, AutoencoderKLWan, FlowMatchEulerDiscreteScheduler

def save_pipeline_fp16(pipe, save_dir):
    if os.path.exists(save_dir):
        shutil.rmtree(save_dir)
    os.makedirs(save_dir)
    t0 = time.time()
    pipe.tokenizer.save_pretrained(os.path.join(save_dir, "tokenizer"))
    pipe.text_encoder.save_pretrained(os.path.join(save_dir, "text_encoder"), max_shard_size="3GB", safe_serialization=True)
    pipe.transformer.save_pretrained(os.path.join(save_dir, "transformer"), max_shard_size="3GB", safe_serialization=True)
    pipe.vae.save_pretrained(os.path.join(save_dir, "vae"), safe_serialization=True)
    sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=5.0, use_dynamic_shifting=False)
    sched.save_pretrained(os.path.join(save_dir, "scheduler"))
    with open(os.path.join(save_dir, "model_index.json"), "w") as f:
        json.dump({
            "_class_name": "WanPipeline",
            "_diffusers_version": diffusers.__version__,
            "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
            "text_encoder": ["transformers", "UMT5EncoderModel"],
            "tokenizer": ["transformers", "T5TokenizerFast"],
            "transformer": ["diffusers", "WanTransformer3DModel"],
            "vae": ["diffusers", "AutoencoderKLWan"],
        }, f, indent=2)
    print("saved pipeline to", save_dir, "in", round(time.time() - t0, 1), "s", flush=True)

SAVE_DIR = "/kaggle/working/wan2.1-t2v-1.3b-distill-fp16"
save_pipeline_fp16(pipe, SAVE_DIR)
print("GB:", round(sum(os.path.getsize(os.path.join(dp, f))
                       for dp, _, fs in os.walk(SAVE_DIR) for f in fs) / 1e9, 2))

# reload check (verifies dtypes survive the round-trip)
tr2 = WanTransformer3DModel.from_pretrained(SAVE_DIR, subfolder="transformer",
                                            torch_dtype=torch.float16, low_cpu_mem_usage=True)
vae2 = AutoencoderKLWan.from_pretrained(SAVE_DIR, subfolder="vae",
                                        torch_dtype=torch.float16, low_cpu_mem_usage=True)
vae2.use_tiling = False
import collections
print("reload dtypes:", dict(collections.Counter(str(p.dtype) for p in tr2.parameters())), "vae:", vae2.dtype)
del tr2, vae2, pipe, transformer, text_encoder, tokenizer, vae
gc.collect(); torch.cuda.empty_cache()
```

Push and wait:

```bash
kaggle kernels push -p my_model_kernel -t 1800 --accelerator NvidiaTeslaT4
kaggle kernels status YOUR_KAGGLE_USERNAME/wan-base-model
```

When COMPLETE, the output contains `wan2.1-t2v-1.3b-distill-fp16/` (~16.49 GB).
Leave the kernel there, private; it is your reusable model source.

## Step 2 - Use it from the studio

In a studio/film kernel add the model kernel as a source:

```json
"kernel_sources": ["YOUR_KAGGLE_USERNAME/wan-base-model"]
```

At run time it is mounted read-only under
`/kaggle/input/notebooks/YOUR_KAGGLE_USERNAME/wan-base-model/wan2.1-t2v-1.3b-distill-fp16`.
`find_model_dir()` finds it automatically; or pass `model_dir=` / `STUDIO_MODEL_DIR`
explicitly.

The studio's `worker.py` loads only `transformer` and `vae` from this folder and restores
the fp32 modules again (defensive, measured 95 fp32 params out of 825). `encode.py` loads
only `tokenizer` and `text_encoder`.

## Step 3 - Sampling details if you write your own inference code

```python
class WanDistillScheduler(FlowMatchEulerDiscreteScheduler):
    def set_timesteps(self, num_inference_steps=None, device=None, sigmas=None, mu=None, timesteps=None):
        n = int(num_inference_steps or 4)
        base = 1.0 - np.arange(n, dtype=np.float64) / n
        shift = float(self.config.shift)  # 5.0
        s = shift * base / (1.0 + (shift - 1.0) * base)
        self.timesteps = torch.tensor(s * self.config.num_train_timesteps, dtype=torch.float32, device=device)
        s_t = torch.tensor(s, dtype=torch.float32, device=device)
        self.sigmas = torch.cat([s_t, torch.zeros(1, dtype=torch.float32, device=device)])
        self.num_inference_steps = n
        self._step_index = None
        self._begin_index = None

sched = WanDistillScheduler()
pipe = WanPipeline(tokenizer=None, text_encoder=None, vae=vae, scheduler=sched, transformer=transformer)
# embeds: (1, 512, 4096) fp16 from prompt_embeds
out = pipe(prompt_embeds=embeds.cuda(), height=480, width=832, num_frames=49,
           guidance_scale=1.0, num_inference_steps=4,
           generator=torch.Generator("cpu").manual_seed(1234), output_type="np")
# out.frames[0]: (49, 480, 832, 3) float in [0,1] -> imageio at fps=16
```

Footprint measured on T4: ~7.8 GB VRAM peak per worker for 49 frames 832x480 fp16,
70-75 s per clip; 33 frames ~34 s per clip. Keep VAE tiling off for speed (untiled fp16
decode is ~5x faster than fp32 untiled); 16 GB VRAM is enough.

## Notes

- Both Hugging Face repos are public; no HF token is needed. Respect their model licenses
  and terms when publishing films.
- The reference kernel for the 10-minute film downloaded and built the model in 93.5 s,
  then encoded prompts, saved the pipeline and generated 94 clips in the same session.
  For repeated films, mount the saved kernel instead: cold read of the mounted pipeline
  costs ~3-6 min per session, far less than a full rebuild and always in sync with the
  studio's expected file layout.
- If you change the scheduler shift or steps, change them consistently in `worker.py`'s
  `WanDistillScheduler` and `configs`; the distilled checkpoint was trained for shift 5.0
  and very few steps (4).
