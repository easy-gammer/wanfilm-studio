import os
import json
import io
import zipfile
import base64

TOOLS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TOOLS)
OUT = os.path.join(ROOT, "notebooks")
os.makedirs(OUT, exist_ok=True)

buf = io.BytesIO()
n_files = 0
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    z.write(os.path.join(ROOT, "README.md"), "README.md")
    n_files += 1
    for sub in ("filmstudio", "configs"):
        d = os.path.join(ROOT, sub)
        for fn in sorted(os.listdir(d)):
            if not (fn.endswith(".py") or fn.endswith(".json")):
                continue
            z.write(os.path.join(d, fn), sub + "/" + fn)
            n_files += 1
payload = base64.b64encode(buf.getvalue()).decode()
print("studio files:", n_files, "zip bytes:", len(buf.getvalue()), "b64 chars:", len(payload))

c1 = r'''import os, sys, time, json, glob, subprocess, shutil
START = time.time()
print("UTC start:", time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), flush=True)

def sh(cmd, tail=2500):
    print(f"\n$ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    out = ((r.stdout or "") + (r.stderr or ""))
    print(out[-tail:] if len(out) > tail else out, flush=True)
    return r

sh("nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv; nproc; free -g | head -2; df -h / /tmp /kaggle/working | tail -4")
print("/kaggle/input:", os.listdir("/kaggle/input") if os.path.isdir("/kaggle/input") else "MISSING", flush=True)
for d in ("/tmp/work", "/kaggle/working"):
    os.makedirs(d, exist_ok=True)
if os.path.isdir("/kaggle/input"):
    sh("ls -la /kaggle/input; ls -la /kaggle/input/* | head -40", tail=4000)

MODEL_DIR = os.environ.get("STUDIO_MODEL_DIR", "")
if not MODEL_DIR:
    for root, dirs, files in os.walk("/kaggle/input"):
        if ("model_index.json" in files and os.path.isfile(os.path.join(root, "transformer", "config.json"))
                and os.path.isdir(os.path.join(root, "text_encoder")) and os.path.isdir(os.path.join(root, "vae"))):
            MODEL_DIR = root
            break
print("MODEL_DIR =", MODEL_DIR, flush=True)
if not MODEL_DIR:
    raise RuntimeError("saved fp16 pipeline not found under /kaggle/input - attach your saved-model kernel via kernel_sources (see docs/KAGGLE_SETUP.md) or set STUDIO_MODEL_DIR")
'''

c2 = r'''import time, sys, subprocess
t = time.time()

def run(cmd, tail=1200):
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print((r.stdout or "")[-tail:])
    print((r.stderr or "")[-tail:])
    print("rc =", r.returncode, flush=True)
    return r.returncode

run("pip install -q -U pip 2>&1 | tail -2")
run("pip install -q -U diffusers transformers accelerate safetensors hf_transfer imageio imageio-ffmpeg ftfy sentencepiece protobuf 2>&1 | tail -3")

def check():
    code = ("import diffusers, transformers, accelerate, torch, imageio, imageio_ffmpeg; "
            "from diffusers import WanPipeline, WanTransformer3DModel, AutoencoderKLWan, FlowMatchEulerDiscreteScheduler; "
            "print('OK', diffusers.__version__, transformers.__version__, accelerate.__version__, torch.__version__)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    print((r.stdout or "").strip())
    if r.returncode != 0:
        print((r.stderr or "")[-1500:])
    return r.returncode == 0

ok = check()
if not ok:
    run("pip install -q git+https://github.com/huggingface/diffusers.git 2>&1 | tail -3")
    ok = check()
print("import ok:", ok, "install time:", round(time.time() - t, 1), flush=True)
if not ok:
    raise RuntimeError("dependency install failed")
'''

c3 = r'''import os, sys, base64, io, zipfile, time
t = time.time()
ZIP_B64 = "__PAYLOAD__"
DST = "/tmp/work/studio"
os.makedirs(DST, exist_ok=True)
raw = base64.b64decode(ZIP_B64)
with zipfile.ZipFile(io.BytesIO(raw)) as z:
    z.extractall(DST)
    names = z.namelist()
print("studio extracted:", len(names), "files in %.2fs" % (time.time() - t), flush=True)
for n in sorted(names):
    print("  ", n)
sys.path.insert(0, DST)
import filmstudio
from filmstudio import engine as EN
print("filmstudio version", filmstudio.__version__, "loaded from", filmstudio.__file__, flush=True)
'''

c4 = r'''import sys, time, json
sys.path.insert(0, "/tmp/work/studio")
from filmstudio import engine as EN
from filmstudio.run import Studio
cfg = EN.load_config("/tmp/work/studio/configs/demo_the_last_ember.json")
print("config title:", cfg["meta"]["title"], "quality:", cfg["quality"], flush=True)
st = Studio(cfg, work="/tmp/work/demo", model_dir=MODEL_DIR, outdir="/kaggle/working", ngpu=2)
RESULT = st.run_all(deadline_hours=1.5, crf="17", par=2, postproc_n=3)
print("DEMO_RESULT", json.dumps(RESULT), flush=True)
'''

c5 = r'''import os, sys, json, time, shutil, zipfile, subprocess, glob
t = time.time()
summ = {}
p = "/kaggle/working/assemble_summary.json"
if os.path.exists(p):
    summ = json.load(open(p))
print("summary keys:", sorted(summ.keys()), flush=True)
print("frames:", summ.get("frames"), "duration:", summ.get("duration_s"), "audio:", summ.get("audio"), "clips:", summ.get("clips_ready"), "/", summ.get("clips_planned"), flush=True)
problems = []
if summ.get("frames") != 1540:
    problems.append("frames %r != 1540" % summ.get("frames"))
if not summ.get("audio"):
    problems.append("no audio")
if summ.get("clips_ready") != 8:
    problems.append("clips_ready %r != 8" % summ.get("clips_ready"))
final = "/kaggle/working/the_last_ember.mp4"
if not os.path.exists(final) or os.path.getsize(final) < 5_000_000:
    problems.append("final mp4 missing or too small")
else:
    sz = os.path.getsize(final)
    print("final size MB:", round(sz / 1e6, 2), flush=True)
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    r = subprocess.run([ff, "-hide_banner", "-i", final], capture_output=True, text=True)
    info = r.stderr
    print(info[-1400:], flush=True)
    if "Audio: aac" not in info:
        problems.append("ffmpeg probe: no aac audio")
    if "Video: h264" not in info:
        problems.append("ffmpeg probe: no h264 video")

src_logs = "/tmp/work/demo/logs"
dst_logs = "/kaggle/working/logs"
if os.path.isdir(src_logs):
    if os.path.isdir(dst_logs):
        shutil.rmtree(dst_logs)
    shutil.copytree(src_logs, dst_logs)
    print("logs copied:", sorted(os.listdir(dst_logs)), flush=True)

zp = "/kaggle/working/wan_film_studio.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for root, dirs, files in os.walk("/tmp/work/studio"):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for fn in sorted(files):
            if fn.endswith(".pyc"):
                continue
            full = os.path.join(root, fn)
            z.write(full, os.path.join("wan_film_studio", os.path.relpath(full, "/tmp/work/studio")))
shutil.copyfile("/tmp/work/studio/README.md", "/kaggle/working/WAN_FILM_STUDIO.md")
print("studio zip MB:", round(os.path.getsize(zp) / 1e6, 3), flush=True)

out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
       "total_notebook_s": round(time.time() - START, 1),
       "model_dir": MODEL_DIR,
       "demo": RESULT if "RESULT" in globals() else None,
       "problems": problems,
       "files": sorted(os.listdir("/kaggle/working"))}
with open("/kaggle/working/studio_summary.json", "w") as f:
    json.dump(out, f, indent=2)
print("FILES:", out["files"], flush=True)
print("PROBLEMS:", problems, flush=True)
if problems:
    raise RuntimeError("QA problems: %s" % problems)
print("STUDIO_DONE", json.dumps({"total_s": out["total_notebook_s"]}), flush=True)
'''

def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}

def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.splitlines(keepends=True)}

cells = [
    md("# Wan Film Studio\n\nReusable JSON-config film pipeline built on Wan 2.1 T2V 1.3B Distill (2x T4).\n\nThis notebook mounts your previously saved fp16 pipeline (see `docs/KAGGLE_SETUP.md` for `kernel_sources`), installs the studio package into `/tmp/work/studio`, renders the 64-second demo film **THE LAST EMBER** (2 chapters x 4 shots) end-to-end (encode -> generate -> postproc -> assemble), and writes `wan_film_studio.zip`, the demo film, poster, contact sheet, README and logs to `/kaggle/working`.\n\nTo make your own film: copy a config (see `configs/demo_the_last_ember.json` or `configs/warriors_oath.json`), edit prompts/chapters/music, and run `Studio(...).run_all()`."),
    code(c1),
    code(c2),
    code(c3.replace("__PAYLOAD__", payload)),
    code(c4),
    code(c5),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python", "version": "3.11"}},
      "nbformat": 4, "nbformat_minor": 5}
with open(os.path.join(OUT, "wan-film-studio.ipynb"), "w") as f:
    json.dump(nb, f)
meta = {
    "id": "YOUR_KAGGLE_USERNAME/wan-film-studio",
    "title": "wan-film-studio",
    "code_file": "wan-film-studio.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": True,
    "keywords": [],
    "dataset_sources": [],
    "kernel_sources": ["YOUR_KAGGLE_USERNAME/wan-base-model"],
    "competition_sources": [],
    "model_sources": [],
    "machine_shape": "NvidiaTeslaT4",
}
with open(os.path.join(OUT, "kernel-metadata.template.json"), "w") as f:
    json.dump(meta, f, indent=2)
print("wrote", OUT)
print("next: cp notebooks/kernel-metadata.template.json notebooks/kernel-metadata.json, replace YOUR_KAGGLE_USERNAME, then: kaggle kernels push -p notebooks -t 7200 --accelerator NvidiaTeslaT4")
