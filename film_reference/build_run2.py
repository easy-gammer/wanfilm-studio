import os
import json
import base64
import zlib

HOME = os.path.dirname(os.path.abspath(__file__))
FILM = os.path.join(HOME, "film")
OUT = os.path.join(HOME, "run2")
os.makedirs(OUT, exist_ok=True)

FILES = ["shots.py", "cards.py", "score.py", "filmplan.py", "worker.py", "postproc.py", "assemble.py"]
src_b64 = {}
for name in FILES:
    raw = open(os.path.join(FILM, name), "rb").read()
    src_b64[name] = base64.b64encode(zlib.compress(raw, 9)).decode()

r0 = r'''import os, sys, time, json, subprocess, shutil, glob
START_TS = time.time()
RESULTS = {"start_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())}
print("UTC start:", RESULTS["start_utc"])
def sh(cmd, tail=2500):
    print(f"\n$ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    out = ((r.stdout or "") + (r.stderr or ""))
    print(out[-tail:] if len(out) > tail else out, flush=True)
    return r
sh("date -u; nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv; nproc; free -g | head -2; df -h / /tmp /kaggle/working | tail -4")
print("/kaggle/working before:", os.listdir("/kaggle/working"))
for f in os.listdir("/kaggle/working"):
    p = os.path.join("/kaggle/working", f)
    try:
        if os.path.isdir(p): shutil.rmtree(p)
        else: os.remove(p)
    except Exception as e:
        print("clean fail", p, e)
print("/kaggle/working after:", os.listdir("/kaggle/working"))
for d in ("/tmp/work/clips/raw", "/tmp/work/clips/proc", "/tmp/work/film", "/tmp/work/logs"):
    os.makedirs(d, exist_ok=True)
sh("df -h / /tmp /kaggle/working | tail -4")
sh("python -c \"import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count())\"")
'''

r1 = r'''import time, sys, subprocess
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
print("import ok:", ok, "install time:", round(time.time() - t, 1))
RESULTS["install_s"] = round(time.time() - t, 1)
'''

r2 = r'''import os, sys, json, base64, zlib
SRC = __SRC__
DST = "/tmp/work/film"
os.makedirs(DST, exist_ok=True)
for name, b64 in SRC.items():
    data = zlib.decompress(base64.b64decode(b64))
    with open(os.path.join(DST, name), "wb") as f:
        f.write(data)
    print("wrote", name, len(data))
sys.path.insert(0, DST)
import shots, cards, filmplan, score
plan = filmplan.build_plan(shots)
json.dump(plan, open("/tmp/work/filmplan.json", "w"))
json.dump({s["id"]: s["prompt"] for s in shots.SHOTS}, open("/tmp/work/prompts.json", "w"))
marks = filmplan.marks_from_plan(plan)
print("shots:", len(shots.SHOTS), "order:", len(plan["order"]), "unique:", len(set(plan["order"])))
print("total frames:", plan["end"]["f0"] + plan["end"]["frames"], "clip frames min/max:", min(plan["shot_frames"].values()), max(plan["shot_frames"].values()))
print("title:", marks["title"], "end:", marks["end"])
for c in plan["chapters"]:
    print("ch", c["ch"], c["name"], "card@%.2fs" % (c["card"]["f0"] / 24.0), "end@%.2fs" % (c["f1"] / 24.0), "clips", len(c["clips"]))
RESULTS["plan_ok"] = True
print("PLAN_OK", flush=True)
'''

r3 = r'''import os, time, gc, json, shutil, collections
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
base_dir = snapshot_download(BASE, allow_patterns=["model_index.json", "scheduler/*", "tokenizer/*", "text_encoder/*", "vae/*", "transformer/config.json"])
print("base downloaded in", round(time.time() - t, 1), "s ->", base_dir, flush=True)
t = time.time()
pt_path = hf_hub_download(DISTILL, "model_iter6000.pt")
print("distill downloaded in", round(time.time() - t, 1), "s ->", pt_path, flush=True)

t0 = time.time()
tokenizer = AutoTokenizer.from_pretrained(base_dir, subfolder="tokenizer")
text_encoder = UMT5EncoderModel.from_pretrained(base_dir, subfolder="text_encoder", torch_dtype=torch.float16, low_cpu_mem_usage=True)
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
transformer.rope.float()
transformer.condition_embedder.time_embedder.to(torch.float32)
transformer.scale_shift_table.data = transformer.scale_shift_table.data.float()
for blk in transformer.blocks:
    blk.scale_shift_table.data = blk.scale_shift_table.data.float()
    blk.norm1.float(); blk.norm2.float(); blk.norm3.float()
scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=5.0, use_dynamic_shifting=False)
pipe = WanPipeline(vae=vae, text_encoder=text_encoder, tokenizer=tokenizer, transformer=transformer, scheduler=scheduler)
pipe.vae.use_tiling = False
pipe.set_progress_bar_config(disable=True)
print("pipeline built in", round(time.time() - t0, 1), "s", flush=True)
print("transformer dtypes:", dict(collections.Counter(str(p.dtype) for p in pipe.transformer.parameters())))
print("vae dtype:", pipe.vae.dtype, "tiling:", pipe.vae.use_tiling, "text encoder:", pipe.text_encoder.dtype, flush=True)
RESULTS["build_s"] = round(time.time() - t0, 1)
t = time.time()
shutil.rmtree("/tmp/hf_cache", ignore_errors=True)
print("HF cache deleted in", round(time.time() - t, 1), "s; free GB /tmp:", round(shutil.disk_usage("/tmp").free / 1e9, 1), flush=True)
'''

r4 = r'''import time, os, torch
def encode_prompts(pipe, prompts, batch_size=8, max_len=512):
    pipe.text_encoder.to("cuda")
    torch.cuda.empty_cache()
    outs = []
    t0 = time.time()
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        with torch.no_grad():
            e = pipe._get_t5_prompt_embeds(prompt=batch, num_videos_per_prompt=1, max_sequence_length=max_len,
                                           device=torch.device("cuda"), dtype=torch.float16)
        if not torch.isfinite(e).all():
            raise RuntimeError("non-finite prompt embedding at batch %d" % i)
        e = e.detach().to("cpu", dtype=torch.float16)
        for k in range(len(batch)):
            outs.append(e[k:k + 1].clone())
        print("encoded", min(i + batch_size, len(prompts)), "/", len(prompts), round(time.time() - t0, 1), "s", flush=True)
    pipe.text_encoder.to("cpu")
    torch.cuda.empty_cache()
    return outs

prompts = json.load(open("/tmp/work/prompts.json"))
ids = plan["order"]
assert set(ids) == set(prompts.keys()) and len(ids) == 94
outs = encode_prompts(pipe, [prompts[sid] for sid in ids], batch_size=8)
embeds = {sid: outs[i] for i, sid in enumerate(ids)}
faces = sum(int(torch.isfinite(v).all()) for v in embeds.values())
print("embeds:", len(embeds), "finite:", faces, "shape:", tuple(outs[0].shape), "dtype:", outs[0].dtype, flush=True)
torch.save(embeds, "/tmp/work/embeds.pt")
print("saved /tmp/work/embeds.pt MB:", round(os.path.getsize("/tmp/work/embeds.pt") / 1e6, 1), flush=True)
RESULTS["encode_s"] = round(time.time() - START_TS, 1)
'''

r5 = r'''import os, time, json, shutil, gc, torch
from diffusers import WanPipeline, WanTransformer3DModel, AutoencoderKLWan, FlowMatchEulerDiscreteScheduler
import diffusers

def save_pipeline_fp16(pipe, save_dir):
    if os.path.exists(save_dir):
        shutil.rmtree(save_dir)
    os.makedirs(save_dir)
    t0 = time.time()
    pipe.tokenizer.save_pretrained(os.path.join(save_dir, "tokenizer"))
    pipe.text_encoder.save_pretrained(os.path.join(save_dir, "text_encoder"), max_shard_size="3GB", safe_serialization=True)
    print("  tokenizer + text_encoder saved", round(time.time() - t0, 1), flush=True)
    pipe.transformer.save_pretrained(os.path.join(save_dir, "transformer"), max_shard_size="3GB", safe_serialization=True)
    print("  transformer saved", round(time.time() - t0, 1), flush=True)
    pipe.vae.save_pretrained(os.path.join(save_dir, "vae"), safe_serialization=True)
    sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=5.0, use_dynamic_shifting=False)
    sched.save_pretrained(os.path.join(save_dir, "scheduler"))
    model_index = {
        "_class_name": "WanPipeline",
        "_diffusers_version": diffusers.__version__,
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
        "text_encoder": ["transformers", "UMT5EncoderModel"],
        "tokenizer": ["transformers", "T5TokenizerFast"],
        "transformer": ["diffusers", "WanTransformer3DModel"],
        "vae": ["diffusers", "AutoencoderKLWan"],
    }
    with open(os.path.join(save_dir, "model_index.json"), "w") as f:
        json.dump(model_index, f, indent=2)
    print("saved pipeline to", save_dir, "in", round(time.time() - t0, 1), "s", flush=True)

SAVE_DIR = "/kaggle/working/wan2.1-t2v-1.3b-distill-fp16"
t = time.time()
save_pipeline_fp16(pipe, SAVE_DIR)
RESULTS["save_s"] = round(time.time() - t, 1)
r = shutil.disk_usage("/kaggle/working")
print("saved size GB:", round(sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(SAVE_DIR) for f in fs) / 1e9, 2), "free GB:", round(r.free / 1e9, 2), flush=True)

t = time.time()
tr2 = WanTransformer3DModel.from_pretrained(SAVE_DIR, subfolder="transformer", torch_dtype=torch.float16, low_cpu_mem_usage=True)
vae2 = AutoencoderKLWan.from_pretrained(SAVE_DIR, subfolder="vae", torch_dtype=torch.float16, low_cpu_mem_usage=True)
vae2.use_tiling = False
import collections
print("reload check in", round(time.time() - t, 1), "s; transformer dtypes:", dict(collections.Counter(str(p.dtype) for p in tr2.parameters())), "vae:", vae2.dtype, flush=True)
del tr2, vae2
del pipe, transformer, text_encoder, tokenizer, vae
gc.collect()
torch.cuda.empty_cache()
r = shutil.disk_usage("/kaggle/working")
print("after cleanup free GB /kaggle/working:", round(r.free / 1e9, 2), "free GB /tmp:", round(shutil.disk_usage("/tmp").free / 1e9, 2), flush=True)
'''

r6 = r'''import os, sys, json, time, glob, subprocess, torch
WORK = "/tmp/work"; FILM = "/tmp/work/film"
plan = json.load(open(f"{WORK}/filmplan.json"))
order = plan["order"]
raw = f"{WORK}/clips/raw"; proc = f"{WORK}/clips/proc"; logs = f"{WORK}/logs"
for d in (raw, proc, logs, f"{WORK}/jobs"):
    os.makedirs(d, exist_ok=True)
stop = f"{WORK}/STOP"; finish = f"{WORK}/GEN_DONE"
for f in (stop, finish):
    if os.path.exists(f):
        os.remove(f)
ngpu = max(1, min(2, torch.cuda.device_count()))
deadline = START_TS + 9000.0
print("ngpu", ngpu, "deadline in", round(deadline - time.time(), 0), "s", flush=True)
job_lists = [order[g::ngpu] for g in range(ngpu)]
workers = {}

def remaining(g, ids):
    out = []
    for sid in ids:
        if not (os.path.exists(f"{raw}/{sid}.json") or os.path.exists(f"{raw}/{sid}.fail.json")):
            out.append(sid)
    return out

def launch_worker(g):
    rem = remaining(g, job_lists[g])
    jf = f"{WORK}/jobs/jobs_{g}.json"
    json.dump(rem, open(jf, "w"))
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(g)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    lf = open(f"{logs}/worker_{g}_{int(time.time())}.log", "w")
    p = subprocess.Popen([sys.executable, f"{FILM}/worker.py", "--gpu", str(g), "--jobs", jf, "--work", WORK,
                          "--model-dir", "/kaggle/working/wan2.1-t2v-1.3b-distill-fp16", "--stop", stop,
                          "--deadline", str(deadline)], stdout=lf, stderr=subprocess.STDOUT, env=env)
    rl = workers.get(g, {}).get("relaunches", 0)
    workers[g] = {"p": p, "lf": lf, "relaunches": rl, "n_jobs": len(rem)}
    print(f"launched worker gpu{g} pid={p.pid} jobs={len(rem)}", flush=True)

for g in range(ngpu):
    launch_worker(g)
post = []
for k in range(3):
    lf = open(f"{logs}/postproc_{k}.log", "w")
    p = subprocess.Popen([sys.executable, f"{FILM}/postproc.py", "--wid", str(k), "--work", WORK, "--plan", f"{WORK}/filmplan.json",
                          "--stop", stop, "--finish", finish, "--deadline", str(deadline)], stdout=lf, stderr=subprocess.STDOUT)
    post.append((p, lf))

def counts():
    r = glob.glob(f"{raw}/*.json"); f = glob.glob(f"{raw}/*.fail.json")
    pr = glob.glob(f"{proc}/*.json"); pe = glob.glob(f"{proc}/*.err")
    return len(r) - len(f), len(f), len(pr), len(pe)

t0 = time.time()
while True:
    ok, fail, okp, errp = counts()
    alive = [g for g in range(ngpu) if workers[g]["p"].poll() is None]
    print(f"[{time.time()-t0:6.0f}s] raw_ok={ok} fail={fail} proc_ok={okp} proc_err={errp} workers_alive={alive} left={len(order)-ok-fail}", flush=True)
    if ok + fail >= len(order):
        break
    if time.time() > deadline or os.path.exists(stop):
        print("deadline/stop reached; signaling workers", flush=True)
        if not os.path.exists(stop):
            open(stop, "w").write("1")
        for g in range(ngpu):
            try:
                workers[g]["p"].wait(timeout=120)
            except Exception:
                workers[g]["p"].kill()
        break
    if not alive:
        any_launch = False
        for g in range(ngpu):
            w = workers[g]
            if w["p"].poll() is not None:
                rem = remaining(g, job_lists[g])
                if rem and time.time() < deadline - 300 and w["relaunches"] < 2:
                    print(f"worker gpu{g} exited rc={w['p'].returncode} with {len(rem)} left -> relaunch", flush=True)
                    w["relaunches"] += 1
                    launch_worker(g)
                    any_launch = True
        if not any_launch:
            print("all workers exited and no relaunch possible; breaking", flush=True)
            break
    time.sleep(30)
for g in range(ngpu):
    try:
        workers[g]["p"].wait(timeout=180)
    except Exception:
        workers[g]["p"].kill()
open(finish, "w").write("1")
print("generation loop ended; counts:", counts(), flush=True)
t1 = time.time()
while any(p.poll() is None for p, _ in post):
    ok, fail, okp, errp = counts()
    print(f"postproc waiting [{time.time()-t1:.0f}s] proc_ok={okp} proc_err={errp} raw_fail={fail}", flush=True)
    if time.time() - t1 > 1800:
        print("postproc wait timeout; killing", flush=True)
        for p, _ in post:
            if p.poll() is None:
                p.kill()
        break
    time.sleep(15)
for p, lf in post:
    try:
        lf.close()
    except Exception:
        pass
for g in range(ngpu):
    try:
        workers[g]["lf"].close()
    except Exception:
        pass
ok, fail, okp, errp = counts()
print("FINAL_COUNTS raw_ok=%d raw_fail=%d proc_ok=%d proc_err=%d total=%d" % (ok, fail, okp, errp, len(order)), flush=True)
RESULTS["gen_counts"] = {"raw_ok": ok, "raw_fail": fail, "proc_ok": okp, "proc_err": errp, "total": len(order), "ngpu": ngpu}
RESULTS["gen_wall_s"] = round(time.time() - t0, 1)
for fn in sorted(glob.glob(f"{logs}/worker_*.log")) + sorted(glob.glob(f"{logs}/postproc_*.log")):
    lines = open(fn, errors="replace").read().splitlines()
    print("---- tail", os.path.basename(fn))
    print("\n".join(lines[-8:]), flush=True)
'''

r7 = r'''import subprocess, sys, time, os
WORK = "/tmp/work"; FILM = "/tmp/work/film"
log = f"{WORK}/assemble.log"
t0 = time.time()
rc = None
try:
    with open(log, "w") as lf:
        p = subprocess.Popen([sys.executable, f"{FILM}/assemble.py", "--work", WORK, "--outdir", "/kaggle/working"], stdout=lf, stderr=subprocess.STDOUT)
        while p.poll() is None:
            if time.time() - t0 > 2700:
                p.kill()
                print("assemble timeout, killed", flush=True)
                break
            time.sleep(20)
            print(f"assemble running {time.time()-t0:.0f}s", flush=True)
        rc = p.poll()
except Exception as e:
    print("assemble launch error:", repr(e), flush=True)
print("assemble rc", rc, "in", round(time.time() - t0, 1), "s", flush=True)
if os.path.exists(log):
    lines = open(log, errors="replace").read().splitlines()
    print("\n".join(lines[-60:]))
RESULTS["assemble_rc"] = rc
RESULTS["assemble_s"] = round(time.time() - t0, 1)
'''

r8 = r'''import os, json, glob, shutil
OUT = "/kaggle/working"; WORK = "/tmp/work"
files = []
for f in sorted(glob.glob(f"{OUT}/*")):
    if os.path.isdir(f):
        sz = sum(os.path.getsize(os.path.join(r, x)) for r, _, fs in os.walk(f) for x in fs)
    else:
        sz = os.path.getsize(f)
    files.append((os.path.basename(f), sz))
for n, sz in files:
    print(f"{n:48s} {sz/1e6:10.1f} MB")
summ = {}
if os.path.exists(f"{OUT}/run2_assemble_summary.json"):
    summ = json.load(open(f"{OUT}/run2_assemble_summary.json"))
    keys = ("duration_s", "frames", "size_mb", "audio", "clips_ready", "clips_missing", "end_card_frames", "assemble_s", "score")
    print("FINAL SUMMARY:", json.dumps({k: summ[k] for k in keys if k in summ}, indent=1))
ld = f"{OUT}/logs"
os.makedirs(ld, exist_ok=True)
for f in glob.glob(f"{WORK}/logs/*") + [f"{WORK}/assemble.log"]:
    if os.path.exists(f):
        try:
            shutil.copyfile(f, os.path.join(ld, os.path.basename(f)))
        except Exception as e:
            print("log copy fail", f, e)
RESULTS.update({"total_s": round(time.time() - START_TS, 1), "files": [(n, round(sz / 1e6, 1)) for n, sz in files],
                "final_present": os.path.exists(f"{OUT}/warrior_war_10min.mp4"),
                "score": summ.get("score"), "final_duration_s": summ.get("duration_s"), "final_frames": summ.get("frames")})
json.dump(RESULTS, open(f"{OUT}/run2_summary.json", "w"), indent=2)
print("RESULTS:", json.dumps(RESULTS)[:3000])
print("RUN2_ALL_DONE", flush=True)
'''

r2 = r2.replace("__SRC__", json.dumps(src_b64))
cells = [r0, r1, r2, r3, r4, r5, r6, r7, r8]
nb_cells = []
for i, src in enumerate(cells):
    lines = src.splitlines(keepends=True)
    nb_cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines})
nb = {"cells": nb_cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                      "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 4}
with open(os.path.join(OUT, "ten-minute-film.ipynb"), "w") as f:
    json.dump(nb, f, indent=1)
meta = {
    "id": "YOUR_KAGGLE_USERNAME/ten-minute-film",
    "title": "ten-minute-film",
    "code_file": "ten-minute-film.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": True,
    "keywords": [],
    "dataset_sources": [],
    "kernel_sources": [],
    "competition_sources": [],
    "model_sources": [],
    "machine_shape": "NvidiaTeslaT4",
}
with open(os.path.join(OUT, "kernel-metadata.template.json"), "w") as f:
    json.dump(meta, f, indent=2)
print("notebook written:", os.path.getsize(os.path.join(OUT, "ten-minute-film.ipynb")), "bytes,", len(nb_cells), "cells")
print("next: cp film_reference/run2/kernel-metadata.template.json film_reference/run2/kernel-metadata.json")
print("      edit id/title to YOUR_KAGGLE_USERNAME/ten-minute-film, then: kaggle kernels push -p film_reference/run2 -t 14400 --accelerator NvidiaTeslaT4")
for i, src in enumerate(cells):
    print("cell", i, len(src), "chars")
