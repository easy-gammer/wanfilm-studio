import os
import sys
import gc
import json
import time
import hashlib
import argparse
import traceback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--work", default="/tmp/work")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--stop", default="/tmp/work/STOP")
    ap.add_argument("--deadline", type=float, default=0.0)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--num-frames", type=int, default=49)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--native-fps", type=int, default=16)
    ap.add_argument("--retries", type=int, default=2)
    args = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    import torch
    import numpy as np
    import imageio.v2 as imageio
    from diffusers import WanPipeline, AutoencoderKLWan, WanTransformer3DModel, FlowMatchEulerDiscreteScheduler

    class WanDistillScheduler(FlowMatchEulerDiscreteScheduler):
        def set_timesteps(self, num_inference_steps=None, device=None, sigmas=None, mu=None, timesteps=None):
            n = int(num_inference_steps or 4)
            base = 1.0 - np.arange(n, dtype=np.float64) / n
            shift = float(self.config.shift)
            s = shift * base / (1.0 + (shift - 1.0) * base)
            self.timesteps = torch.tensor(s * self.config.num_train_timesteps, dtype=torch.float32, device=device)
            s_t = torch.tensor(s, dtype=torch.float32, device=device)
            self.sigmas = torch.cat([s_t, torch.zeros(1, dtype=torch.float32, device=device)])
            self.num_inference_steps = n
            self._step_index = None
            self._begin_index = None
            return None

    raw_dir = os.path.join(args.work, "clips", "raw")
    os.makedirs(raw_dir, exist_ok=True)
    jobs = json.load(open(args.jobs))
    embeds = torch.load(os.path.join(args.work, "embeds.pt"), map_location="cpu", weights_only=True)
    print(f"[w{args.gpu}] jobs={len(jobs)} embeds={len(embeds)} torch={torch.__version__} dev={torch.cuda.get_device_name(0)}", flush=True)

    torch.backends.cuda.matmul.allow_tf32 = True
    t0 = time.time()
    transformer = WanTransformer3DModel.from_pretrained(args.model_dir, subfolder="transformer", torch_dtype=torch.float16, low_cpu_mem_usage=True)
    transformer.eval()
    vae = AutoencoderKLWan.from_pretrained(args.model_dir, subfolder="vae", torch_dtype=torch.float16, low_cpu_mem_usage=True)
    vae.eval()
    vae.use_tiling = False
    sched = WanDistillScheduler()
    pipe = WanPipeline(tokenizer=None, text_encoder=None, vae=vae, scheduler=sched, transformer=transformer)
    pipe.set_progress_bar_config(disable=True)
    tr = pipe.transformer
    tr.rope.float()
    tr.condition_embedder.time_embedder.float()
    tr.scale_shift_table.data = tr.scale_shift_table.data.float()
    for blk in tr.blocks:
        blk.scale_shift_table.data = blk.scale_shift_table.data.float()
        blk.norm1.float()
        blk.norm2.float()
        blk.norm3.float()
    pipe.transformer.to("cuda")
    pipe.vae.to("cuda")
    fp32n = sum(1 for p in pipe.transformer.parameters() if p.dtype == torch.float32)
    print(f"[w{args.gpu}] loaded in {time.time()-t0:.1f}s fp32_params={fp32n} vae_dtype={pipe.vae.dtype} tiling={pipe.vae.use_tiling} vram={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)
    if fp32n < 50:
        raise RuntimeError("transformer fp32 modules missing: %d" % fp32n)

    def seed_for(sid, attempt):
        h = int(hashlib.md5(sid.encode()).hexdigest()[:8], 16)
        return 10000 + (h % 90000) + attempt * 7919

    def qc(arr):
        a = arr.astype(np.float32)
        st = float(a.std())
        mn = float(a.mean())
        m = float(np.abs(np.diff(a[::3], axis=0)).mean())
        ok = bool(np.isfinite(a).all()) and st > 8.0 and 12.0 < mn < 243.0 and m > 0.25
        return ok, round(mn, 1), round(st, 1), round(m, 2)

    for sid in jobs:
        if os.path.exists(args.stop):
            print(f"[w{args.gpu}] STOP file present, exiting", flush=True)
            break
        if args.deadline and time.time() > args.deadline:
            print(f"[w{args.gpu}] deadline reached, exiting", flush=True)
            break
        meta_p = os.path.join(raw_dir, sid + ".json")
        fail_p = os.path.join(raw_dir, sid + ".fail.json")
        out_mp4 = os.path.join(raw_dir, sid + ".mp4")
        if os.path.exists(meta_p) or os.path.exists(fail_p):
            continue
        if sid not in embeds:
            print(f"[w{args.gpu}] no embed for {sid}", flush=True)
            with open(fail_p, "w") as f:
                json.dump({"id": sid, "ok": False, "err": "no embed"}, f)
            continue
        done = False
        for attempt in range(args.retries + 1):
            seed = seed_for(sid, attempt)
            gen = torch.Generator(device="cpu").manual_seed(seed)
            t = time.time()
            out = None
            try:
                embc = embeds[sid].to(device="cuda", dtype=torch.float16)
                with torch.no_grad():
                    out = pipe(prompt_embeds=embc, height=args.height, width=args.width, num_frames=args.num_frames,
                               guidance_scale=1.0, num_inference_steps=args.steps, generator=gen, output_type="np")
                torch.cuda.synchronize()
                dt = time.time() - t
                frames = out.frames[0]
                if isinstance(frames, np.ndarray):
                    arr = frames
                elif isinstance(frames, np.ndarray) or hasattr(frames, "__array__"):
                    arr = np.asarray(frames)
                else:
                    arr = np.stack([np.asarray(x) for x in frames])
                if arr.dtype != np.uint8:
                    arr = (np.clip(arr.astype(np.float32), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
                ok, mn, st, mo = qc(arr)
                peak = torch.cuda.max_memory_allocated() / 1e9
                torch.cuda.reset_peak_memory_stats()
                if ok:
                    tmp = os.path.join(raw_dir, sid + ".tmp.mp4")
                    imageio.mimwrite(tmp, list(arr), fps=args.native_fps, codec="libx264", quality=8, pixelformat="yuv420p", macro_block_size=1)
                    os.replace(tmp, out_mp4)
                    meta = {"id": sid, "ok": True, "attempt": attempt, "seed": seed, "frames": int(arr.shape[0]),
                            "h": int(arr.shape[1]), "w": int(arr.shape[2]), "gen_s": round(dt, 1),
                            "peak_gb": round(float(peak), 2), "mean": mn, "std": st, "motion": mo}
                    tmpj = meta_p + ".tmp"
                    with open(tmpj, "w") as f:
                        json.dump(meta, f)
                    os.replace(tmpj, meta_p)
                    print(f"[w{args.gpu}] OK {sid} a{attempt} {dt:.1f}s mean={mn} std={st} motion={mo} peak={peak:.2f}GB", flush=True)
                    done = True
                    break
                else:
                    print(f"[w{args.gpu}] QCfail {sid} a{attempt} {dt:.1f}s mean={mn} std={st} motion={mo}", flush=True)
            except Exception as e:
                traceback.print_exc()
                print(f"[w{args.gpu}] ERR {sid} a{attempt}: {e!r}", flush=True)
                torch.cuda.empty_cache()
                time.sleep(2)
            finally:
                del out
        if not done:
            with open(fail_p, "w") as f:
                json.dump({"id": sid, "ok": False}, f)
            print(f"[w{args.gpu}] FAILED {sid}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    print(f"[w{args.gpu}] worker done", flush=True)


if __name__ == "__main__":
    main()
