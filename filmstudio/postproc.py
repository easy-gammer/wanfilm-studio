import os
import sys
import json
import time
import argparse
import subprocess


def _done_state(raw, proc, sid):
    if os.path.exists(os.path.join(proc, sid + ".json")):
        return "proc"
    if os.path.exists(os.path.join(proc, sid + ".err")):
        return "err"
    if os.path.exists(os.path.join(raw, sid + ".fail.json")):
        return "fail"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wid", type=int, default=0)
    ap.add_argument("--work", default="/tmp/work")
    ap.add_argument("--plan", default="/tmp/work/filmplan.json")
    ap.add_argument("--stop", default="/tmp/work/STOP")
    ap.add_argument("--finish", default="/tmp/work/GEN_DONE")
    ap.add_argument("--deadline", type=float, default=0.0)
    ap.add_argument("--preset", default="fast")
    ap.add_argument("--crf", default="17")
    args = ap.parse_args()
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    raw = os.path.join(args.work, "clips", "raw")
    proc = os.path.join(args.work, "clips", "proc")
    locks = os.path.join(args.work, "clips", "locks")
    for d in (raw, proc, locks):
        os.makedirs(d, exist_ok=True)
    plan = json.load(open(args.plan))
    order = plan["order"]
    sf = plan["shot_frames"]
    nf_src = float(plan.get("num_frames", 49))
    native = float(plan.get("native_fps", 16))
    ow = int(plan.get("out_w", 1280))
    oh = int(plan.get("out_h", 720))
    grade = plan.get("grade", {}) or {}
    total_jobs = len(order)
    print(f"[p{args.wid}] postproc started, {total_jobs} clips, ffmpeg={ffmpeg}", flush=True)
    while True:
        if os.path.exists(args.stop):
            print(f"[p{args.wid}] STOP file present, exiting", flush=True)
            return
        if args.deadline and time.time() > args.deadline:
            print(f"[p{args.wid}] deadline reached, exiting", flush=True)
            return
        progressed = False
        for sid in order:
            if _done_state(raw, proc, sid):
                continue
            if os.path.exists(args.stop):
                print(f"[p{args.wid}] STOP file present, exiting", flush=True)
                return
            if args.deadline and time.time() > args.deadline:
                print(f"[p{args.wid}] deadline reached, exiting", flush=True)
                return
            raw_j = os.path.join(raw, sid + ".json")
            if not os.path.exists(raw_j):
                continue
            lock = os.path.join(locks, sid + ".lock")
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(fd)
            except FileExistsError:
                try:
                    if time.time() - os.path.getmtime(lock) > 900 and not _done_state(raw, proc, sid):
                        os.remove(lock)
                except Exception:
                    pass
                continue
            N = int(sf[sid])
            src = os.path.join(raw, sid + ".mp4")
            tmp_out = os.path.join(proc, sid + ".tmp.mp4")
            dst = os.path.join(proc, sid + ".mp4")
            t = time.time()
            f_inter = (N * native / nf_src) * 1.015 + 0.4
            pfac = f_inter / 24.0
            fps_arg = "%d/1000" % int(round(f_inter * 1000))
            base = "setpts=%.6f*PTS,fps=24,scale=%d:%d:flags=lanczos" % (pfac, ow, oh)
            gparts = [grade.get(k, "") for k in ("eq", "unsharp", "vignette")]
            gstr = ",".join(x for x in gparts if x)
            if gstr:
                gstr = "," + gstr
            vfs = [
                ("minterpolate=fps=%s:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=0," % fps_arg) + base + gstr + ",format=yuv420p",
                ("minterpolate=fps=%s:mi_mode=mci:mc_mode=aobmc:me_mode=bidir," % fps_arg) + base + ",format=yuv420p",
                base + ",format=yuv420p",
            ]
            vf_used = None
            last_err = ""
            for vi, vf in enumerate(vfs):
                cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", src, "-vf", vf,
                       "-frames:v", str(N), "-r", "24", "-an", "-c:v", "libx264", "-preset", args.preset,
                       "-crf", str(args.crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", tmp_out]
                try:
                    r = subprocess.run(cmd, capture_output=True, text=True)
                except Exception as ex:
                    last_err = "spawn: %r" % (ex,)
                    continue
                if r.returncode == 0 and os.path.exists(tmp_out) and os.path.getsize(tmp_out) > 1000:
                    vf_used = vi
                    break
                last_err = "rc=%s: %s" % (r.returncode, (r.stderr or "")[-500:])
                try:
                    if os.path.exists(tmp_out):
                        os.remove(tmp_out)
                except Exception:
                    pass
                if vi < len(vfs) - 1:
                    print(f"[p{args.wid}] filter level {vi} failed for {sid}, trying fallback: {last_err[:200]}", flush=True)
            try:
                if vf_used is None:
                    raise RuntimeError(last_err)
                os.replace(tmp_out, dst)
                meta = {"id": sid, "frames": N, "proc_s": round(time.time() - t, 1), "w": ow, "h": oh, "fps": 24, "ok": True, "vf_level": vf_used}
                with open(os.path.join(proc, sid + ".json.tmp"), "w") as f:
                    json.dump(meta, f)
                os.replace(os.path.join(proc, sid + ".json.tmp"), os.path.join(proc, sid + ".json"))
                try:
                    os.remove(lock)
                except Exception:
                    pass
                print(f"[p{args.wid}] OK {sid} {N}f {time.time()-t:.1f}s vf{vf_used}", flush=True)
                progressed = True
            except Exception as e:
                print(f"[p{args.wid}] ERR {sid}: {e!r}", flush=True)
                try:
                    if os.path.exists(tmp_out):
                        os.remove(tmp_out)
                except Exception:
                    pass
                with open(os.path.join(proc, sid + ".err"), "w") as f:
                    json.dump({"id": sid, "err": str(e)[-600:]}, f)
                try:
                    os.remove(lock)
                except Exception:
                    pass
                progressed = True
        done = sum(1 for sid in order if _done_state(raw, proc, sid))
        if os.path.exists(args.finish) and not progressed:
            print(f"[p{args.wid}] finish flagged, {done}/{total_jobs} resolved, exiting", flush=True)
            return
        if done >= total_jobs:
            print(f"[p{args.wid}] all {total_jobs} resolved, exiting", flush=True)
            return
        if not progressed:
            time.sleep(2.0)


if __name__ == "__main__":
    main()
