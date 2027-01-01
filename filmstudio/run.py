import os
import sys
import json
import time
import glob
import shutil
import argparse
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import engine as EN


def find_model_dir(extra=None):
    roots = []
    if extra:
        roots.append(extra)
    roots += ["/kaggle/input", "/kaggle/working"]
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            if dirpath.count(os.sep) - root.count(os.sep) > 5:
                dirnames[:] = []
                continue
            if ("model_index.json" in filenames and os.path.isfile(os.path.join(dirpath, "transformer", "config.json"))
                    and os.path.isdir(os.path.join(dirpath, "text_encoder"))
                    and os.path.isdir(os.path.join(dirpath, "vae"))):
                return dirpath
    return None


def _count_ok(dirpath):
    n = 0
    for p in glob.glob(os.path.join(dirpath, "*.json")):
        try:
            m = json.load(open(p))
            if m.get("ok", True):
                n += 1
        except Exception:
            pass
    return n


class Studio:
    def __init__(self, cfg, work="/tmp/work", model_dir=None, outdir="/kaggle/working",
                 ngpu=2, log_dir=None, seed_base=10000):
        self.cfg = EN.load_config(cfg)
        self.plan, self.prompts = EN.build_plan(self.cfg)
        self.work = work
        self.model_dir = model_dir
        self.outdir = outdir
        self.ngpu = int(ngpu)
        self.seed_base = int(seed_base)
        os.makedirs(work, exist_ok=True)
        os.makedirs(os.path.join(work, "logs"), exist_ok=True)
        for sub in ("clips/raw", "clips/proc", "cards", "segments"):
            os.makedirs(os.path.join(work, sub), exist_ok=True)
        self.log_dir = log_dir or os.path.join(work, "logs")
        os.makedirs(self.log_dir, exist_ok=True)
        with open(os.path.join(work, "filmplan.json"), "w") as f:
            json.dump(self.plan, f, indent=1)
        with open(os.path.join(work, "prompts.json"), "w") as f:
            json.dump(self.prompts, f, indent=1)
        est = EN.estimate_minutes(self.plan, self.ngpu)
        print("[studio] %s | clips=%d film=%.1fs (%.2f min) | est gen=%.1f min asm=%.1f min total=%.1f min (%.1fs/clip @%d GPU)" % (
            self.plan["meta"].get("title"), est["clips"], est["film_seconds"], est["film_seconds"] / 60.0,
            est["gen_min"], est["assemble_min"], est["total_min"], est["seconds_per_clip"], self.ngpu), flush=True)

    def encode(self):
        import encode as ENC
        out_path = os.path.join(self.work, "embeds.pt")
        emb = ENC.load_or_encode_prompts(self.prompts, self.model_dir, out_path,
                                         log=lambda s: print("[encode] " + s, flush=True))
        return out_path

    def _split_jobs(self):
        order = self.plan["order"]
        files = []
        for g in range(self.ngpu):
            js = order[g::self.ngpu]
            p = os.path.join(self.work, "jobs_g%d.json" % g)
            with open(p, "w") as f:
                json.dump(js, f)
            files.append(p)
        return files

    def generate(self, deadline_hours=4.5, max_relaunch=2, postproc_n=3, poll_s=20):
        t0 = time.time()
        deadline = t0 + float(deadline_hours) * 3600.0
        job_files = self._split_jobs()
        worker_py = os.path.join(HERE, "worker.py")
        post_py = os.path.join(HERE, "postproc.py")
        plan_path = os.path.join(self.work, "filmplan.json")
        stop = os.path.join(self.work, "STOP")
        done = os.path.join(self.work, "GEN_DONE")
        for p in (stop, done):
            if os.path.exists(p):
                os.remove(p)
        v = self.plan
        logs = {}

        def spawn_worker(g):
            lf = open(os.path.join(self.log_dir, "worker_g%d.log" % g), "w")
            cmd = [sys.executable, "-u", worker_py, "--gpu", str(g), "--jobs", job_files[g],
                   "--work", self.work, "--model-dir", self.model_dir, "--stop", stop,
                   "--deadline", "%.1f" % deadline, "--height", str(v["height"]), "--width", str(v["width"]),
                   "--num-frames", str(v["num_frames"]), "--steps", str(v["steps"]),
                   "--native-fps", str(int(v["native_fps"]))]
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
            print("[studio] worker g%d started pid=%d jobs=%d" % (g, p.pid, len(json.load(open(job_files[g])))), flush=True)
            return p, lf

        def spawn_post(wid):
            lf = open(os.path.join(self.log_dir, "postproc_%d.log" % wid), "w")
            cmd = [sys.executable, "-u", post_py, "--wid", str(wid), "--work", self.work, "--plan", plan_path,
                   "--stop", stop, "--finish", done, "--deadline", "%.1f" % (deadline + 900)]
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
            return p, lf

        workers = {g: spawn_worker(g) for g in range(self.ngpu)}
        posts = [spawn_post(i) for i in range(int(postproc_n))]
        relaunch = {g: 0 for g in range(self.ngpu)}
        raw_dir = os.path.join(self.work, "clips", "raw")
        proc_dir = os.path.join(self.work, "clips", "proc")
        total = len(self.plan["order"])
        last_print = 0.0
        stop_file = stop
        wlog = {g: os.path.join(self.log_dir, "worker_g%d.log" % g) for g in range(self.ngpu)}

        def tail(path, n=8):
            try:
                lines = open(path).read().strip().splitlines()
                return lines[-n:]
            except Exception:
                return []

        def unresolved():
            out_ = []
            for sid in self.plan["order"]:
                if os.path.exists(os.path.join(raw_dir, sid + ".json")):
                    continue
                if os.path.exists(os.path.join(raw_dir, sid + ".fail.json")):
                    continue
                out_.append(sid)
            return out_

        while True:
            raw_ok = _count_ok(raw_dir)
            proc_ok = _count_ok(proc_dir)
            alive_w = [g for g, (p, lf) in workers.items() if p.poll() is None]
            now = time.time()
            need = unresolved()
            if now - last_print >= poll_s or raw_ok >= total or not need:
                print("[studio] %4.0fs gen %d/%d proc %d/%d gpualive=%s need=%d" % (
                    now - t0, raw_ok, total, proc_ok, total, alive_w, len(need)), flush=True)
                last_print = now
            if raw_ok >= total or not need:
                break
            if now > deadline:
                print("[studio] deadline reached; stopping workers", flush=True)
                open(stop_file, "w").write("stop\n")
                break
            launched = False
            for g in range(self.ngpu):
                p, lf = workers[g]
                if p.poll() is not None:
                    gneed = [sid for sid in json.load(open(job_files[g])) if sid in need]
                    if gneed and relaunch[g] < max_relaunch and now < deadline:
                        relaunch[g] += 1
                        print("[studio] worker g%d exited rc=%s with %d raw missing -> relaunch %d" % (
                            g, p.returncode, len(gneed), relaunch[g]), flush=True)
                        for ln in tail(wlog[g], 4):
                            print("[studio]   g%d| %s" % (g, ln), flush=True)
                        workers[g] = spawn_worker(g)
                        launched = True
            if not any(w[0].poll() is None for w in workers.values()) and not launched:
                print("[studio] no runnable jobs and no live workers; unresolved=%s" % need[:10], flush=True)
                break
            time.sleep(5)
        open(done, "w").write("done\n")
        for g, (p, lf) in workers.items():
            try:
                p.wait(timeout=180)
            except Exception:
                p.kill()
            lf.close()
        for p, lf in posts:
            try:
                p.wait(timeout=2400)
            except Exception:
                p.kill()
            lf.close()
        raw_ok = _count_ok(raw_dir)
        proc_ok = _count_ok(proc_dir)
        missing_raw = [sid for sid in self.plan["order"] if not os.path.exists(os.path.join(raw_dir, sid + ".json"))]
        missing_proc = [sid for sid in self.plan["order"] if not os.path.exists(os.path.join(proc_dir, sid + ".json"))]
        if missing_raw:
            print("[studio] WARNING raw missing: %s" % missing_raw[:12], flush=True)
            for g in range(self.ngpu):
                for ln in tail(wlog[g], 12):
                    print("[studio]   g%d| %s" % (g, ln), flush=True)
        res = {"gen_s": round(time.time() - t0, 1), "raw_ok": raw_ok, "proc_ok": proc_ok, "total": total,
               "missing_raw": missing_raw, "missing_proc": missing_proc}
        with open(os.path.join(self.work, "generate_summary.json"), "w") as f:
            json.dump(res, f, indent=2)
        print("[studio] generate done %s" % json.dumps({k: v for k, v in res.items() if not isinstance(v, list)}), flush=True)
        return res

    def assemble(self, crf="17", par=2):
        t0 = time.time()
        asm_py = os.path.join(HERE, "assemble.py")
        logp = os.path.join(self.log_dir, "assemble.log")
        lf = open(logp, "w")
        cmd = [sys.executable, "-u", asm_py, "--work", self.work, "--outdir", self.outdir,
               "--crf", crf, "--par", str(par)]
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        while p.poll() is None:
            time.sleep(10)
        lf.close()
        txt = open(logp).read()
        tail = "\n".join(txt.strip().splitlines()[-25:])
        print("[studio] assemble rc=%d in %.1fs" % (p.returncode, time.time() - t0), flush=True)
        print(tail, flush=True)
        if p.returncode != 0:
            raise RuntimeError("assemble failed rc=%d (see %s)" % (p.returncode, logp))
        return {"rc": 0, "assemble_s": round(time.time() - t0, 1), "log": logp}

    def run_all(self, quality=None, deadline_hours=4.5, crf="17", par=2, postproc_n=3):
        t0 = time.time()
        if self.model_dir is None:
            self.model_dir = find_model_dir()
        print("[studio] model_dir=%s" % self.model_dir, flush=True)
        self.encode()
        g = self.generate(deadline_hours=deadline_hours, postproc_n=postproc_n)
        a = self.assemble(crf=crf, par=par)
        out = {"title": self.plan["meta"].get("title"), "total_s": round(time.time() - t0, 1),
               "generate": g, "assemble": a,
               "output": os.path.join(self.outdir, self.plan["output"]["name"])}
        print("[studio] ALL_DONE " + json.dumps(out), flush=True)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--work", default="/tmp/work")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--outdir", default="/kaggle/working")
    ap.add_argument("--ngpu", type=int, default=2)
    ap.add_argument("--quality", default=None, choices=[None, "draft", "final"])
    ap.add_argument("--phases", default="plan,encode,generate,assemble")
    ap.add_argument("--deadline-h", type=float, default=4.5)
    ap.add_argument("--crf", default="17")
    ap.add_argument("--par", type=int, default=2)
    ap.add_argument("--postproc-n", type=int, default=3)
    args = ap.parse_args()
    cfg = EN.load_config(args.config)
    if args.quality:
        cfg["quality"] = args.quality
        if args.quality == "draft" and "num_frames" not in ((json.load(open(args.config)).get("video")) or {}):
            cfg["video"]["num_frames"] = 33
    st = Studio(cfg, work=args.work, model_dir=args.model_dir, outdir=args.outdir, ngpu=args.ngpu)
    phases = [p.strip() for p in args.phases.split(",") if p.strip()]
    if "encode" in phases:
        if st.model_dir is None:
            st.model_dir = find_model_dir()
        print("[studio] model_dir=%s" % st.model_dir, flush=True)
        st.encode()
    if "generate" in phases:
        if st.model_dir is None:
            st.model_dir = find_model_dir()
        st.generate(deadline_hours=args.deadline_h, postproc_n=args.postproc_n)
    if "assemble" in phases:
        st.assemble(crf=args.crf, par=args.par)


if __name__ == "__main__":
    main()
