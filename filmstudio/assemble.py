import os
import sys
import re
import json
import time
import shutil
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed


def run(cmd, timeout=None):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout or "", r.stderr or ""


def _fmt_ts(x):
    return "%d:%04.1f" % (int(x // 60), x % 60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/tmp/work")
    ap.add_argument("--outdir", default="/kaggle/working")
    ap.add_argument("--crf", default="17")
    ap.add_argument("--xfade-crf", default="16")
    ap.add_argument("--par", type=int, default=2)
    args = ap.parse_args()
    work = args.work
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    import cards as C
    import score as SC
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    outdir = args.outdir
    os.makedirs(outdir, exist_ok=True)
    plan = json.load(open(os.path.join(work, "filmplan.json")))
    FR = float(plan["fps"])
    TOTAL_F = int(plan["total_f"])
    TOTAL_D = TOTAL_F / FR
    XF_F = int(plan["xfade_frames"])
    XF = XF_F / FR
    OW = int(plan["out_w"])
    OH = int(plan["out_h"])
    META = plan["meta"]
    raw = os.path.join(work, "clips", "raw")
    proc = os.path.join(work, "clips", "proc")
    cards_dir = os.path.join(work, "cards")
    seg_dir = os.path.join(work, "segments")
    for d in (cards_dir, seg_dir):
        if os.path.exists(d):
            shutil.rmtree(d)
        os.makedirs(d)
    t_start = time.time()

    cseed = int(META.get("card_seed", 7))
    title_png = C.card_title(os.path.join(cards_dir, "title.png"), title=META.get("title", "UNTITLED"),
                             subtitle=META.get("subtitle", ""), kicker=META.get("kicker", ""),
                             footer=META.get("footer", ""), seed=cseed)
    end_png = C.card_end(os.path.join(cards_dir, "end.png"), title=META.get("end_title", "THE END"),
                         line=META.get("end_line", ""), footer1=META.get("end_footer1", ""),
                         footer2=META.get("end_footer2", ""), seed=cseed + 50)
    ch_png = {}
    for ch in plan["chapters"]:
        p = os.path.join(cards_dir, "ch%02d.png" % ch["ch"])
        C.card_chapter(p, ch["number"], ch["name"], ch.get("tagline", ""), seed=31 + ch["ch"] * 7)
        ch_png[ch["ch"]] = p
    print("cards rendered", flush=True)

    def clip_ready(sid):
        return (os.path.exists(os.path.join(proc, sid + ".json"))
                and os.path.exists(os.path.join(proc, sid + ".mp4"))
                and os.path.getsize(os.path.join(proc, sid + ".mp4")) > 1000)

    missing = [sid for sid in plan["order"] if not clip_ready(sid)]
    print("clips ready", len(plan["order"]) - len(missing), "missing", len(missing), missing[:20], flush=True)

    def enc_card(png, nf, fade_in, fade_out, out):
        dur = nf / FR
        fo_st = max(0.0, dur - fade_out)
        vf = ("scale=%d:%d:flags=lanczos,format=yuv420p,fade=t=in:st=0:d=%.3f,"
              "fade=t=out:st=%.3f:d=%.3f") % (OW, OH, fade_in, fo_st, fade_out)
        cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-loop", "1", "-framerate", "24",
               "-i", png, "-vf", vf, "-frames:v", str(nf), "-r", "24", "-an", "-c:v", "libx264",
               "-preset", "veryfast", "-crf", args.crf, "-pix_fmt", "yuv420p",
               "-video_track_timescale", "24000", "-movflags", "+faststart", out]
        rc, o, e = run(cmd)
        if rc != 0:
            raise RuntimeError("card enc failed %s: %s" % (png, e[-500:]))

    def enc_clip_single(src, out):
        cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", src, "-an", "-c:v", "libx264",
               "-preset", "veryfast", "-crf", args.crf, "-pix_fmt", "yuv420p", "-r", "24",
               "-video_track_timescale", "24000", "-movflags", "+faststart", out]
        rc, o, e = run(cmd)
        if rc != 0:
            raise RuntimeError("single clip enc failed %s: %s" % (src, e[-500:]))

    def enc_xfade(items, out):
        m = len(items)
        inputs = []
        for p_, _ in items:
            inputs += ["-i", p_]
        parts = []
        for k in range(m):
            parts.append("[%d:v]setpts=PTS-STARTPTS[v%d]" % (k, k))
        cur = "v0"
        cum = items[0][1]
        for k in range(1, m):
            off = (cum - XF_F * k) / FR
            lab = "x%d" % k
            parts.append("[%s][v%d]xfade=transition=fade:duration=%.6f:offset=%.6f[%s]" % (cur, k, XF, off, lab))
            cur = lab
            cum += items[k][1]
        fc = ";".join(parts)
        cmd = ([ffmpeg, "-y", "-hide_banner", "-loglevel", "error"] + inputs
               + ["-filter_complex", fc, "-map", "[%s]" % cur, "-an", "-c:v", "libx264",
                  "-preset", "veryfast", "-crf", args.xfade_crf, "-pix_fmt", "yuv420p", "-r", "24",
                  "-video_track_timescale", "24000", "-movflags", "+faststart", out])
        rc, o, e = run(cmd)
        if rc != 0:
            raise RuntimeError("xfade enc failed: %s" % e[-800:])
        return cum - XF_F * (m - 1)

    title_frames = int(plan["title"]["frames"])
    card_seg = os.path.join(seg_dir, "s000_title.mp4")
    with ThreadPoolExecutor(max_workers=max(1, args.par)) as ex:
        ft = ex.submit(enc_card, title_png, title_frames, 0.7, 0.7, card_seg)
        ch_card_fut = {}
        for ch in plan["chapters"]:
            p = os.path.join(seg_dir, "card_c%02d.mp4" % ch["ch"])
            ch_card_fut[ch["ch"]] = (p, ex.submit(enc_card, ch_png[ch["ch"]], int(ch["card"]["frames"]), 0.35, 0.45, p))
        ft.result()
        for cid, (p, fut) in ch_card_fut.items():
            fut.result()
    t_cards = time.time() - t_start
    print("cards encoded in %.1fs" % t_cards, flush=True)

    seg_files = [card_seg]
    pos = title_frames
    ch_jobs = []
    ch_avail = {}
    for ch in plan["chapters"]:
        cid = ch["ch"]
        card_f0 = pos
        pos += int(ch["card"]["frames"])
        seg_files.append(os.path.join(seg_dir, "card_c%02d.mp4" % cid))
        avail = [(c["id"], int(c["frames"])) for c in ch["clips"] if clip_ready(c["id"])]
        ch_avail[cid] = avail
        ch_jobs.append({"ch": ch, "card_f0": card_f0, "avail": avail, "pos0": pos})
        if avail:
            paths = [(os.path.join(proc, sid + ".mp4"), nf) for sid, nf in avail]
            out = os.path.join(seg_dir, "clips_c%02d.mp4" % cid)
            ch_jobs[-1]["out"] = out
            ch_jobs[-1]["single"] = len(paths) == 1
            ch_jobs[-1]["paths"] = paths
            pos += sum(nf for _, nf in avail) - (XF_F * (len(avail) - 1))

    ch_results = {}
    t_ch = time.time()
    with ThreadPoolExecutor(max_workers=max(1, args.par)) as ex:
        futs = {}
        for jb in ch_jobs:
            if jb["avail"]:
                if jb["single"]:
                    f = ex.submit(enc_clip_single, jb["paths"][0][0], jb["out"])
                    futs[f] = (jb["ch"]["ch"], jb["avail"][0][1])
                else:
                    f = ex.submit(enc_xfade, jb["paths"], jb["out"])
                    futs[f] = (jb["ch"]["ch"], None)
        for f in as_completed(futs):
            cid, fixed_n = futs[f]
            val = f.result()
            ch_results[cid] = fixed_n if fixed_n is not None else val
    print("chapter clips encoded in %.1fs" % (time.time() - t_ch), flush=True)

    seg_files = [card_seg]
    pos = title_frames
    chap_info = []
    for ch in plan["chapters"]:
        cid = ch["ch"]
        card_f0 = pos
        seg_files.append(os.path.join(seg_dir, "card_c%02d.mp4" % cid))
        pos += int(ch["card"]["frames"])
        avail = ch_avail[cid]
        if avail:
            out = os.path.join(seg_dir, "clips_c%02d.mp4" % cid)
            seg_files.append(out)
            pos += int(ch_results[cid])
        ch_end = pos
        chap_info.append({"ch": cid, "number": ch["number"], "name": ch["name"],
                          "card_f0": card_f0, "f0": card_f0, "f1": ch_end,
                          "clips": len(avail), "clips_planned": len(ch["clips"]),
                          "music": ch.get("music")})
        print("chapter", cid, ch["name"], "clips", len(avail), "/", len(ch["clips"]),
              "frames", ch_end - card_f0, flush=True)

    end_f0 = pos
    plan_end = int(plan["end"]["frames"])
    if plan.get("keep_total") and TOTAL_F - end_f0 > plan_end:
        end_frames = TOTAL_F - end_f0
    else:
        end_frames = plan_end
    if end_frames < 48:
        end_frames = plan_end
    TOTAL_ACT_F = end_f0 + end_frames
    TOTAL_ACT_D = TOTAL_ACT_F / FR
    end_seg = os.path.join(seg_dir, "s999_end.mp4")
    enc_card(end_png, end_frames, 0.7, 1.6, end_seg)
    seg_files.append(end_seg)
    print("end card frames", end_frames, "total pos", TOTAL_ACT_F, "planned", TOTAL_F, flush=True)

    lst = os.path.join(work, "concat.txt")
    with open(lst, "w") as f:
        for pth in seg_files:
            f.write("file '%s'\n" % pth)
    silent = os.path.join(work, "silent.mp4")
    rc, o, e = run([ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", lst, "-c", "copy", "-movflags", "+faststart", silent])
    if rc != 0:
        raise RuntimeError("concat failed: " + e[-600:])

    def count_frames(path, sel="0:v:0"):
        rc, o, e = run([ffmpeg, "-hide_banner", "-nostats", "-i", path, "-map", sel, "-f", "null", "-"], timeout=1800)
        m = re.findall(r"frame=\s*(\d+)", e)
        return (int(m[-1]) if m else -1), e

    def duration_of(path):
        rc, o, e = run([ffmpeg, "-hide_banner", "-i", path])
        m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", e)
        d = (int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))) if m else -1.0
        return d, e

    dur_s, info = duration_of(silent)
    nf_s, _ = count_frames(silent)
    print("silent: duration %.3f frames %d" % (dur_s, nf_s), flush=True)
    if nf_s != TOTAL_ACT_F or abs(dur_s - TOTAL_ACT_D) > 0.25:
        print("silent mismatch -> re-encoding concat", flush=True)
        silent2 = os.path.join(work, "silent_reenc.mp4")
        rc, o, e = run([ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0",
                        "-i", lst, "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", args.crf,
                        "-pix_fmt", "yuv420p", "-r", "24", "-video_track_timescale", "24000",
                        "-movflags", "+faststart", silent2], timeout=3600)
        if rc != 0:
            raise RuntimeError("concat reenc failed: " + e[-600:])
        silent = silent2
        dur_s, info = duration_of(silent)
        nf_s, _ = count_frames(silent)
        print("silent(reenc): duration %.3f frames %d" % (dur_s, nf_s), flush=True)
        if nf_s != TOTAL_ACT_F:
            raise RuntimeError("silent frames %d != %d" % (nf_s, TOTAL_ACT_F))

    marks = {"title": (0.0, title_frames / FR),
             "chapters": [(ci["ch"], ci["f0"] / FR, ci["f1"] / FR, ci.get("music")) for ci in chap_info],
             "end": (end_f0 / FR, TOTAL_ACT_D)}
    wav = os.path.join(work, "score.wav")
    sc = plan.get("score", {}) or {}
    t_s = time.time()
    try:
        if sc.get("enabled", True):
            sinfo = SC.compose(TOTAL_ACT_D, marks, wav, workers=int(sc.get("workers", 4)),
                               seed=int(sc.get("seed", 11)))
        else:
            raise RuntimeError("score disabled")
    except Exception as ex:
        import traceback
        traceback.print_exc()
        print("score compose failed, using safe fallback drone:", repr(ex), flush=True)
        import numpy as np
        import wave
        sr = 48000
        n = int(round(TOTAL_ACT_D * sr))
        tt = np.arange(n, dtype=np.float64) / sr
        x = 0.10 * np.sin(2 * np.pi * 55.0 * tt) + 0.07 * np.sin(2 * np.pi * 110.0 * tt) + 0.04 * np.sin(2 * np.pi * 165.0 * tt + 0.5)
        env = np.minimum(1.0, tt / 2.0) * np.minimum(1.0, (TOTAL_ACT_D - tt) / 3.0)
        x = (x * env).astype(np.float32)
        pcm = (np.clip(np.stack([x, x], axis=1), -1.0, 1.0) * 32767.0).astype(np.int16)
        with wave.open(wav, "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes(pcm.tobytes())
        sinfo = {"error": repr(ex), "fallback": "ambient_drone", "duration": TOTAL_ACT_D, "path": wav}
    print("score ready in %.1fs: %s" % (time.time() - t_s, sinfo), flush=True)

    final_raw = os.path.join(work, "final.mp4")
    rc, o, e = run([ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", silent, "-i", wav,
                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                    "-ar", "48000", "-ac", "2", "-t", "%.3f" % TOTAL_ACT_D, "-movflags", "+faststart", final_raw],
                   timeout=900)
    if rc != 0:
        raise RuntimeError("mux failed: " + e[-600:])
    dur_f, info_f = duration_of(final_raw)
    nf_f, _ = count_frames(final_raw)
    has_audio = "Audio: aac" in info_f
    print("final: duration %.3f frames %d audio=%s size=%.1fMB" % (dur_f, nf_f, has_audio, os.path.getsize(final_raw) / 1e6), flush=True)

    out_name = (plan.get("output") or {}).get("name") or "film.mp4"
    final_out = os.path.join(outdir, out_name)
    shutil.copyfile(final_raw, final_out)
    shutil.copyfile(title_png, os.path.join(outdir, "poster.png"))
    contact = os.path.join(outdir, "contact_sheet.jpg")
    step = max(1, int(TOTAL_ACT_F / 16))
    rc, o, e = run([ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", final_out, "-vf",
                    "select='not(mod(n,%d))',scale=320:180,tile=4x4:padding=4:margin=8:color=0x0a0806" % step,
                    "-frames:v", "1", "-q:v", "3", contact], timeout=600)
    print("contact sheet rc", rc, flush=True)

    raw_m = {}
    proc_m = {}
    for sid in plan["order"]:
        p = os.path.join(raw, sid + ".json")
        if os.path.exists(p):
            try:
                raw_m[sid] = json.load(open(p))
            except Exception:
                pass
        p = os.path.join(proc, sid + ".json")
        if os.path.exists(p):
            try:
                proc_m[sid] = json.load(open(p))
            except Exception:
                pass
    gtimes = [m.get("gen_s", 0) for m in raw_m.values()]
    ptimes = [m.get("proc_s", 0) for m in proc_m.values()]
    summary = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
               "title": META.get("title"), "final": final_out,
               "size_mb": round(os.path.getsize(final_out) / 1e6, 1),
               "duration_s": round(dur_f, 3), "frames": nf_f, "audio": has_audio,
               "video_info_tail": info_f[-600:],
               "clips_ready": len(plan["order"]) - len(missing), "clips_planned": len(plan["order"]),
               "clips_missing": missing,
               "chapters": [{k: v for k, v in ci.items() if k != "music"} for ci in chap_info],
               "title_s": [0.0, title_frames / FR],
               "end_s": [end_f0 / FR, TOTAL_ACT_D], "end_card_frames": end_frames,
               "raw_gen_s_sum": round(sum(gtimes), 1), "raw_gen_s_max": round(max(gtimes) if gtimes else 0, 1),
               "proc_s_sum": round(sum(ptimes), 1),
               "score": sinfo, "assemble_s": round(time.time() - t_start, 1)}
    with open(os.path.join(work, "assemble_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(outdir, "assemble_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    n_clips = len(plan["order"])
    readme = []
    readme.append("# %s\n" % META.get("title", "UNTITLED"))
    if META.get("subtitle"):
        readme.append("%s\n" % META.get("subtitle"))
    readme.append("An AI-generated short film, made entirely on Kaggle with Wan 2.1 T2V 1.3B Distill.\n")
    readme.append("## Final film\n")
    readme.append("- `%s` - %dx%d, 24 fps, %.1f s (%d frames), H.264 + AAC 192k stereo" % (out_name, OW, OH, dur_f, nf_f))
    readme.append("- `poster.png` - title card, `contact_sheet.jpg` - 16 stills across the film\n")
    readme.append("## How it was made\n")
    readme.append("- %d text-to-video shots generated at %dx%d, %d frames, %d-step flow matching, on 2x Tesla T4." % (n_clips, plan["width"], plan["height"], plan["num_frames"], plan["steps"]))
    readme.append("- Every shot is interpolated and slowed to cinematic 24 fps at %dx%d with a film grade, then edited on a %.1f s timeline." % (OW, OH, TOTAL_ACT_D))
    readme.append("- The full original soundtrack is synthesized procedurally in numpy and muxed as AAC.\n")
    readme.append("## Chapters\n")
    readme.append("| # | Chapter | Start | End | Shots |")
    readme.append("|---|---|---|---|---|")
    readme.append("| - | Title | 0:00.0 | %s | title card |" % _fmt_ts(title_frames / FR))
    for ci in chap_info:
        readme.append("| %s | %s | %s | %s | %d/%d |" % (ci["number"].replace("CHAPTER ", ""), ci["name"], _fmt_ts(ci["f0"] / FR), _fmt_ts(ci["f1"] / FR), ci["clips"], ci["clips_planned"]))
    readme.append("| - | End | %s | %s | end card |\n" % (_fmt_ts(end_f0 / FR), _fmt_ts(TOTAL_ACT_D)))
    readme.append("## Files\n")
    readme.append("- `%s` - the film\n- `poster.png`, `contact_sheet.jpg` - stills\n- `assemble_summary.json` - run metadata\n" % out_name)
    with open(os.path.join(outdir, "README.md"), "w") as f:
        f.write("\n".join(readme))
    print("ASSEMBLE_OK", json.dumps({"size_mb": summary["size_mb"], "duration_s": summary["duration_s"],
                                     "frames": nf_f, "assemble_s": summary["assemble_s"]}), flush=True)


if __name__ == "__main__":
    main()
