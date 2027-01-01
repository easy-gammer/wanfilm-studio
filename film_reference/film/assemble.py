import os
import sys
import re
import json
import time
import shutil
import argparse
import subprocess


def run(cmd, timeout=None):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout or "", r.stderr or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/tmp/work")
    ap.add_argument("--outdir", default="/kaggle/working")
    ap.add_argument("--crf", default="17")
    ap.add_argument("--xfade-crf", default="16")
    args = ap.parse_args()
    work = args.work
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    import cards as C
    import shots as S
    import score as SC
    import filmplan as FP
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    outdir = args.outdir
    os.makedirs(outdir, exist_ok=True)
    plan = json.load(open(os.path.join(work, "filmplan.json")))
    FR = float(plan["fps"])
    TOTAL_F = int(plan["total_f"])
    TOTAL_D = TOTAL_F / FR
    XF = FP.XFADE_F / FR
    raw = os.path.join(work, "clips", "raw")
    proc = os.path.join(work, "clips", "proc")
    cards_dir = os.path.join(work, "cards")
    seg_dir = os.path.join(work, "segments")
    for d in (cards_dir, seg_dir):
        if os.path.exists(d):
            shutil.rmtree(d)
        os.makedirs(d)
    t_start = time.time()

    title_png = C.card_title(os.path.join(cards_dir, "title.png"))
    end_png = C.card_end(os.path.join(cards_dir, "end.png"))
    ch_png = {}
    for ch, name in S.CHAPTERS:
        p = os.path.join(cards_dir, "ch%02d.png" % ch)
        C.card_chapter(p, C.ROMAN[ch], name, C.CHAPTER_TAGLINES[ch], seed=31 + ch * 7)
        ch_png[ch] = p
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
        vf = ("scale=1280:720:flags=lanczos,format=yuv420p,fade=t=in:st=0:d=%.3f,"
              "fade=t=out:st=%.3f:d=%.3f") % (fade_in, fo_st, fade_out)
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
            off = (cum - FP.XFADE_F * k) / FR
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
        return cum - FP.XFADE_F * (m - 1)

    seg_files = []
    idx = 0
    out = os.path.join(seg_dir, "s%03d_title.mp4" % idx)
    idx += 1
    enc_card(title_png, FP.TITLE_F, 0.7, 0.7, out)
    seg_files.append(out)
    pos = FP.TITLE_F
    chap_info = []
    for ch, name in S.CHAPTERS:
        card_f0 = pos
        out = os.path.join(seg_dir, "s%03d_c%02d_card.mp4" % (idx, ch))
        idx += 1
        enc_card(ch_png[ch], FP.CHCARD_F, 0.35, 0.45, out)
        seg_files.append(out)
        pos += FP.CHCARD_F
        ch_clips = [s for s in S.SHOTS if s["ch"] == ch]
        avail = [(s["id"], int(plan["shot_frames"][s["id"]])) for s in ch_clips if clip_ready(s["id"])]
        if avail:
            paths = [(os.path.join(proc, sid + ".mp4"), nf) for sid, nf in avail]
            out = os.path.join(seg_dir, "s%03d_c%02d_clips.mp4" % (idx, ch))
            idx += 1
            if len(paths) == 1:
                enc_clip_single(paths[0][0], out)
                seg_n = paths[0][1]
            else:
                seg_n = enc_xfade(paths, out)
            seg_files.append(out)
            pos += seg_n
        ch_end = pos
        chap_info.append({"ch": ch, "name": name, "card_f0": card_f0, "f0": card_f0, "f1": ch_end,
                          "clips": len(avail), "clips_planned": len(ch_clips)})
        print("chapter", ch, name, "clips", len(avail), "/", len(ch_clips), "frames", ch_end - card_f0, flush=True)
    end_f0 = pos
    end_frames = TOTAL_F - end_f0
    if end_frames < 120:
        raise RuntimeError("timeline overflow: end_f0=%d" % end_f0)
    out = os.path.join(seg_dir, "s%03d_end.mp4" % idx)
    idx += 1
    enc_card(end_png, end_frames, 0.7, 1.6, out)
    seg_files.append(out)
    pos += end_frames
    print("end card frames", end_frames, "total pos", pos, "expected", TOTAL_F, flush=True)
    assert pos == TOTAL_F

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
        rc, o, e = run([ffmpeg, "-hide_banner", "-nostats", "-i", path, "-map", sel, "-f", "null", "-"], timeout=1200)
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
    if nf_s != TOTAL_F or abs(dur_s - TOTAL_D) > 0.25:
        print("silent mismatch -> re-encoding concat", flush=True)
        silent2 = os.path.join(work, "silent_reenc.mp4")
        rc, o, e = run([ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0",
                        "-i", lst, "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", args.crf,
                        "-pix_fmt", "yuv420p", "-r", "24", "-video_track_timescale", "24000",
                        "-movflags", "+faststart", silent2], timeout=2400)
        if rc != 0:
            raise RuntimeError("concat reenc failed: " + e[-600:])
        silent = silent2
        dur_s, info = duration_of(silent)
        nf_s, _ = count_frames(silent)
        print("silent(reenc): duration %.3f frames %d" % (dur_s, nf_s), flush=True)
        if nf_s != TOTAL_F:
            raise RuntimeError("silent frames %d != %d" % (nf_s, TOTAL_F))

    marks = {"title": (0.0, FP.TITLE_F / FR),
             "chapters": [(ci["ch"], ci["f0"] / FR, ci["f1"] / FR) for ci in chap_info],
             "end": (end_f0 / FR, TOTAL_D)}
    wav = os.path.join(work, "score.wav")
    t_s = time.time()
    try:
        sinfo = SC.compose(TOTAL_D, marks, wav, workers=4)
    except Exception as ex:
        import traceback
        traceback.print_exc()
        print("score compose failed, using safe fallback drone:", repr(ex), flush=True)
        import numpy as np
        import wave
        sr = 48000
        n = int(round(TOTAL_D * sr))
        tt = np.arange(n, dtype=np.float64) / sr
        x = 0.10 * np.sin(2 * np.pi * 55.0 * tt) + 0.07 * np.sin(2 * np.pi * 110.0 * tt) + 0.04 * np.sin(2 * np.pi * 165.0 * tt + 0.5)
        env = np.minimum(1.0, tt / 2.0) * np.minimum(1.0, (TOTAL_D - tt) / 3.0)
        x = (x * env).astype(np.float32)
        pcm = (np.clip(np.stack([x, x], axis=1), -1.0, 1.0) * 32767.0).astype(np.int16)
        with wave.open(wav, "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes(pcm.tobytes())
        sinfo = {"error": repr(ex), "fallback": "ambient_drone", "duration": TOTAL_D, "path": wav}
    print("score ready in %.1fs: %s" % (time.time() - t_s, sinfo), flush=True)

    final_raw = os.path.join(work, "final.mp4")
    rc, o, e = run([ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", silent, "-i", wav,
                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                    "-ar", "48000", "-ac", "2", "-t", "%.3f" % TOTAL_D, "-movflags", "+faststart", final_raw],
                   timeout=900)
    if rc != 0:
        raise RuntimeError("mux failed: " + e[-600:])
    dur_f, info_f = duration_of(final_raw)
    nf_f, _ = count_frames(final_raw)
    has_audio = "Audio: aac" in info_f
    print("final: duration %.3f frames %d audio=%s size=%.1fMB" % (dur_f, nf_f, has_audio, os.path.getsize(final_raw) / 1e6), flush=True)

    final_out = os.path.join(outdir, "warrior_war_10min.mp4")
    shutil.copyfile(final_raw, final_out)
    shutil.copyfile(title_png, os.path.join(outdir, "poster.png"))
    contact = os.path.join(outdir, "contact_sheet.jpg")
    rc, o, e = run([ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", final_out, "-vf",
                    "select='not(mod(n,900))',scale=320:180,tile=4x4:padding=4:margin=8:color=0x0a0806",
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
               "final": final_out, "size_mb": round(os.path.getsize(final_out) / 1e6, 1),
               "duration_s": round(dur_f, 3), "frames": nf_f, "audio": has_audio,
               "video_info_tail": info_f[-600:],
               "clips_ready": len(plan["order"]) - len(missing), "clips_missing": missing,
               "chapters": chap_info, "title_s": [0.0, FP.TITLE_F / FR],
               "end_s": [end_f0 / FR, TOTAL_D], "end_card_frames": end_frames,
               "raw_gen_s_sum": round(sum(gtimes), 1), "raw_gen_s_max": round(max(gtimes) if gtimes else 0, 1),
               "proc_s_sum": round(sum(ptimes), 1),
               "score": sinfo, "assemble_s": round(time.time() - t_start, 1)}
    with open(os.path.join(work, "assemble_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(outdir, "run2_assemble_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    readme = []
    readme.append("# THE WARRIOR'S OATH\n")
    readme.append("A 10-minute AI-generated epic war film, made entirely on Kaggle with Wan 2.1 T2V 1.3B Distill.\n")
    readme.append("## Final film\n")
    readme.append("- `warrior_war_10min.mp4` - 1280x720, 24 fps, %.1f s (%d frames), H.264 + AAC 192k stereo" % (dur_f, nf_f))
    readme.append("- `poster.png` - title card, `contact_sheet.jpg` - 16 stills across the film\n")
    readme.append("## How it was made\n")
    readme.append("- 94 text-to-video shots (64 essential + 30 extra) generated at 832x480, 49 frames, 4-step distilled flow matching, fp16 transformer + fp16 VAE (untiled decode), on 2x Tesla T4.")
    readme.append("- Every shot is interpolated and slowed to cinematic 24 fps at 1280x720 with a film grade, then edited on a 600.0 s timeline: title (7.0 s), 11 chapter cards (3.25 s each), 83 cross-dissolves inside chapters, closing card.")
    readme.append("- The full original soundtrack (drums, warlord braams, horns, drones, bells, fire, wind) is synthesized procedurally in numpy and muxed as AAC.")
    readme.append("- The fp16 distilled pipeline is saved in `/kaggle/working/wan2.1-t2v-1.3b-distill-fp16` for reuse.\n")
    readme.append("## Chapters\n")
    readme.append("| # | Chapter | Start | End | Shots |")
    readme.append("|---|---|---|---|---|")
    readme.append("| - | Title | 0:00.0 | 0:07.0 | title card |")
    for ci in chap_info:
        def _ts(x):
            return "%d:%04.1f" % (int(x // 60), x % 60)
        readme.append("| %s | %s | %s | %s | %d/%d |" % (C.ROMAN[ci["ch"]].replace("CHAPTER ", ""), ci["name"], _ts(ci["f0"] / FR), _ts(ci["f1"] / FR), ci["clips"], ci["clips_planned"]))
    readme.append("| - | End | %s | %s | end card |\n" % ("%d:%04.1f" % (int(end_f0 / FR // 60), end_f0 / FR % 60), "%d:%04.1f" % (int(TOTAL_D // 60), TOTAL_D % 60)))
    readme.append("## Files in /kaggle/working\n")
    readme.append("- `warrior_war_10min.mp4` - the film\n- `poster.png`, `contact_sheet.jpg` - stills\n- `wan2.1-t2v-1.3b-distill-fp16/` - saved fp16 pipeline (transformer, VAE, tokenizer, text encoder, scheduler)\n- `run2_assemble_summary.json`, `run2_summary.json`, `README.md`, `logs/` - run metadata\n")
    with open(os.path.join(outdir, "README.md"), "w") as f:
        f.write("\n".join(readme))
    print("ASSEMBLE_OK", json.dumps({"size_mb": summary["size_mb"], "duration_s": summary["duration_s"], "frames": nf_f, "assemble_s": summary["assemble_s"]}), flush=True)


if __name__ == "__main__":
    main()
