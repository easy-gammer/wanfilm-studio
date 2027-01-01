import os
import json
import copy
import math


STYLE_PRESETS = {
    "prologue": dict(root=38, mode="minor", level=0.22, bpm=64),
    "village": dict(root=38, mode="minor", level=0.36, bpm=74),
    "tension": dict(root=34, mode="minor", level=0.46, bpm=84),
    "oath": dict(root=38, mode="minor", level=0.50, bpm=72),
    "gathering": dict(root=43, mode="minor", level=0.58, bpm=100),
    "march": dict(root=34, mode="minor", level=0.66, bpm=108),
    "battle": dict(root=36, mode="minor", level=0.80, bpm=116),
    "battle_heavy": dict(root=38, mode="minor", level=0.92, bpm=124),
    "dark": dict(root=33, mode="minor", level=0.55, bpm=60),
    "duel": dict(root=38, mode="minor", level=1.00, bpm=132),
    "dawn": dict(root=38, mode="major", level=0.42, bpm=76),
}

DEFAULTS = {
    "meta": {
        "title": "UNTITLED",
        "subtitle": "",
        "kicker": "A WAN 2.1 TEXT-TO-VIDEO FILM",
        "footer": "GENERATED ENTIRELY ON KAGGLE",
        "end_title": "THE END",
        "end_line": "",
        "end_footer1": "WAN 2.1 T2V 1.3B DISTILL  \u00b7  FOUR-STEP FLOW MATCHING",
        "end_footer2": "TEXT-TO-VIDEO  \u00b7  GENERATED ON KAGGLE  \u00b7  2026",
        "card_seed": 7,
        "seed": 11,
    },
    "video": {
        "width": 832,
        "height": 480,
        "num_frames": 49,
        "steps": 4,
        "guidance": 1.0,
        "native_fps": 16,
        "fps": 24,
        "out_width": 1280,
        "out_height": 720,
    },
    "timeline": {
        "title_s": 7.0,
        "chapter_card_s": 3.25,
        "end_s": 10.0,
        "xfade_frames": 10,
        "slow": 2.03,
        "keep_total": False,
    },
    "style": {"suffix": ""},
    "grade": {
        "eq": "eq=contrast=1.03:saturation=1.05",
        "unsharp": "unsharp=5:5:0.30:5:5:0.0",
        "vignette": "vignette=PI/7",
    },
    "score": {"enabled": True, "seed": 11, "workers": 4},
    "output": {"dir": "/kaggle/working", "name": "film.mp4"},
}

ROMANS = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X",
          "XI", "XII", "XIII", "XIV", "XV", "XVI", "XVII", "XVIII", "XIX", "XX"]


def _deep_merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path_or_dict):
    if isinstance(path_or_dict, dict):
        raw = copy.deepcopy(path_or_dict)
    else:
        with open(path_or_dict) as f:
            raw = json.load(f)
    cfg = _deep_merge(DEFAULTS, raw)
    q = str(cfg.get("quality", "final")).lower()
    if q == "draft" and "num_frames" not in (raw.get("video") or {}):
        cfg["video"]["num_frames"] = 33
    cfg["quality"] = q
    return cfg


def _chapter_number_label(ci, ch):
    if ch.get("number"):
        return ch["number"]
    if ci == 0 and ch.get("prologue"):
        return "PROLOGUE"
    return "CHAPTER " + (ROMANS[ci] if ci < len(ROMANS) else str(ci + 1))


def build_plan(cfg):
    v = cfg["video"]
    tl = cfg["timeline"]
    meta = cfg["meta"]
    fps = float(v["fps"])
    native = float(v["native_fps"])
    nf = int(v["num_frames"])
    slow = float(tl["slow"])
    base_frames = max(1, int(round(nf * fps / native * slow)))
    xf = int(tl["xfade_frames"])
    channels = []
    prompts = {}
    seen = set()
    chapters = cfg.get("chapters") or []
    if not chapters:
        raise ValueError("config has no chapters")
    suffix = (cfg.get("style") or {}).get("suffix") or ""
    pos = int(round(float(tl["title_s"]) * fps))
    title_frames = pos
    plan_ch = []
    prio_map = {}
    for ci, ch in enumerate(chapters):
        name = ch.get("title") or ("Chapter %d" % (ci + 1))
        if not ch.get("shots"):
            raise ValueError("chapter %r has no shots" % name)
        card_frames = int(round(float(tl["chapter_card_s"]) * fps))
        card_f0 = pos
        pos += card_frames
        music = dict(STYLE_PRESETS.get((ch.get("music") or {}).get("style", "village"), STYLE_PRESETS["village"]))
        for k, vv in (ch.get("music") or {}).items():
            if k != "style":
                music[k] = vv
        music["style"] = (ch.get("music") or {}).get("style", "village")
        clips = []
        n_shots = len(ch["shots"])
        for si, sh in enumerate(ch["shots"]):
            sid = sh.get("id") or ("C%02d_S%02d" % (ci + 1, si + 1))
            if sid in seen:
                raise ValueError("duplicate shot id %r" % sid)
            seen.add(sid)
            prompt = (sh.get("prompt") or "").strip()
            if not prompt:
                raise ValueError("shot %r has empty prompt" % sid)
            if suffix and not sh.get("no_style"):
                prompt = prompt + ", " + suffix
            prompts[sid] = prompt
            prio = sh.get("prio", "E")
            prio_map[sid] = prio
            frames = int(sh.get("frames") or base_frames)
            clip = {"id": sid, "f0": pos, "frames": frames, "xfade": 0 if si == 0 else xf}
            clips.append(clip)
            pos += frames - (xf if si < n_shots - 1 else 0)
        plan_ch.append({
            "ch": ci,
            "number": _chapter_number_label(ci, ch),
            "name": name,
            "tagline": ch.get("tagline", ""),
            "music": music,
            "card": {"f0": card_f0, "frames": card_frames},
            "clips": clips,
            "f0": card_f0,
            "f1": pos,
        })
    end_f0 = pos
    end_frames = int(round(float(tl["end_s"]) * fps))
    pos += end_frames
    plan = {
        "fps": fps,
        "native_fps": native,
        "num_frames": nf,
        "steps": int(v["steps"]),
        "guidance": float(v["guidance"]),
        "width": int(v["width"]),
        "height": int(v["height"]),
        "out_w": int(v["out_width"]),
        "out_h": int(v["out_height"]),
        "slow": slow,
        "xfade_frames": xf,
        "keep_total": bool(tl.get("keep_total", False)),
        "total_f": int(pos),
        "title": {"f0": 0, "frames": title_frames},
        "chapters": plan_ch,
        "end": {"f0": end_f0, "frames": end_frames},
        "shot_frames": {c["id"]: c["frames"] for ch in plan_ch for c in ch["clips"]},
        "prio": prio_map,
        "meta": cfg["meta"],
        "grade": cfg.get("grade", {}),
        "score": cfg.get("score", {}),
        "output": cfg.get("output", {}),
        "order": job_order_plan(plan_ch, prio_map),
    }
    return plan, prompts


def job_order_plan(plan_ch, prio_map):
    ess = []
    extras_by_ch = []
    for ch in plan_ch:
        ex = []
        for c in ch["clips"]:
            if prio_map.get(c["id"], "E") == "E":
                ess.append(c["id"])
            else:
                ex.append(c["id"])
        extras_by_ch.append(ex)
    inter = []
    while any(extras_by_ch):
        for ex in extras_by_ch:
            if ex:
                inter.append(ex.pop(0))
    return ess + inter


def marks_from_plan(plan):
    fps = float(plan["fps"])
    t = plan["title"]
    marks = {"title": (t["f0"] / fps, (t["f0"] + t["frames"]) / fps), "chapters": [], "end": None}
    for ch in plan["chapters"]:
        marks["chapters"].append((ch["ch"], ch["f0"] / fps, ch["f1"] / fps, ch["music"]))
    e = plan["end"]
    marks["end"] = (e["f0"] / fps, (e["f0"] + e["frames"]) / fps)
    return marks


def shot_seconds_estimate(num_frames, steps=4):
    if steps != 4:
        return 0.19 * num_frames * num_frames / 8.0 + 2.1 * num_frames
    l = (num_frames - 1) / 4.0 + 1.0
    return 0.19 * l * l + 2.1 * l


def estimate_minutes(plan, ngpu=2):
    n = len(plan["order"])
    per = shot_seconds_estimate(plan["num_frames"], plan["steps"])
    gen = (math.ceil(n / max(1, ngpu)) * per * 1.03 + 75.0) / 60.0
    dur = plan["total_f"] / float(plan["fps"])
    asm = 2.0 + dur * 0.009
    return {"clips": n, "seconds_per_clip": round(per, 1), "gen_min": round(gen, 1),
            "assemble_min": round(asm, 1), "total_min": round(gen + asm, 1), "film_seconds": round(dur, 2)}


def load_plan(work):
    with open(os.path.join(work, "filmplan.json")) as f:
        return json.load(f)
