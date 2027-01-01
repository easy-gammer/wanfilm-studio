import json

FPS = 24
TOTAL_F = 14400
TITLE_F = 168
CHCARD_F = 78
END_F = 240
XFADE_F = 10
NATIVE_FPS = 16
NF = 49


def shot_frames(shots):
    nch = len(set(s["ch"] for s in shots))
    target = TOTAL_F - (TITLE_F + nch * CHCARD_F + END_F) + XFADE_F * (len(shots) - nch)
    over = (149 * sum(1 for s in shots if s["prio"] == "E") + 148 * sum(1 for s in shots if s["prio"] != "E")) - target
    fr = {s["id"]: (149 if s["prio"] == "E" else 148) for s in shots}
    extras = [s["id"] for s in shots if s["prio"] != "E"]
    i = len(extras) - 1
    while over != 0 and i >= 0:
        step = 1 if over > 0 else -1
        fr[extras[i]] += -step
        over -= step
        i -= 1
    if over != 0:
        raise RuntimeError("shot frame budget cannot be balanced: %d" % over)
    return fr


def build_plan(shots_mod):
    shots = shots_mod.SHOTS
    chapters = shots_mod.CHAPTERS
    fr = shot_frames(shots)
    pos = TITLE_F
    plan = {"fps": FPS, "total_f": TOTAL_F, "title": {"f0": 0, "frames": TITLE_F},
            "chapters": [], "end": None, "shot_frames": fr,
            "order": [s["id"] for s in shots_mod.job_order()]}
    for ch, name in chapters:
        ch_shots = [s for s in shots if s["ch"] == ch]
        card = {"f0": pos, "frames": CHCARD_F}
        pos += CHCARD_F
        clips = []
        for k, s in enumerate(ch_shots):
            f = fr[s["id"]]
            clips.append({"id": s["id"], "f0": pos, "frames": f, "xfade": 0 if k == 0 else XFADE_F})
            pos += f - (XFADE_F if k < len(ch_shots) - 1 else 0)
        plan["chapters"].append({"ch": ch, "name": name, "card": card, "clips": clips, "f0": card["f0"], "f1": pos})
    plan["end"] = {"f0": pos, "frames": END_F}
    pos += END_F
    if pos != TOTAL_F:
        raise RuntimeError("timeline mismatch: %d != %d" % (pos, TOTAL_F))
    return plan


def marks_from_plan(plan):
    fps = float(plan["fps"])
    t = plan["title"]
    marks = {"title": (t["f0"] / fps, (t["f0"] + t["frames"]) / fps), "chapters": [], "end": None}
    for c in plan["chapters"]:
        marks["chapters"].append((c["ch"], c["f0"] / fps, c["f1"] / fps))
    e = plan["end"]
    marks["end"] = (e["f0"] / fps, (e["f0"] + e["frames"]) / fps)
    return marks


def slow_params(n_frames):
    f_inter = (n_frames * float(NATIVE_FPS) / NF) * 1.015 + 0.4
    p = f_inter / FPS
    return p, f_inter


if __name__ == "__main__":
    import score
    import shots
    plan = build_plan(shots)
    print("total_f", plan["end"]["f0"] + plan["end"]["frames"], "chapter joins ok")
    print("frames sum", sum(plan["shot_frames"].values()), "min", min(plan["shot_frames"].values()), "max", max(plan["shot_frames"].values()))
    for c in plan["chapters"]:
        print(c["ch"], c["name"], "card@%.2f" % (c["card"]["f0"] / FPS), "end@%.2fs" % (c["f1"] / FPS), "clips", len(c["clips"]))
    marks = marks_from_plan(plan)
    print("marks title", marks["title"], "end", marks["end"])
    print("first marks", marks["chapters"][:3])
    json.dump(plan, open("filmplan_test.json", "w"))
    print("slow params 149:", tuple(round(x, 4) for x in slow_params(149)), "148:", tuple(round(x, 4) for x in slow_params(148)), "147:", tuple(round(x, 4) for x in slow_params(147)))
