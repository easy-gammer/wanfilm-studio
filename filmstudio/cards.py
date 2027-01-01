import os, math, random
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W, H = 1280, 720

GOLD = (240, 217, 168)
GOLD2 = (201, 162, 94)
MUTED = (154, 133, 95)
EMBER = (255, 138, 60)

FONT_CANDIDATES = {
    "bold": ["/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
             "/system/fonts/NotoSerif-Bold.ttf"],
    "regular": ["/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
                "/system/fonts/NotoSerif-Regular.ttf"],
    "italic": ["/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf",
               "/system/fonts/NotoSerif-Italic.ttf"],
    "bolditalic": ["/usr/share/fonts/truetype/liberation/LiberationSerif-BoldItalic.ttf",
                   "/system/fonts/NotoSerif-BoldItalic.ttf"],
}

def font(style, size):
    for p in FONT_CANDIDATES[style]:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()

def tracked_width(fnt, text, tracking):
    w = 0
    for i, ch in enumerate(text):
        bb = fnt.getbbox(ch)
        w += (bb[2] - bb[0]) if bb else fnt.getlength(ch)
        if i < len(text) - 1:
            w += tracking
    return w

def draw_tracked(draw, cx, y, text, fnt, fill, tracking=0, anchor_top=True):
    total = tracked_width(fnt, text, tracking)
    x = cx - total / 2
    for ch in text:
        bb = fnt.getbbox(ch)
        w = (bb[2] - bb[0]) if bb else fnt.getlength(ch)
        draw.text((x - (bb[0] if bb else 0), y), ch, font=fnt, fill=fill)
        x += w + tracking
    return total

def fit_font(style, text, max_size, min_size, max_width, tracking_ratio=0.06):
    for size in range(max_size, min_size - 1, -2):
        fnt = font(style, size)
        tr = max(1, int(size * tracking_ratio))
        if tracked_width(fnt, text, tr) <= max_width:
            return fnt, tr
    fnt = font(style, min_size)
    return fnt, max(1, int(min_size * tracking_ratio))

def background(seed=7, glow_center=(0.5, 0.42), glow_strength=1.0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # vertical gradient
    base = np.zeros((H, W, 3), dtype=np.float32)
    top = np.array([9, 7, 7], dtype=np.float32)
    bot = np.array([26, 15, 11], dtype=np.float32)
    t = (yy / (H - 1))[..., None]
    base[:] = top * (1 - t) + bot * t
    # warm radial glow
    cx, cy = glow_center[0] * W, glow_center[1] * H
    r = np.sqrt(((xx - cx) / (W * 0.55)) ** 2 + ((yy - cy) / (H * 0.62)) ** 2)
    g = np.exp(-(r ** 2) * 2.2) * glow_strength
    glow_col = np.array([118, 44, 16], dtype=np.float32)
    base += g[..., None] * glow_col * 0.42
    # secondary crimson glow bottom
    r2 = np.sqrt(((xx - W * 0.5) / (W * 0.7)) ** 2 + ((yy - H * 1.05) / (H * 0.45)) ** 2)
    g2 = np.exp(-(r2 ** 2) * 3.0)
    base += g2[..., None] * np.array([70, 10, 6], dtype=np.float32) * 0.5
    # fine grain
    grain = rng.normal(0, 5.0, (H, W, 1)).astype(np.float32)
    base += grain
    # vignette
    vig = 1.0 - 0.55 * np.clip((r - 0.55) / 0.7, 0, 1) ** 1.5
    base *= vig[..., None]
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGB").convert("RGBA")

def add_embers(img, seed=11, n=140):
    rng = random.Random(seed)
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    for _ in range(n):
        x = rng.uniform(0, W)
        y = rng.uniform(H * 0.25, H * 1.0)
        rad = rng.choice([1, 1, 1, 2, 2, 3, 4])
        a = rng.randint(40, 190)
        col = (255, rng.randint(110, 180), rng.randint(30, 90), a)
        d.ellipse([x - rad, y - rad, x + rad, y + rad], fill=col)
    # few large soft bokeh embers
    for _ in range(14):
        x = rng.uniform(0, W)
        y = rng.uniform(H * 0.35, H)
        rad = rng.uniform(5, 13)
        a = rng.randint(18, 46)
        d.ellipse([x - rad, y - rad, x + rad, y + rad], fill=(255, 120, 40, a))
    overlay = overlay.filter(ImageFilter.GaussianBlur(1.3))
    img.alpha_composite(overlay)

def add_scratches(img, seed=23, n=70):
    rng = random.Random(seed)
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    for _ in range(n):
        x = rng.uniform(0, W); y = rng.uniform(0, H)
        ln = rng.uniform(10, 140); ang = rng.uniform(-0.12, 0.12) + (math.pi / 2 if rng.random() < 0.25 else 0)
        x2, y2 = x + math.cos(ang) * ln, y + math.sin(ang) * ln
        a = rng.randint(6, 16)
        d.line([x, y, x2, y2], fill=(220, 200, 170, a), width=1)
    img.alpha_composite(overlay.filter(ImageFilter.GaussianBlur(0.4)))

def border(draw, inset=34, alpha=105):
    col = (184, 147, 74, alpha)
    draw.rectangle([inset, inset, W - inset, H - inset], outline=col, width=1)
    i2 = inset + 6
    draw.rectangle([i2, i2, W - i2, H - i2], outline=(184, 147, 74, max(20, alpha // 3)), width=1)
    L = 34
    for (cx, cy, dx, dy) in [(inset, inset, 1, 1), (W - inset, inset, -1, 1), (inset, H - inset, 1, -1), (W - inset, H - inset, -1, -1)]:
        draw.line([cx + dx * 0, cy, cx + dx * L, cy], fill=(212, 175, 100, 200), width=2)
        draw.line([cx, cy + dy * 0, cx, cy + dy * L], fill=(212, 175, 100, 200), width=2)

def divider(draw, cx, y, half=190, color=GOLD2, alpha=170):
    draw.line([cx - half, y, cx - 16, y], fill=color + (alpha,), width=1)
    draw.line([cx + 16, y, cx + half, y], fill=color + (alpha,), width=1)
    s = 7
    draw.polygon([(cx, y - s), (cx + s, y), (cx, y + s), (cx - s, y)], outline=color + (230,), fill=(120, 40, 20, 200))
    draw.polygon([(cx, y - 3), (cx + 3, y), (cx, y + 3), (cx - 3, y)], fill=(240, 200, 140, 230))

def card_title(path, title="THE WARRIOR'S OATH", subtitle="A Chronicle of Fire, Blood and Dawn",
               kicker="A WAN 2.1 TEXT-TO-VIDEO FILM", footer="GENERATED ENTIRELY ON KAGGLE  ·  10:00",
               seed=7):
    img = background(seed=seed, glow_center=(0.5, 0.40), glow_strength=1.15)
    add_embers(img, seed=seed + 4, n=170); add_scratches(img, seed=seed + 16)
    d = ImageDraw.Draw(img, "RGBA"); border(d)
    f_small = font("regular", 23)
    draw_tracked(d, W / 2, 168, kicker, f_small, MUTED + (235,), tracking=9)
    divider(d, W / 2, 233, half=230)
    f_title, tr = fit_font("bold", title, 104, 56, W - 220, 0.045)
    draw_tracked(d, W / 2, 280, title, f_title, GOLD + (255,), tracking=tr)
    divider(d, W / 2, 438, half=160, alpha=130)
    f_sub, tsub = fit_font("italic", subtitle, 33, 22, W - 240, 0.030)
    draw_tracked(d, W / 2, 468, subtitle, f_sub, (226, 200, 154, 235), tracking=max(1, tsub))
    f_foot = font("regular", 19)
    draw_tracked(d, W / 2, 632, footer, f_foot, MUTED + (215,), tracking=7)
    img.convert("RGB").save(path, quality=95)
    return path

def card_chapter(path, number_label, title, tagline, seed=31):
    img = background(seed=seed, glow_center=(0.5, 0.46), glow_strength=0.95)
    add_embers(img, seed=seed + 5, n=110); add_scratches(img, seed=seed + 9)
    d = ImageDraw.Draw(img, "RGBA"); border(d)
    f_ch = font("regular", 30)
    draw_tracked(d, W / 2, 196, number_label, f_ch, GOLD2 + (240,), tracking=12)
    divider(d, W / 2, 258, half=120, alpha=120)
    f_title, tr = fit_font("bold", title, 82, 44, W - 240, 0.055)
    draw_tracked(d, W / 2, 302, title, f_title, GOLD + (255,), tracking=tr)
    divider(d, W / 2, 446, half=150, alpha=120)
    f_tag, ttag = fit_font("italic", tagline, 31, 21, W - 220, 0.032)
    draw_tracked(d, W / 2, 478, tagline, f_tag, (222, 196, 150, 230), tracking=max(1, ttag))
    img.convert("RGB").save(path, quality=95)
    return path

def card_end(path, title="THE END", line="Every oath is paid in fire.",
             footer1="WAN 2.1 T2V 1.3B DISTILL  ·  FOUR-STEP FLOW MATCHING",
             footer2="TEXT-TO-VIDEO  ·  GENERATED ON KAGGLE  ·  2026", seed=57):
    img = background(seed=seed, glow_center=(0.5, 0.50), glow_strength=1.0)
    add_embers(img, seed=seed + 4, n=140); add_scratches(img, seed=seed + 8)
    d = ImageDraw.Draw(img, "RGBA"); border(d)
    f_title, tr = fit_font("bold", title, 112, 60, W - 300, 0.09)
    draw_tracked(d, W / 2, 232, title, f_title, GOLD + (255,), tracking=tr)
    divider(d, W / 2, 392, half=180, alpha=140)
    f_sub, tsub = fit_font("italic", line, 33, 22, W - 240, 0.030)
    draw_tracked(d, W / 2, 424, line, f_sub, (226, 200, 154, 235), tracking=max(1, tsub))
    f_c = font("regular", 19)
    draw_tracked(d, W / 2, 566, footer1, f_c, MUTED + (215,), tracking=6)
    draw_tracked(d, W / 2, 600, footer2, f_c, MUTED + (195,), tracking=6)
    img.convert("RGB").save(path, quality=95)
    return path

CHAPTER_TAGLINES = {
    0: "Where the fire once slept.",
    1: "Before the fire, there was home.",
    2: "When the sky turned black.",
    3: "A promise written in ash.",
    4: "The banners rise.",
    5: "Ten thousand footsteps. One purpose.",
    6: "The first blood soaks the earth.",
    7: "Stone cannot stand forever.",
    8: "The night the light nearly died.",
    9: "Two blades. One dawn.",
    10: "After the fire, the light.",
}

ROMAN = {0: "PROLOGUE", 1: "CHAPTER I", 2: "CHAPTER II", 3: "CHAPTER III", 4: "CHAPTER IV", 5: "CHAPTER V",
         6: "CHAPTER VI", 7: "CHAPTER VII", 8: "CHAPTER VIII", 9: "CHAPTER IX", 10: "CHAPTER X"}

if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_cards")
    os.makedirs(out, exist_ok=True)
    card_title(os.path.join(out, "title.png"))
    card_chapter(os.path.join(out, "ch1.png"), ROMAN[1], "THE EMBER VILLAGE", CHAPTER_TAGLINES[1], seed=31)
    card_chapter(os.path.join(out, "ch9.png"), ROMAN[9], "THE DUEL", CHAPTER_TAGLINES[9], seed=41)
    card_end(os.path.join(out, "end.png"))
    print("saved to", out)
