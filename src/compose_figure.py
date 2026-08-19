"""compose_figure.py - build the labeled attention composite from full-res montages."""
import os
from PIL import Image, ImageDraw, ImageFont

AT = "data/attention"
MSIH = "TCGA-G4-6628-01Z-00-DX1"
MSS = "TCGA-D5-6539-01Z-00-DX1"

paths = {
    "high": os.path.join(AT, MSIH + "_TOP.png"),
    "low": os.path.join(AT, MSIH + "_LOWATTN.png"),
    "mss": os.path.join(AT, MSS + "_MSS_TOP.png"),
    "heat": os.path.join(AT, MSIH + "_HEATMAP.png"),
}
for k, p in paths.items():
    if not os.path.exists(p):
        raise SystemExit("Missing: " + p)

msih_high = Image.open(paths["high"]).convert("RGB")
msih_low = Image.open(paths["low"]).convert("RGB")
mss_high = Image.open(paths["mss"]).convert("RGB")
heatmap = Image.open(paths["heat"]).convert("RGB")

def font(sz, bold=True):
    opts = ["C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"]
    for p in opts:
        try:
            return ImageFont.truetype(p, sz)
        except Exception:
            pass
    return ImageFont.load_default()

PANEL_W = 560
GAP = 18
MARGIN = 34
LABEL_H = 34
CAP_H = 30
TITLE_H = 60
INK = (25, 25, 25)
C_MSIH = (183, 28, 28)
C_MSS = (21, 101, 192)
C_NEU = (90, 90, 90)

def scaled(im, w):
    h = round(im.height * w / im.width)
    return im.resize((w, h))

p_high = scaled(msih_high, PANEL_W)
p_low = scaled(msih_low, PANEL_W)
p_mss = scaled(mss_high, PANEL_W)
top_h = max(p_high.height, p_low.height, p_mss.height)
row_w = MARGIN * 2 + PANEL_W * 3 + GAP * 2
content_w = row_w - MARGIN * 2
p_heat = scaled(heatmap, content_w)
total_h = TITLE_H + MARGIN + LABEL_H + top_h + CAP_H + GAP * 2 + LABEL_H + p_heat.height + CAP_H + MARGIN

canvas = Image.new("RGB", (row_w, total_h), (255, 255, 255))
d = ImageDraw.Draw(canvas)
d.text((MARGIN, 20), "Attention-MIL interpretability: what the model attends to (MSI-H vs MSS)", font=font(26), fill=INK)

def strip(x, y, w, color, text):
    d.rectangle([x, y, x + w, y + LABEL_H], fill=color)
    tf = font(18)
    tb = d.textbbox((0, 0), text, font=tf)
    d.text((x + (w - (tb[2] - tb[0])) // 2, y + (LABEL_H - (tb[3] - tb[1])) // 2 - tb[1]), text, font=tf, fill=(255, 255, 255))

def cap(x, y, w, text):
    cf = font(15, bold=False)
    tb = d.textbbox((0, 0), text, font=cf)
    d.text((x + (w - (tb[2] - tb[0])) // 2, y + 6), text, font=cf, fill=INK)

y0 = TITLE_H + MARGIN
xs = [MARGIN, MARGIN + PANEL_W + GAP, MARGIN + 2 * (PANEL_W + GAP)]
strip(xs[0], y0, PANEL_W, C_MSIH, "MSI-H  -  HIGH attention")
strip(xs[1], y0, PANEL_W, C_NEU, "MSI-H  -  LOW attention (ignored)")
strip(xs[2], y0, PANEL_W, C_MSS, "MSS  -  HIGH attention")
yi = y0 + LABEL_H
canvas.paste(p_high, (xs[0], yi + (top_h - p_high.height) // 2))
canvas.paste(p_low, (xs[1], yi + (top_h - p_low.height) // 2))
canvas.paste(p_mss, (xs[2], yi + (top_h - p_mss.height) // 2))
yc = yi + top_h
cap(xs[0], yc, PANEL_W, "Poorly-differentiated / solid tumour")
cap(xs[1], yc, PANEL_W, "Muscle, stroma, fat (non-diagnostic)")
cap(xs[2], yc, PANEL_W, "Conventional gland-forming tumour")
yh = yc + CAP_H + GAP * 2
strip(MARGIN, yh, content_w, C_MSIH, "MSI-H slide  -  whole-slide attention map (bright = high attention)")
canvas.paste(p_heat, (MARGIN, yh + LABEL_H))
cap(MARGIN, yh + LABEL_H + p_heat.height, content_w, "Attention concentrates in a focal tumour band; the rest of the section is largely ignored.")

canvas.save("figure_attention_composite.png", dpi=(150, 150))
print("Saved figure_attention_composite.png", canvas.size)