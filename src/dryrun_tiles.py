"""dryrun_tiles.py - download one MSI-H slide, tile at 20x, save a montage, delete slide."""
import json, os, shutil, sys, time, urllib.request
import numpy as np
from PIL import Image
import openslide
import pandas as pd

TARGET_MPP = 0.5          # ~20x
TILE = 256                # tile size in pixels at 20x
MONTAGE_N = 64            # tiles to show
TISSUE_FRAC = 0.25        # min fraction of tissue in a tile to keep it

os.makedirs("data/dryrun", exist_ok=True)
os.makedirs("tmp", exist_ok=True)

man = pd.read_csv("data/slide_manifest.csv")
row = man[man["label"] == "MSI-H"].iloc[0]
file_id, fname, patient = row["file_id"], row["file_name"], row["patient_id"]
print("Test slide:", fname)
print("Patient:", patient, "| label: MSI-H")

# --- download the slide (streamed to disk) ---
svs = os.path.join("tmp", fname)
if not os.path.exists(svs):
    url = "https://api.gdc.cancer.gov/data/" + file_id
    print("Downloading ... (this is the slow part)")
    t0 = time.time()
    with urllib.request.urlopen(url, timeout=1200) as r, open(svs, "wb") as f:
        shutil.copyfileobj(r, f, length=1024 * 1024)
    print("Downloaded", round(os.path.getsize(svs) / 1e6, 1), "MB in", round(time.time() - t0), "s")

slide = openslide.OpenSlide(svs)
W, H = slide.dimensions
props = slide.properties
mpp = props.get("openslide.mpp-x") or props.get("aperio.MPP")
mpp = float(mpp) if mpp else None
objp = props.get("openslide.objective-power")
if mpp is None:
    mpp = 0.25 if str(objp) == "40" else 0.5
    print("WARNING: no mpp in file, assumed", mpp, "from objective", objp)
patch_l0 = int(round(TILE * TARGET_MPP / mpp))
print("Dimensions:", W, "x", H, "| mpp:", round(mpp, 4), "| objective:", objp)
print("Level-0 tile size:", patch_l0, "px  ->  resized to", TILE, "at 20x")

# --- tissue mask from a thumbnail (Otsu on saturation) ---
tw = min(4000, W); th = int(H * tw / W)
thumb = slide.get_thumbnail((tw, th)).convert("RGB")
thumb.save("data/dryrun/thumbnail.png")
sat = np.asarray(thumb.convert("HSV"))[:, :, 1].astype(np.uint8)

def otsu(g):
    hist, _ = np.histogram(g, bins=256, range=(0, 256))
    tot = g.size; sall = np.dot(np.arange(256), hist)
    wB = 0.0; sumB = 0.0; best = 0.0; thr = 0
    for t in range(256):
        wB += hist[t]
        if wB == 0: continue
        wF = tot - wB
        if wF == 0: break
        sumB += t * hist[t]
        mB = sumB / wB; mF = (sall - sumB) / wF
        v = wB * wF * (mB - mF) ** 2
        if v > best: best = v; thr = t
    return thr

mask = sat > max(otsu(sat), 8)
ds = W / tw   # level0 -> thumbnail downsample

# --- find tissue tiles on the grid ---
coords = []
for y in range(0, H - patch_l0, patch_l0):
    for x in range(0, W - patch_l0, patch_l0):
        ty0, ty1 = int(y / ds), int((y + patch_l0) / ds)
        tx0, tx1 = int(x / ds), int((x + patch_l0) / ds)
        cell = mask[ty0:ty1, tx0:tx1]
        if cell.size and cell.mean() >= TISSUE_FRAC:
            coords.append((x, y))
print("Grid tiles:", ((H // patch_l0) * (W // patch_l0)), "| tissue tiles:", len(coords))
if not coords:
    sys.exit("No tissue tiles found - something is off; tell me and don't delete the slide.")

# --- build a montage of sampled tiles ---
idx = np.linspace(0, len(coords) - 1, min(MONTAGE_N, len(coords))).astype(int)
cols = 8; rows = int(np.ceil(len(idx) / cols))
montage = Image.new("RGB", (cols * TILE, rows * TILE), (255, 255, 255))
for i, k in enumerate(idx):
    x, y = coords[k]
    tile = slide.read_region((x, y), 0, (patch_l0, patch_l0)).convert("RGB").resize((TILE, TILE))
    montage.paste(tile, ((i % cols) * TILE, (i // cols) * TILE))
montage.save("data/dryrun/tile_montage.png")
slide.close()

# --- clean up the slide ---
os.remove(svs)
print("================================================================")
print("  Dry run complete. Slide deleted; disk clean.")
print("  Look at these two files with your histotech eye:")
print("    data/dryrun/thumbnail.png     (whole slide)")
print("    data/dryrun/tile_montage.png  (64 sampled 20x tiles)")
print("================================================================")