"""contrast_maps.py - MSS top-attention montages + low-attention tiles from an MSI-H slide."""
import os, time, urllib.request
import numpy as np
import pandas as pd
import h5py
import torch
import torch.nn as nn
from PIL import Image
import openslide

N_MSS = 2
TOPK = 24
MSIH_SLIDE = "TCGA-G4-6628-01Z-00-DX1"   # the one already downloaded, for low-attention view
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs("data/attention", exist_ok=True)
os.makedirs("tmp", exist_ok=True)

class GatedAttentionMIL(nn.Module):
    def __init__(self, in_dim=1536, hidden=512, attn_dim=256, dropout=0.25):
        super().__init__()
        self.feature = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.attn_V = nn.Linear(hidden, attn_dim)
        self.attn_U = nn.Linear(hidden, attn_dim)
        self.attn_w = nn.Linear(attn_dim, 1)
        self.classifier = nn.Linear(hidden, 1)
    def forward(self, x):
        h = self.feature(x)
        a = self.attn_w(torch.tanh(self.attn_V(h)) * torch.sigmoid(self.attn_U(h)))
        a = torch.softmax(a, dim=0)
        z = (a * h).sum(dim=0, keepdim=True)
        return self.classifier(z).view(1), a.squeeze(1)

oof = pd.read_csv("data/oof_predictions.csv")
dataset = pd.read_csv("data/dataset.csv")
man = pd.read_csv("data/slide_manifest.csv")

def download(file_id, fname, expected_size):
    dst = os.path.join("tmp", fname)
    url = "https://api.gdc.cancer.gov/data/" + str(file_id)
    for attempt in range(1, 9):
        have = os.path.getsize(dst) if os.path.exists(dst) else 0
        if expected_size and have >= expected_size:
            return dst
        headers = {"User-Agent": "Mozilla/5.0"}
        if have > 0:
            headers["Range"] = "bytes=" + str(have) + "-"
            print("   resuming from", round(have / 1e6), "MB (attempt", str(attempt) + ")")
        try:
            req = urllib.request.Request(url, headers=headers)
            mode = "ab" if have > 0 else "wb"
            with urllib.request.urlopen(req, timeout=120) as r, open(dst, mode) as f:
                done = have
                while True:
                    chunk = r.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if done % (50 * 1024 * 1024) < (1024 * 1024):
                        print("     downloaded", round(done / 1e6), "MB")
        except Exception as e:
            print("   drop:", type(e).__name__, "- retrying in 5s")
            time.sleep(5)
            continue
    final = os.path.getsize(dst) if os.path.exists(dst) else 0
    if expected_size and final < expected_size:
        return None
    return dst

def montage_tiles(slide, coords, idxs, ps, out_path):
    cols, rows = 6, int(np.ceil(len(idxs) / 6))
    mont = Image.new("RGB", (cols * 256, rows * 256), (255, 255, 255))
    for k, idx in enumerate(idxs):
        x, y = int(coords[idx][0]), int(coords[idx][1])
        tile = slide.read_region((x, y), 0, (ps, ps)).convert("RGB").resize((256, 256))
        mont.paste(tile, ((k % cols) * 256, (k // cols) * 256))
    mont.save(out_path)

def get_row(slide_stem):
    d = dataset[dataset["slide"] == slide_stem].iloc[0]
    o = oof[oof["patient_id"] == d["patient_id"]].iloc[0]
    m = man[man["patient_id"] == d["patient_id"]].iloc[0]
    return d, o, m

def process(slide_stem, mode):
    d, o, m = get_row(slide_stem)
    print("Processing", slide_stem, "|", mode, "| label",
          ("MSI-H" if d["label_bin"] == 1 else "MSS"), "| prob", round(o["prob"], 3))
    with h5py.File(d["h5_path"], "r") as f:
        feats = np.asarray(f["features"][0], dtype=np.float32)
        coords = np.asarray(f["coords"][0])
        ps_attr = f["coords"].attrs.get("patch_size_level0", None)
    model = GatedAttentionMIL().to(device)
    model.load_state_dict(torch.load("models/fold" + str(int(o["fold"])) + ".pt"))
    model.eval()
    with torch.no_grad():
        _, attn = model(torch.from_numpy(feats).to(device))
    attn = attn.cpu().numpy()
    svs = download(m["file_id"], slide_stem + ".svs",
                   int(m["file_size"]) if not pd.isna(m["file_size"]) else 0)
    if svs is None:
        print("   download failed - skipping"); return
    slide = openslide.OpenSlide(svs)
    mpp = slide.properties.get("openslide.mpp-x") or slide.properties.get("aperio.MPP")
    mpp = float(mpp) if mpp else 0.5
    ps = int(ps_attr) if ps_attr is not None else int(round(256 * 0.5 / mpp))
    if mode == "top":
        idxs = np.argsort(attn)[-TOPK:][::-1]
        out = "data/attention/" + slide_stem + "_MSS_TOP.png"
    else:
        idxs = np.argsort(attn)[:TOPK]
        out = "data/attention/" + slide_stem + "_LOWATTN.png"
    montage_tiles(slide, coords, idxs, ps, out)
    slide.close()
    print("   saved", out)

# 1) low-attention tiles from the already-downloaded MSI-H slide
process(MSIH_SLIDE, "low")

# 2) top-attention tiles from the most confident correct MSS slides
mss = oof[(oof["label_bin"] == 0)].copy().sort_values("prob").head(N_MSS)
mss = mss.merge(dataset[["patient_id", "slide"]], on="patient_id", how="left")
for _, r in mss.iterrows():
    process(r["slide"], "top")

print("Done. New files in data/attention/ : *_LOWATTN.png and *_MSS_TOP.png")