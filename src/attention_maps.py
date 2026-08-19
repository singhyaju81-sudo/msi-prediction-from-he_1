"""attention_maps.py - top-attention tile montages + heatmaps for confident MSI-H calls."""
import os, time, urllib.request, urllib.error
import numpy as np
import pandas as pd
import h5py
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import openslide

N_SLIDES = 3
TOPK = 24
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

t = oof[(oof["label_bin"] == 1) & (oof["prob"] >= 0.5)].copy()
t = t.sort_values("prob", ascending=False)
t = t.merge(dataset[["patient_id", "slide", "h5_path"]], on="patient_id", how="left")
t = t.merge(man[["patient_id", "file_id", "file_size"]], on="patient_id", how="left")
t = t.head(N_SLIDES).reset_index(drop=True)
print("Target slides (confident correct MSI-H):")
for _, r in t.iterrows():
    print("  ", r["patient_id"], "| prob", round(r["prob"], 3), "| fold", int(r["fold"]),
          "| file_id", str(r["file_id"])[:8])

def download(file_id, fname, expected_size):
    dst = os.path.join("tmp", fname)
    url = "https://api.gdc.cancer.gov/data/" + str(file_id)
    for attempt in range(1, 9):
        have = os.path.getsize(dst) if os.path.exists(dst) else 0
        if expected_size and have >= expected_size:
            print("   complete:", round(have / 1e6), "MB")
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
        print("   FAILED to fully download after retries")
        return None
    return dst

for _, r in t.iterrows():
    stem = r["slide"]
    if pd.isna(r["file_id"]):
        print("Skipping", stem, "- no file_id")
        continue
    print("Processing", stem)
    with h5py.File(r["h5_path"], "r") as f:
        feats = np.asarray(f["features"][0], dtype=np.float32)
        coords = np.asarray(f["coords"][0])
        ps_attr = f["coords"].attrs.get("patch_size_level0", None)

    model = GatedAttentionMIL().to(device)
    model.load_state_dict(torch.load("models/fold" + str(int(r["fold"])) + ".pt"))
    model.eval()
    with torch.no_grad():
        _, attn = model(torch.from_numpy(feats).to(device))
    attn = attn.cpu().numpy()

    exp = int(r["file_size"]) if not pd.isna(r["file_size"]) else 0
    svs = download(r["file_id"], stem + ".svs", exp)
    if svs is None:
        continue
    slide = openslide.OpenSlide(svs)
    W, H = slide.dimensions
    mpp = slide.properties.get("openslide.mpp-x") or slide.properties.get("aperio.MPP")
    mpp = float(mpp) if mpp else 0.5
    ps = int(ps_attr) if ps_attr is not None else int(round(256 * 0.5 / mpp))
    print("   patches:", len(attn), "| level-0 patch px:", ps, "| mpp:", round(mpp, 4))

    top = np.argsort(attn)[-TOPK:][::-1]
    cols, rows = 6, int(np.ceil(TOPK / 6))
    mont = Image.new("RGB", (cols * 256, rows * 256), (255, 255, 255))
    for k, idx in enumerate(top):
        x, y = int(coords[idx][0]), int(coords[idx][1])
        tile = slide.read_region((x, y), 0, (ps, ps)).convert("RGB").resize((256, 256))
        mont.paste(tile, ((k % cols) * 256, (k // cols) * 256))
    mont.save("data/attention/" + stem + "_TOP.png")

    tw = 1500
    thumb = slide.get_thumbnail((tw, int(H * tw / W))).convert("RGB")
    dsf = W / thumb.size[0]
    fig, ax = plt.subplots(figsize=(9, 9 * thumb.size[1] / thumb.size[0]))
    ax.imshow(thumb)
    vmax = np.percentile(attn, 99)
    sc = ax.scatter(coords[:, 0] / dsf, coords[:, 1] / dsf, c=attn, cmap="inferno",
                    s=8, alpha=0.6, vmax=vmax)
    fig.colorbar(sc, ax=ax, fraction=0.03)
    ax.set_title(stem + "  (prob " + str(round(r["prob"], 3)) + ")")
    ax.axis("off")
    fig.savefig("data/attention/" + stem + "_HEATMAP.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    slide.close()
    print("   saved TOP montage + HEATMAP")

print("Done. See data/attention/")