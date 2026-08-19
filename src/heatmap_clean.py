"""heatmap_clean.py - clean whole-slide attention overlay (no scatter blocks)."""
import os
import numpy as np
import pandas as pd
import h5py
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import openslide

SLIDE = "TCGA-G4-6628-01Z-00-DX1"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

ds = pd.read_csv("data/dataset.csv")
oof = pd.read_csv("data/oof_predictions.csv")
row = ds[ds["slide"] == SLIDE].iloc[0]
orow = oof[oof["patient_id"] == row["patient_id"]].iloc[0]
fold = int(orow["fold"])
prob = float(orow["prob"])

with h5py.File(row["h5_path"], "r") as f:
    feats = np.asarray(f["features"][0], dtype=np.float32)
    coords = np.asarray(f["coords"][0]).astype(float)
    ps = int(f["coords"].attrs.get("patch_size_level0", 512))

model = GatedAttentionMIL().to(device)
model.load_state_dict(torch.load("models/fold" + str(fold) + ".pt"))
model.eval()
with torch.no_grad():
    _, attn = model(torch.from_numpy(feats).to(device))
attn = attn.cpu().numpy()
lo = np.percentile(attn, 1)
hi = np.percentile(attn, 99)
attn_n = np.clip((attn - lo) / (hi - lo + 1e-9), 0, 1)

svs = os.path.join("tmp", SLIDE + ".svs")
slide = openslide.OpenSlide(svs)
W, H = slide.dimensions
TW = 1600
thumb = slide.get_thumbnail((TW, int(H * TW / W))).convert("RGB")
tw, th = thumb.size
dsf = W / tw
cell = ps / dsf

gy = int(np.ceil(th / cell))
gx = int(np.ceil(tw / cell))
grid = np.zeros((gy, gx), dtype=np.float32)
cnt = np.zeros((gy, gx), dtype=np.float32)
for (x, y), a in zip(coords, attn_n):
    j = int((x / dsf) // cell)
    i = int((y / dsf) // cell)
    if 0 <= i < gy and 0 <= j < gx:
        grid[i, j] = grid[i, j] + a
        cnt[i, j] = cnt[i, j] + 1
m = cnt > 0
grid[m] = grid[m] / cnt[m]

blk = int(round(cell))
big = np.kron(grid, np.ones((blk, blk)))
big = big[:th, :tw]
bigmask = np.kron(m.astype(float), np.ones((blk, blk)))
bigmask = bigmask[:th, :tw]

big = gaussian_filter(big, sigma=cell * 0.4)
alpha = gaussian_filter(bigmask, sigma=cell * 0.4)
alpha = np.clip(alpha, 0, 1)
alpha = alpha * (big > 0.05)

fig, ax = plt.subplots(figsize=(11, 11 * th / tw))
ax.imshow(thumb)
im = ax.imshow(big, cmap="inferno", alpha=alpha * 0.75, vmin=0, vmax=1)
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
cb.set_label("attention (normalized)", fontsize=10)
ax.set_title(SLIDE + "   MSI-H   (predicted prob " + str(round(prob, 3)) + ")", fontsize=12)
ax.axis("off")
fig.savefig("data/attention/" + SLIDE + "_HEATMAP.png", dpi=130, bbox_inches="tight")
plt.close(fig)
print("Saved clean heatmap: data/attention/" + SLIDE + "_HEATMAP.png")