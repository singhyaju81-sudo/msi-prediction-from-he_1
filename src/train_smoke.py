"""train_smoke.py - attention-MIL smoke test: train on folds 1-4, validate on fold 0."""
import time, random
import numpy as np
import pandas as pd
import h5py
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

SEED = 42
VAL_FOLD = 0
EPOCHS = 12
LR = 1e-4
TRAIN_PATCH_CAP = 4096      # randomly sample up to this many patches per slide when training

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

ds = pd.read_csv("data/splits.csv")
train = ds[ds["fold"] != VAL_FOLD].reset_index(drop=True)
val = ds[ds["fold"] == VAL_FOLD].reset_index(drop=True)
print("Train slides:", len(train), "| Val slides:", len(val))

n_pos = int((train["label_bin"] == 1).sum())
n_neg = int((train["label_bin"] == 0).sum())
pos_weight = torch.tensor([n_neg / n_pos], device=device)
print("Train MSI-H:", n_pos, "| MSS:", n_neg, "| pos_weight:", round(n_neg / n_pos, 2))

def load_feats(path):
    with h5py.File(path, "r") as f:
        return np.asarray(f["features"][0], dtype=np.float32)   # (N, 1536)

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

model = GatedAttentionMIL().to(device)
opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

for epoch in range(1, EPOCHS + 1):
    t0 = time.time()
    model.train()
    order = list(range(len(train))); random.shuffle(order)
    losses = []
    for i in order:
        r = train.iloc[i]
        x = load_feats(r["h5_path"])
        if x.shape[0] > TRAIN_PATCH_CAP:
            sel = np.random.choice(x.shape[0], TRAIN_PATCH_CAP, replace=False)
            x = x[sel]
        x = torch.from_numpy(x).to(device)
        y = torch.tensor([float(r["label_bin"])], device=device)
        logit, _ = model(x)
        loss = crit(logit, y)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    model.eval()
    probs, ys = [], []
    with torch.no_grad():
        for i in range(len(val)):
            r = val.iloc[i]
            x = torch.from_numpy(load_feats(r["h5_path"])).to(device)
            logit, _ = model(x)
            probs.append(torch.sigmoid(logit).item()); ys.append(int(r["label_bin"]))
    auc = roc_auc_score(ys, probs)
    print("Epoch", epoch, "| train loss", round(float(np.mean(losses)), 4),
          "| val AUROC", round(auc, 4), "|", round(time.time() - t0), "s")

if device.type == "cuda":
    print("Peak GPU memory:", round(torch.cuda.max_memory_allocated() / 1e9, 2), "GB")
print("Smoke test done.")