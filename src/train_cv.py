"""train_cv.py - full 5-fold site-aware CV for MSI-H vs MSS, with early stopping."""
import os, time, random, json
import numpy as np
import pandas as pd
import h5py
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix

SEED = 42
N_SPLITS = 5
MAX_EPOCHS = 20
PATIENCE = 4            # stop a fold if val AUROC doesn't improve for this many epochs
LR = 1e-4
TRAIN_PATCH_CAP = 4096
OP_THRESHOLD = 0.5     # operating point for sensitivity/specificity readout

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
os.makedirs("models", exist_ok=True)

ds = pd.read_csv("data/splits.csv")

def load_feats(path):
    with h5py.File(path, "r") as f:
        return np.asarray(f["features"][0], dtype=np.float32)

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

oof = pd.DataFrame({"patient_id": ds["patient_id"], "label_bin": ds["label_bin"],
                    "fold": ds["fold"], "prob": np.nan})
per_fold = []

for fold in range(N_SPLITS):
    train = ds[ds["fold"] != fold].reset_index(drop=True)
    val = ds[ds["fold"] == fold].reset_index(drop=True)
    n_pos = int((train["label_bin"] == 1).sum()); n_neg = len(train) - n_pos
    pos_weight = torch.tensor([n_neg / n_pos], device=device)

    model = GatedAttentionMIL().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_auc, best_state, best_probs, wait = -1.0, None, None, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = list(range(len(train))); random.shuffle(order)
        for i in order:
            r = train.iloc[i]
            x = load_feats(r["h5_path"])
            if x.shape[0] > TRAIN_PATCH_CAP:
                x = x[np.random.choice(x.shape[0], TRAIN_PATCH_CAP, replace=False)]
            x = torch.from_numpy(x).to(device)
            y = torch.tensor([float(r["label_bin"])], device=device)
            logit, _ = model(x)
            loss = crit(logit, y)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        probs = []
        with torch.no_grad():
            for i in range(len(val)):
                x = torch.from_numpy(load_feats(val.iloc[i]["h5_path"])).to(device)
                logit, _ = model(x)
                probs.append(torch.sigmoid(logit).item())
        auc = roc_auc_score(val["label_bin"].values, probs)
        if auc > best_auc:
            best_auc, best_probs, wait = auc, probs, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        print("  fold", fold, "epoch", epoch, "| val AUROC", round(auc, 4),
              "| best", round(best_auc, 4), "| wait", wait)
        if wait >= PATIENCE:
            break

    torch.save(best_state, "models/fold" + str(fold) + ".pt")
    idx = ds[ds["fold"] == fold].index
    oof.loc[idx, "prob"] = best_probs
    per_fold.append((fold, best_auc))
    print("Fold", fold, "done. Best val AUROC:", round(best_auc, 4))

oof.to_csv("data/oof_predictions.csv", index=False)

# --- pooled metrics with bootstrap CIs ---
y = oof["label_bin"].values
p = oof["prob"].values
auroc = roc_auc_score(y, p)
auprc = average_precision_score(y, p)

rng = np.random.default_rng(SEED)
bo_auroc, bo_auprc = [], []
for _ in range(2000):
    s = rng.integers(0, len(y), len(y))
    if len(np.unique(y[s])) < 2:
        continue
    bo_auroc.append(roc_auc_score(y[s], p[s]))
    bo_auprc.append(average_precision_score(y[s], p[s]))
def ci(a): return (round(float(np.percentile(a, 2.5)), 3), round(float(np.percentile(a, 97.5)), 3))

pred = (p >= OP_THRESHOLD).astype(int)
tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
sens = tp / (tp + fn); spec = tn / (tn + fp)

print("================================================================")
print("  POOLED 5-FOLD RESULT (out-of-fold, site-aware)")
print("================================================================")
print("  Slides:", len(y), "| MSI-H:", int(y.sum()), "| prevalence:", round(100*y.mean(),1), "%")
print("----------------------------------------------------------------")
print("  AUROC:", round(auroc, 3), "  95% CI", ci(bo_auroc))
print("  AUPRC:", round(auprc, 3), "  95% CI", ci(bo_auprc), " (baseline =", round(y.mean(),3), ")")
print("----------------------------------------------------------------")
print("  Per-fold AUROC:", [(f, round(a,3)) for f, a in per_fold])
print("----------------------------------------------------------------")
print("  At threshold", OP_THRESHOLD, ":  sensitivity", round(sens,3), "| specificity", round(spec,3))
print("  Confusion:  TP", tp, "FN", fn, "TN", tn, "FP", fp)
print("================================================================")
print("  Wrote: data/oof_predictions.csv  and  models/fold0..4.pt")