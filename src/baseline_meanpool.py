"""baseline_meanpool.py - mean-pool + logistic regression baseline vs attention-MIL."""
import numpy as np
import pandas as pd
import h5py
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score

SEED = 42
N_BOOT = 2000

splits = pd.read_csv("data/splits.csv")
folds = sorted(splits["fold"].unique())

# --- mean-pool each slide's features into one vector ---
print("Mean-pooling features for", len(splits), "slides ...")
vecs = {}
for i, r in splits.iterrows():
    with h5py.File(r["h5_path"], "r") as f:
        vecs[r["patient_id"]] = np.asarray(f["features"][0], dtype=np.float32).mean(axis=0)
    if (i + 1) % 100 == 0:
        print("  ", i + 1, "done")

X = np.stack([vecs[p] for p in splits["patient_id"]])
y = splits["label_bin"].values
fold_arr = splits["fold"].values

# --- out-of-fold logistic regression (scaler fit on train only) ---
mp_prob = np.full(len(splits), np.nan)
for fold in folds:
    tr = fold_arr != fold
    te = fold_arr == fold
    sc = StandardScaler().fit(X[tr])
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
    clf.fit(sc.transform(X[tr]), y[tr])
    mp_prob[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]

base = pd.DataFrame({"patient_id": splits["patient_id"], "label_bin": y, "mp_prob": mp_prob})

# --- align with attention-MIL out-of-fold predictions ---
am = pd.read_csv("data/oof_predictions.csv")[["patient_id", "prob"]].rename(columns={"prob": "am_prob"})
m = base.merge(am, on="patient_id", how="inner")
y = m["label_bin"].values
p_mp = m["mp_prob"].values
p_am = m["am_prob"].values
print("Compared on", len(m), "slides")

# --- point estimates ---
mp_auroc = roc_auc_score(y, p_mp); mp_auprc = average_precision_score(y, p_mp)
am_auroc = roc_auc_score(y, p_am); am_auprc = average_precision_score(y, p_am)

# --- paired bootstrap (same resamples for both models) ---
rng = np.random.default_rng(SEED)
n = len(y)
mp_r = []; am_r = []; d_r = []
mp_pr = []; am_pr = []
for _ in range(N_BOOT):
    s = rng.integers(0, n, n)
    if len(np.unique(y[s])) < 2:
        continue
    a_mp = roc_auc_score(y[s], p_mp[s]); a_am = roc_auc_score(y[s], p_am[s])
    mp_r.append(a_mp); am_r.append(a_am); d_r.append(a_am - a_mp)
    mp_pr.append(average_precision_score(y[s], p_mp[s]))
    am_pr.append(average_precision_score(y[s], p_am[s]))

def ci(a):
    lo = float(np.percentile(a, 2.5)); hi = float(np.percentile(a, 97.5)); return round(lo, 3), round(hi, 3)

print("================================================================")
print("  HEAD-TO-HEAD  (same UNI2 features, same site-aware folds)")
print("================================================================")
print("  Model                     AUROC (95% CI)        AUPRC (95% CI)")
print("  ------------------------  --------------------  --------------------")
print("  Mean-pool + LogisticReg  ", round(mp_auroc, 3), ci(mp_r), "  ", round(mp_auprc, 3), ci(mp_pr))
print("  Attention-MIL            ", round(am_auroc, 3), ci(am_r), "  ", round(am_auprc, 3), ci(am_pr))
print("  ------------------------  --------------------  --------------------")
print("  AUPRC baseline (prevalence):", round(float(y.mean()), 3))
print("----------------------------------------------------------------")
d_lo, d_hi = ci(d_r)
print("  AUROC difference (Attention-MIL minus Mean-pool):", round(am_auroc - mp_auroc, 3))
print("    95% CI of the difference:", (d_lo, d_hi))
if d_lo > 0:
    print("    -> Attention-MIL is significantly better (CI excludes 0).")
elif d_hi < 0:
    print("    -> Mean-pool is significantly better (CI excludes 0).")
else:
    print("    -> No significant difference (CI includes 0).")
print("================================================================")