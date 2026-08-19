"""build_splits.py - site-aware (TSS) stratified 5-fold splits for grouped CV."""
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

N_SPLITS = 5
ds = pd.read_csv("data/dataset.csv")

# Tissue Source Site = 2nd field of the TCGA barcode: TCGA-<TSS>-<participant>
ds["tss"] = ds["patient_id"].str.split("-").str[1]
print("Slides:", len(ds), "| unique tissue source sites:", ds["tss"].nunique())

sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
folds = pd.Series(-1, index=ds.index)
for fold, (_, test_idx) in enumerate(sgkf.split(ds, ds["label_bin"], groups=ds["tss"])):
    folds.iloc[test_idx] = fold
ds["fold"] = folds.values
ds.to_csv("data/splits.csv", index=False)

site_folds = ds.groupby("tss")["fold"].nunique()
leaks = int((site_folds > 1).sum())

print("================================================================")
print("  Site-aware 5-fold split summary")
print("================================================================")
for fold in range(N_SPLITS):
    sub = ds[ds["fold"] == fold]
    print("  Fold", fold, ":", len(sub), "slides |",
          int((sub["label_bin"] == 1).sum()), "MSI-H |",
          int((sub["label_bin"] == 0).sum()), "MSS |",
          sub["tss"].nunique(), "sites")
print("----------------------------------------------------------------")
print("  Sites spanning >1 fold (must be 0):", leaks)
print("================================================================")
print("  Wrote: data/splits.csv")