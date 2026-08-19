"""build_dataset.py - match UNI2-h feature files to MSI labels, build the training index."""
import glob, os, sys
import h5py
import pandas as pd

FEAT_DIR = "data/features/TCGA"

labels = pd.read_csv("data/labels.csv")
lab = dict(zip(labels["patient_id"], labels["label"]))
labbin = dict(zip(labels["patient_id"], labels["label_bin"]))
print("Labeled patients:", len(lab))

files = glob.glob(os.path.join(FEAT_DIR, "*.h5"))
print("Feature .h5 files found:", len(files))
if not files:
    sys.exit("No .h5 files in " + FEAT_DIR + " - did both archives extract there?")

cand = {}
for p in files:
    stem = os.path.basename(p).split(".")[0]
    if "-DX" not in stem:
        continue
    patient = stem[:12]
    if patient not in lab:
        continue
    is_dx1 = "-DX1" in stem
    if patient not in cand or (is_dx1 and not cand[patient][0]):
        cand[patient] = (is_dx1, p, stem)

print("Patients matched to a diagnostic feature file:", len(cand))

rows = []
bad = 0
for patient, (is_dx1, path, stem) in cand.items():
    try:
        with h5py.File(path, "r") as f:
            shp = f["features"].shape
        rows.append({"patient_id": patient, "label": lab[patient], "label_bin": labbin[patient],
                     "slide": stem, "h5_path": path.replace("\\", "/"),
                     "num_patches": int(shp[-2]), "feat_dim": int(shp[-1])})
    except Exception:
        bad += 1

ds = pd.DataFrame(rows).sort_values(["label_bin", "patient_id"], ascending=[False, True]).reset_index(drop=True)
ds.to_csv("data/dataset.csv", index=False)

n = len(ds)
n_msih = int((ds["label"] == "MSI-H").sum())
n_mss = n - n_msih
print("================================================================")
print("  Trainable dataset summary")
print("================================================================")
print("  Labeled patients ................", len(lab))
print("  Matched to features .............", n)
print("  Labeled patients with NO features", len(lab) - len(cand))
if bad:
    print("  Unreadable .h5 (skipped) ........", bad)
print("----------------------------------------------------------------")
print("  Final cohort ....................", n, "slides")
print("    MSI-H .........................", n_msih)
print("    MSS ...........................", n_mss)
print("    MSI-H fraction ................", format(100 * n_msih / n, ".1f"), "%")
print("----------------------------------------------------------------")
print("  Feature dim(s) ..................", sorted(ds["feat_dim"].unique().tolist()))
print("  Patches/slide  min/median/max ...",
      int(ds["num_patches"].min()), "/", int(ds["num_patches"].median()), "/", int(ds["num_patches"].max()))
print("  Total patches ...................", int(ds["num_patches"].sum()))
print("================================================================")
print("  Wrote: data/dataset.csv")