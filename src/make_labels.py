"""make_labels.py - derive MSI-H/MSS labels from the cBioPortal clinical TSV."""
import glob, sys
import pandas as pd

MANTIS_CUTOFF = 0.4
MSISENSOR_XCHECK = 10.0

candidates = glob.glob("data/*.tsv") + glob.glob("data/*.txt")
if not candidates:
    sys.exit("No .tsv/.txt file found in data/. Move the cBioPortal download into data/ and retry.")
path = candidates[0]
print("Reading:", path)

df = pd.read_csv(path, sep="\t")

needed = ["Patient ID", "Sample ID", "MSI MANTIS Score"]
missing = [c for c in needed if c not in df.columns]
if missing:
    sys.exit("Missing column(s): " + str(missing) + "\nColumns in file:\n" + str(list(df.columns)))

has_sensor = "MSIsensor Score" in df.columns
cols = needed + (["MSIsensor Score"] if has_sensor else [])
d = df[cols].copy()
d["MSI MANTIS Score"] = pd.to_numeric(d["MSI MANTIS Score"], errors="coerce")
if has_sensor:
    d["MSIsensor Score"] = pd.to_numeric(d["MSIsensor Score"], errors="coerce")

n_total = len(d)
d = d.dropna(subset=["MSI MANTIS Score"]).drop_duplicates(subset=["Patient ID"]).copy()
n_dropped = n_total - len(d)

d["label"] = (d["MSI MANTIS Score"] >= MANTIS_CUTOFF).map({True: "MSI-H", False: "MSS"})
d["label_bin"] = (d["MSI MANTIS Score"] >= MANTIS_CUTOFF).astype(int)

out = d.rename(columns={"Patient ID": "patient_id", "Sample ID": "sample_id",
                        "MSI MANTIS Score": "mantis_score", "MSIsensor Score": "msisensor_score"})
keep = ["patient_id", "sample_id", "mantis_score", "label", "label_bin"]
if has_sensor:
    keep.insert(3, "msisensor_score")
out = out[keep].sort_values("patient_id").reset_index(drop=True)
out.to_csv("data/labels.csv", index=False)

n = len(out)
n_msih = int((out["label"] == "MSI-H").sum())
n_mss = n - n_msih
pct = 100 * n_msih / n if n else 0
print("================================================================")
print("  MSI label summary (MANTIS >= 0.4 = MSI-H)")
print("================================================================")
print("  Cases in file ..............", n_total)
print("  Dropped (no MANTIS score) ..", n_dropped)
print("  Labeled patients ...........", n)
print("  MSI-H ......................", n_msih, "(" + format(pct, ".1f") + "%)")
print("  MSS ........................", n_mss, "(" + format(100 - pct, ".1f") + "%)")
if has_sensor:
    both = out.dropna(subset=["msisensor_score"]).copy()
    if len(both):
        agree = int(((both["label_bin"] == 1) == (both["msisensor_score"] >= MSISENSOR_XCHECK)).sum())
        print("----------------------------------------------------------------")
        print("  Cross-check vs MSIsensor >= 10 (sanity only):")
        print("    cases with both scores ...", len(both))
        print("    MANTIS/MSIsensor agree ...", agree, "(" + format(100 * agree / len(both), ".1f") + "%)")
print("================================================================")
print("  Wrote: data/labels.csv")