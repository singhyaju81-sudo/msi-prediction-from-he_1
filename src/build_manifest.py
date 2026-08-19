"""build_manifest.py - assemble the labeled slide download list from the GDC."""
import json, sys, urllib.request
import pandas as pd

GDC_FILES = "https://api.gdc.cancer.gov/files"

try:
    labels = pd.read_csv("data/labels.csv")
except FileNotFoundError:
    sys.exit("data/labels.csv not found. Run make_labels.py first.")

label_by_patient = dict(zip(labels["patient_id"], labels["label"]))
bin_by_patient = dict(zip(labels["patient_id"], labels["label_bin"]))
print("Labeled patients:", len(label_by_patient))

payload = {
    "filters": {"op": "and", "content": [
        {"op": "in", "content": {"field": "cases.project.project_id", "value": ["TCGA-COAD", "TCGA-READ"]}},
        {"op": "in", "content": {"field": "data_category", "value": ["Biospecimen"]}},
        {"op": "in", "content": {"field": "data_type", "value": ["Slide Image"]}},
        {"op": "in", "content": {"field": "experimental_strategy", "value": ["Diagnostic Slide"]}},
    ]},
    "fields": "file_id,file_name,md5sum,file_size,cases.submitter_id",
    "format": "JSON",
    "size": "5000",
}

print("Querying GDC ...")
req = urllib.request.Request(GDC_FILES, data=json.dumps(payload).encode(),
                             headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req, timeout=180) as resp:
        result = json.loads(resp.read().decode())
except Exception as e:
    sys.exit("GDC query failed: " + str(type(e).__name__) + ": " + str(e))

hits = result["data"]["hits"]
print("Diagnostic slides returned by GDC:", len(hits))

rows = []
for h in hits:
    fname = h.get("file_name", "")
    patient = fname[:12]
    cases = h.get("cases", [])
    if cases and cases[0].get("submitter_id"):
        patient = cases[0]["submitter_id"]
    if patient not in label_by_patient:
        continue
    if "-DX" not in fname:
        continue
    rows.append({"file_id": h["file_id"], "file_name": fname, "patient_id": patient,
                 "label": label_by_patient[patient], "label_bin": bin_by_patient[patient],
                 "md5sum": h.get("md5sum", ""), "file_size": int(h.get("file_size", 0)),
                 "is_dx1": "-DX1" in fname})

man = pd.DataFrame(rows)
if man.empty:
    sys.exit("No slides matched. Check that labels.csv patient IDs look like TCGA-XX-XXXX.")

man = man.sort_values(["patient_id", "is_dx1"], ascending=[True, False])
man = man.drop_duplicates(subset=["patient_id"], keep="first")
man = man.sort_values(["label_bin", "patient_id"], ascending=[False, True]).reset_index(drop=True)
man["size_mb"] = (man["file_size"] / (1024 ** 2)).round(1)

out_cols = ["file_id", "file_name", "patient_id", "label", "label_bin", "md5sum", "file_size", "size_mb"]
man[out_cols].to_csv("data/slide_manifest.csv", index=False)

n_slides = len(man)
n_msih = int((man["label"] == "MSI-H").sum())
n_mss = n_slides - n_msih
n_no_slide = len(label_by_patient) - len(set(man["patient_id"]))
total_gb = man["file_size"].sum() / (1024 ** 3)
msih_gb = man.loc[man["label"] == "MSI-H", "file_size"].sum() / (1024 ** 3)

print("================================================================")
print("  Slide manifest summary")
print("================================================================")
print("  Labeled patients ................", len(label_by_patient))
print("  Patients with a diagnostic slide.", n_slides)
print("  Labeled patients with NO slide ..", n_no_slide)
print("----------------------------------------------------------------")
print("  Slides in manifest ..............", n_slides)
print("    MSI-H .........................", n_msih)
print("    MSS ...........................", n_mss)
print("----------------------------------------------------------------")
print("  Total download size .............", format(total_gb, ".1f"), "GB")
print("    just the MSI-H slides .........", format(msih_gb, ".1f"), "GB")
print("================================================================")
print("  Wrote: data/slide_manifest.csv")