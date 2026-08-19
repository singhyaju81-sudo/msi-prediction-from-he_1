"""dlcheck.py - download one slide from GDC with visible progress."""
import os, time, urllib.request
import pandas as pd

man = pd.read_csv("data/slide_manifest.csv")
row = man[man["label"] == "MSI-H"].iloc[0]
file_id, fname = row["file_id"], row["file_name"]
os.makedirs("tmp", exist_ok=True)

url = "https://api.gdc.cancer.gov/data/" + file_id
req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
print("Connecting to GDC ...")
t0 = time.time()
with urllib.request.urlopen(req, timeout=120) as r:
    total = r.headers.get("Content-Length")
    total = int(total) if total else None
    print("Connected. Reported size:", round(total / 1e6, 1) if total else "unknown", "MB")
    done = 0
    i = 0
    with open(os.path.join("tmp", fname), "wb") as f:
        while True:
            chunk = r.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            i += 1
            if i % 20 == 0:
                mb = round(done / 1e6, 1)
                spd = round(mb / max(time.time() - t0, 0.1), 1)
                pct = str(round(100 * done / total)) + "%" if total else "?"
                print("   downloaded", mb, "MB (", pct, ") |", spd, "MB/s")
print("DONE in", round(time.time() - t0), "s. Final size:",
      round(os.path.getsize(os.path.join("tmp", fname)) / 1e6, 1), "MB")