import sys, platform
OK, BAD, results = "PASS", "FAIL", []

def check(name, fn):
    try:
        results.append((OK, name, fn()))
    except Exception as e:
        results.append((BAD, name, f"{type(e).__name__}: {e}"))

def _python():
    v = sys.version_info
    note = "" if (3,10) <= (v.major, v.minor) <= (3,12) else "  (3.11/3.12 recommended)"
    return f"{platform.python_version()} on {platform.system()}{note}"

def _torch():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available - torch sees no GPU.")
    i = torch.cuda.current_device()
    gb = torch.cuda.get_device_properties(i).total_memory / (1024**3)
    x = torch.randn(1024, 1024, device="cuda"); _ = (x @ x).sum().item(); torch.cuda.synchronize()
    return f"torch {torch.__version__} | CUDA {torch.version.cuda} | {torch.cuda.get_device_name(i)} | {gb:.1f} GB VRAM"

def _openslide():
    import openslide
    return f"openslide-python {openslide.__version__} | libopenslide {openslide.__library_version__}"

def _stack():
    import timm, numpy, pandas, sklearn, h5py, matplotlib, tqdm
    return f"timm {timm.__version__} | numpy {numpy.__version__} | pandas {pandas.__version__} | sklearn {sklearn.__version__} | h5py {h5py.__version__}"

check("Python", _python)
check("PyTorch + CUDA", _torch)
check("OpenSlide", _openslide)
check("ML stack", _stack)

print("\n" + "="*70)
print("  Project 5 environment check")
print("="*70)
for s, n, d in results:
    print(f"  [{s}]  {n:<16} {d}")
print("="*70)
print("  All good - environment ready.\n" if all(s==OK for s,_,_ in results) else "  Fix the FAIL lines above, then re-run.\n")
