#!/usr/bin/env python3
"""End-to-end check: fastsl2p CLI against SL2P-PYTHON on the same Sentinel-2 L2A product.

    python tools/e2e_compare.py /path/to/SL2P-PYTHON PRODUCT.SAFE FASTSL2P_OUT_DIR --res 20 [--vars LAI,...]

FASTSL2P_OUT_DIR must hold the GeoTIFFs of `fastsl2p PRODUCT.SAFE -o DIR -r RES --float64 --keep-nodata`.
SL2P-PYTHON runs with its own reader (read_s2), prepare_sl2p_inp and SL2P(). Bands are passed as
int32 (what NumPy 1 made of them; SL2P-PYTHON fails on NumPy 2 with uint16). Compares every
estimate, uncertainty and flag, and the georeferencing of the GeoTIFFs against the band files.
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import rasterio

ap = argparse.ArgumentParser()
ap.add_argument("sl2p_python")
ap.add_argument("safe")
ap.add_argument("outdir")
ap.add_argument("--res", type=int, default=20)
ap.add_argument("--vars", default="LAI,fAPAR,fCOVER,CCC,CWC,Albedo")
a = ap.parse_args()
safe = os.path.abspath(a.safe)
outdir = os.path.abspath(a.outdir)
os.chdir(a.sl2p_python)  # SL2P-PYTHON opens nets/*.pkl relative to the working directory
sys.path.insert(0, ".")
from tools import SL2P, read_sentinel2_safe_image  # noqa: E402

coll = {20: "S2_SR", 10: "S2_SR_10m"}[a.res]
t = time.time()
s2 = read_sentinel2_safe_image.read_s2(safe, a.res)
print(f"SL2P-PYTHON read_s2: {time.time() - t:.1f} s")
profile = s2.pop("profile")
for k in list(s2):
    if s2[k].dtype == np.uint16:
        s2[k] = s2[k].astype(np.int32)

worst, ok = 0.0, True
inflag_ref = None
for v in a.vars.split(","):
    d = dict(s2)  # prepare_sl2p_inp replaces the angle grids in its argument
    t = time.time()
    with np.errstate(all="ignore"):
        res = SL2P.SL2P(SL2P.prepare_sl2p_inp(d, v, coll), v, coll)
    tp = time.time() - t
    f = glob.glob(os.path.join(outdir, f"*_{a.res}m_{v}.tif"))
    assert len(f) == 1, f"no fastsl2p output for {v} in {outdir}"
    with rasterio.open(f[0]) as src:
        assert src.dtypes[0] == "float64", "run fastsl2p with --float64 for this comparison"
        est, unc = src.read(1), src.read(2)
        assert src.crs == profile["crs"] and src.transform == profile["transform"], (src.crs, src.transform, profile["crs"], profile["transform"])
    line = []
    for name, mine, ref in (("estimate", est, res[v]), ("uncertainty", unc, res[v + "_uncertainty"])):
        same_nan = np.array_equal(np.isnan(mine), np.isnan(ref))
        m = ~np.isnan(ref)
        rel = float(np.max(np.abs(mine[m] - ref[m]) / np.maximum(1.0, np.abs(ref[m])))) if m.any() else 0.0
        worst = max(worst, rel)
        ok &= same_nan
        line.append(f"{name} max rel diff {rel:.2e}{'' if same_nan else ' NaN MISMATCH'}")
    with rasterio.open(glob.glob(os.path.join(outdir, f"*_{a.res}m_flags.tif"))[0]) as src:
        descr = list(src.descriptions)
        inflag = src.read(1)
        outflag = src.read(1 + [i for i, s in enumerate(descr) if s.startswith(v + " ")][0])
    fo = np.array_equal(outflag, res["sl2p_outputFlag"].astype(np.uint8))
    fi = np.array_equal(inflag, res["sl2p_inputFlag"].astype(np.uint8))
    ok &= fo and fi
    print(f"{v:7s} SL2P-PYTHON {tp:6.1f} s | {' | '.join(line)} | input flag {'same' if fi else 'DIFFERENT'} | output flag {'same' if fo else 'DIFFERENT'}")

print(f"georeferencing identical to the band files ({profile['crs']}, pixel {profile['transform'].a} m)")
print(f"largest relative difference {worst:.2e}")
if not ok or worst > 1e-12:
    sys.exit("MISMATCH")
print("OK: identical to SL2P-PYTHON")
