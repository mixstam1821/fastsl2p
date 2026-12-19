#!/usr/bin/env python3
"""Reference results of SL2P-PYTHON for a whole SAFE product, for tests/safe_reference.rs.

    python tools/make_safe_reference.py /path/to/SL2P-PYTHON PRODUCT.SAFE OUT_DIR

Runs SL2P-PYTHON's reader (read_s2), prepare_sl2p_inp and SL2P() at 20 m and 10 m for all six
variables (bands passed as int32, see make_reference.py) and writes OUT_DIR/<res>m/:
<VAR>.f64 (estimate then uncertainty), <VAR>_outflag.u8, inflag.u8, little-endian, row-major.
"""
import os
import sys

import numpy as np

sl2p_dir, safe, out = sys.argv[1], os.path.abspath(sys.argv[2]), os.path.abspath(sys.argv[3])
os.chdir(sl2p_dir)
sys.path.insert(0, ".")
from tools import SL2P, read_sentinel2_safe_image  # noqa: E402

VARS = ["LAI", "fAPAR", "fCOVER", "CCC", "CWC", "Albedo"]
for res, coll in ((20, "S2_SR"), (10, "S2_SR_10m")):
    s2 = read_sentinel2_safe_image.read_s2(safe, res)
    s2.pop("profile")
    s2 = {k: (v.astype(np.int32) if v.dtype == np.uint16 else v) for k, v in s2.items()}
    d = os.path.join(out, f"{res}m")
    os.makedirs(d, exist_ok=True)
    for v in VARS:
        with np.errstate(all="ignore"):
            r = SL2P.SL2P(SL2P.prepare_sl2p_inp(dict(s2), v, coll), v, coll)
        np.stack([r[v], r[v + "_uncertainty"]]).astype("<f8").tofile(os.path.join(d, f"{v}.f64"))
        r["sl2p_outputFlag"].astype("u1").tofile(os.path.join(d, f"{v}_outflag.u8"))
        r["sl2p_inputFlag"].astype("u1").tofile(os.path.join(d, "inflag.u8"))
    print(res, "m:", r[v].shape)
