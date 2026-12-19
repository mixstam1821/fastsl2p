#!/usr/bin/env python3
"""Reference results from SL2P-PYTHON for the Rust tests (tests/reference.rs).

    python tools/make_reference.py /path/to/SL2P-PYTHON tests/data

For every case and resolution this writes the raw inputs (bands, 23 x 23 angle grids) and
SL2P-PYTHON's outputs for all six variables, computed with its own pipeline:
skimage resize of the angle grids (as read_sentinel2_safe_image does), prepare_sl2p_inp, SL2P().

Bands are passed as int32: that is what NumPy 1 made of the uint16 rasters SL2P-PYTHON reads
(NumPy 2 raises OverflowError on uint16 - 1000).
"""
import os
import sys
import zlib

import numpy as np
from skimage.transform import resize

src, out_root = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
sys.path.insert(0, src)
os.chdir(src)
from tools import SL2P  # noqa: E402

VARS = ["LAI", "fAPAR", "fCOVER", "CCC", "CWC", "Albedo"]
BANDS = {"S2_SR": ["B03", "B04", "B05", "B06", "B07", "B8A", "B11", "B12"], "S2_SR_10m": ["B02", "B03", "B04", "B08"]}
N = 128

# typical surface reflectances per band (vegetation, soil, water)
SPECTRA = {
    "veg": {"B02": .03, "B03": .06, "B04": .04, "B05": .10, "B06": .28, "B07": .34, "B08": .36, "B8A": .38, "B11": .19, "B12": .09},
    "soil": {"B02": .08, "B03": .11, "B04": .15, "B05": .18, "B06": .21, "B07": .23, "B08": .25, "B8A": .26, "B11": .32, "B12": .27},
    "water": {"B02": .05, "B03": .04, "B04": .02, "B05": .015, "B06": .01, "B07": .008, "B08": .007, "B8A": .006, "B11": .003, "B12": .002},
}


def scene_bands(rng, bands):
    """N x N raw L2A values: mixtures of the three spectra plus edge cases in the first rows."""
    y, x = np.mgrid[0:N, 0:N] / (N - 1)
    fv, fs = np.clip(x * 1.2, 0, 1), np.clip(1 - x, 0, 1) * y
    fw = np.clip(1 - fv - fs, 0, 1)
    out = {}
    for b in bands:
        r = fv * SPECTRA["veg"][b] + fs * SPECTRA["soil"][b] + fw * SPECTRA["water"][b]
        r = r * rng.uniform(0.85, 1.15, (N, N))
        out[b] = np.round(1000 + 10000 * r).astype(np.int64)
    # edge cases (rows 0-3): no-data, saturated, zero and negative reflectance, digit boundaries, random
    for k, b in enumerate(bands):
        out[b][0, :8] = [0, 65535, 1000, 999, 500, 2000, 3000, 11000]       # same for every band
        out[b][0, 8:20] = 1000 + 1000 * np.arange(12)                          # exact 0.0 .. 1.1 reflectance
        out[b][0, 20:40] = 1000 + 1000 * ((np.arange(20) + k) % 7)             # boundary mixes
        out[b][1, :] = rng.integers(0, 65536, N)                               # anything
        out[b][2, :] = rng.integers(900, 4000, N)                              # plausible, noisy
        out[b][3, :] = 1000 + 100 * rng.integers(0, 12, N)                     # multiples of 0.01
    return {b: np.clip(v, 0, 65535) for b, v in out.items()}


def angle_grids(rng, nan_cells):
    g = np.linspace(0, 1, 23)
    sza = 32 + 12 * np.add.outer(g, 0.3 * g) + rng.normal(0, 0.05, (23, 23))
    saa = 145 + 18 * np.add.outer(0.4 * g, g)
    vza = 1.5 + 9 * np.add.outer(0 * g, g) + rng.normal(0, 0.02, (23, 23))
    vaa = 98 + 15 * np.add.outer(g, 0.2 * g)
    grids = [sza, saa, vza, vaa]
    if nan_cells:
        for gr in grids:
            gr[0, :3] = np.nan          # missing cells at the tile edge, as in real MTD_TL.xml files
            gr[22, 20:] = np.nan
    return grids


cases = [("plain", False), ("nan_angles", True)]
for case, nan_cells in cases:
    for coll, bands in BANDS.items():
        rng = np.random.default_rng(zlib.crc32(f"{case}/{coll}".encode()))
        raw = scene_bands(rng, bands)
        g23 = angle_grids(rng, nan_cells)
        d = os.path.join(out_root, f"{case}_{coll}")
        os.makedirs(d, exist_ok=True)
        np.stack([raw[b] for b in bands]).astype("<u2").tofile(os.path.join(d, "bands.u16"))
        np.stack(g23).astype("<f8").tofile(os.path.join(d, "angles23.f64"))
        flags = None
        for v in VARS:
            s2 = {b: raw[b].astype(np.int32) for b in bands}
            s2["SZA"], s2["SAA"], s2["VZA"], s2["VAA"] = (resize(gr, (22, 22)) for gr in g23)
            with np.errstate(all="ignore"):
                inp = SL2P.prepare_sl2p_inp(s2, v, coll)
                res = SL2P.SL2P(inp, v, coll)
            np.stack([res[v], res[v + "_uncertainty"]]).astype("<f8").tofile(os.path.join(d, f"{v}.f64"))
            res["sl2p_outputFlag"].astype("u1").tofile(os.path.join(d, f"{v}_outflag.u8"))
            f = res["sl2p_inputFlag"].astype("u1")
            assert flags is None or np.array_equal(flags, f)
            flags = f
        flags.tofile(os.path.join(d, "inflag.u8"))
        with open(os.path.join(d, "meta.txt"), "w") as fh:
            fh.write(f"collection={coll}\nsize={N}\nbands={' '.join(bands)}\nvariables={' '.join(VARS)}\n")
        print(f"{case:10s} {coll:10s} input flagged: {flags.mean() * 100:5.1f}%  LAI range "
              f"{np.nanmin(np.fromfile(os.path.join(d, 'LAI.f64'))[:N*N]):.3f}..{np.nanmax(np.fromfile(os.path.join(d, 'LAI.f64'))[:N*N]):.3f}  "
              f"NaN outputs: {np.isnan(np.fromfile(os.path.join(d, 'LAI.f64'))[:N*N]).sum()}")
