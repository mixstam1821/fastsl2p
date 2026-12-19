#!/usr/bin/env python3
"""Builds a Sentinel-2 L2A SAFE product for tests: REAL metadata, generated JPEG2000 bands.

    python tools/make_test_safe.py OUT_DIR --size20 1098 [--src GDAL_FAKE_SAFE]

* Metadata: the real MTD_MSIL2A.xml and MTD_TL.xml of S2B tile T34UCF, 2023-08-23, processing
  baseline 05.09 (BOA_ADD_OFFSET -1000), as shipped in GDAL's test suite
  (autotest/gdrivers/data/sentinel2/fake_l2a_processing_baseline_5_09). They hold the real UTM
  geocoding and the real sun / per-detector view angle grids.
* Bands: lossless JPEG2000 written with GDAL (OpenJPEG), with the real file names, for every
  file of a real product (B01-B12, B8A, SCL, AOT, WVP, TCI): a landscape of fields, forest,
  bare soil, water, a cloud and a no-data edge.
* --size20 smaller than 5490 makes a reduced product covering the same 109.8 km tile with
  coarser pixels; the <Size> and <Geoposition> entries of MTD_TL.xml are adjusted to match.

Needs numpy and GDAL (osgeo) with the JP2OpenJPEG driver.
"""
import argparse
import os
import re
import shutil

import numpy as np
from osgeo import gdal, osr  # noqa: F401  (gdal.osr)

gdal.UseExceptions()

SRC_DEFAULT = ("autotest/gdrivers/data/sentinel2/fake_l2a_processing_baseline_5_09/"
               "S2B_MSIL2A_20230823T095559_N0509_R122_T34UCF_20230823T124759.SAFE")
GRANULE = "L2A_T34UCF_A033753_20230823T095553"
STEM = "T34UCF_20230823T095559"
FILES = {
    10: ["AOT", "B02", "B03", "B04", "B08", "TCI", "WVP"],
    20: ["AOT", "B01", "B02", "B03", "B04", "B05", "B06", "B07", "B11", "B12", "B8A", "SCL", "TCI", "WVP"],
}
REFL = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
# surface reflectance spectra (B01 ... B12)
SPECTRA = {
    "veg":    [.02, .03, .06, .04, .10, .28, .34, .36, .38, .19, .09],
    "forest": [.015, .02, .04, .025, .07, .20, .25, .27, .29, .13, .055],
    "soil":   [.07, .08, .11, .15, .18, .21, .23, .25, .26, .32, .27],
    "water":  [.06, .05, .04, .02, .015, .01, .008, .007, .006, .003, .002],
    "cloud":  [.55, .56, .57, .58, .59, .60, .60, .61, .61, .45, .35],
}
SCL_CODE = {"veg": 4, "forest": 4, "soil": 5, "water": 6, "cloud": 9}


def landscape(n, seed):
    """Per-pixel class fractions on an n x n grid at 20 m-equivalent geometry."""
    rng = np.random.default_rng(seed)
    y, x = (np.mgrid[0:n, 0:n] + 0.5) / n
    # fields: a coarse random grid of parcels, each with its own vegetation cover
    k = 40
    cover = rng.uniform(0.0, 1.0, (k, k))
    kind = rng.choice(4, size=(k, k), p=[0.55, 0.2, 0.15, 0.1])  # crop, forest, soil, water
    ci, cj = np.minimum((y * k).astype(int), k - 1), np.minimum((x * k).astype(int), k - 1)
    cv, kd = cover[ci, cj], kind[ci, cj]
    frac = {name: np.zeros((n, n)) for name in SPECTRA}
    frac["veg"] = np.where(kd == 0, cv, 0.0)
    frac["soil"] = np.where(kd == 0, 1 - cv, 0.0) + np.where(kd == 2, 1.0, 0.0)
    frac["forest"] = np.where(kd == 1, 1.0, 0.0)
    frac["water"] = np.where(kd == 3, 1.0, 0.0)
    cloud = np.clip(1.6 - 12 * np.hypot(x - 0.7, y - 0.3), 0, 1)       # one round cloud
    for name in ("veg", "soil", "forest", "water"):
        frac[name] *= 1 - cloud
    frac["cloud"] = cloud
    nodata = (x + y) < 0.18                                            # swath edge corner
    return frac, nodata, rng


def make_bands(n, seed):
    frac, nodata, rng = landscape(n, seed)
    tex = rng.uniform(0.92, 1.08, (n, n))
    out = {}
    for bi, b in enumerate(REFL):
        r = sum(frac[c] * SPECTRA[c][bi] for c in SPECTRA) * tex * rng.uniform(0.98, 1.02, (n, n))
        dn = np.round(1000 + 10000 * r)
        dn[nodata] = 0
        out[b] = np.clip(dn, 0, 65535).astype(np.uint16)
    names = list(SPECTRA)
    dominant = np.argmax(np.stack([frac[c] for c in names]), axis=0)
    scl = np.vectorize(lambda i: SCL_CODE[names[i]])(dominant).astype(np.uint8)
    scl[nodata] = 0
    out["SCL"] = scl
    out["AOT"] = np.where(nodata, 0, 120).astype(np.uint16)
    out["WVP"] = np.where(nodata, 0, 1500).astype(np.uint16)
    rgb = np.stack([out["B04"], out["B03"], out["B02"]]).astype(float)
    out["TCI"] = np.clip((rgb - 1000) / 2000 * 255, 0, 255).astype(np.uint8)
    return out


def upsample(a, f):
    return np.repeat(np.repeat(a, f, axis=-2), f, axis=-1)


GEO = {}  # resolution -> (ulx, uly, xdim, ydim), filled from MTD_TL.xml
EPSG = 32634


def write_jp2(path, arr, res):
    bands = arr if arr.ndim == 3 else arr[None]
    dtype = gdal.GDT_Byte if arr.dtype == np.uint8 else gdal.GDT_UInt16
    mem = gdal.GetDriverByName("MEM").Create("", bands.shape[2], bands.shape[1], bands.shape[0], dtype)
    ulx, uly, xd, yd = GEO[res]
    mem.SetGeoTransform((ulx, xd, 0.0, uly, 0.0, yd))  # real S2 JP2 files carry their georeferencing too
    srs = gdal.osr.SpatialReference()
    srs.ImportFromEPSG(EPSG)
    mem.SetProjection(srs.ExportToWkt())
    for k in range(bands.shape[0]):
        mem.GetRasterBand(k + 1).WriteArray(bands[k])
    gdal.GetDriverByName("JP2OpenJPEG").CreateCopy(
        path, mem, options=["REVERSIBLE=YES", "QUALITY=100", "BLOCKXSIZE=1024", "BLOCKYSIZE=1024", "RESOLUTIONS=6", "CODEC=JP2"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--size20", type=int, default=1098, help="pixels per side at the 20 m level (5490 = real size)")
    ap.add_argument("--src", default=os.path.expanduser("~/gdal/" + SRC_DEFAULT))
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    n20 = args.size20
    safe = os.path.join(args.out, os.path.basename(args.src.rstrip("/")))
    if os.path.exists(safe):
        shutil.rmtree(safe)
    gdir = os.path.join(safe, "GRANULE", GRANULE)
    for r in FILES:
        os.makedirs(os.path.join(gdir, "IMG_DATA", f"R{r}m"))
    shutil.copy(os.path.join(args.src, "MTD_MSIL2A.xml"), safe)
    tl = open(os.path.join(args.src, "GRANULE", GRANULE, "MTD_TL.xml"), encoding="utf-8").read()
    if n20 != 5490:
        scale = 5490 / n20
        for res, full in ((10, 10980), (20, 5490), (60, 1830)):
            nn = round(full / scale)
            tl = re.sub(rf'(<Size resolution="{res}">\s*<NROWS>)\d+(</NROWS>\s*<NCOLS>)\d+', rf"\g<1>{nn}\g<2>{nn}", tl)
            tl = re.sub(rf'(<Geoposition resolution="{res}">.*?<XDIM>)-?[\d.]+(</XDIM>\s*<YDIM>)-?[\d.]+',
                        lambda m: f"{m.group(1)}{res * full / nn:g}{m.group(2)}{-res * full / nn:g}", tl, flags=re.S)
    open(os.path.join(gdir, "MTD_TL.xml"), "w", encoding="utf-8").write(tl)
    for res in (10, 20):
        m = re.search(rf'<Geoposition resolution="{res}">\s*<ULX>([-\d.]+)</ULX>\s*<ULY>([-\d.]+)</ULY>\s*<XDIM>([-\d.]+)</XDIM>\s*<YDIM>([-\d.]+)</YDIM>', tl)
        GEO[res] = tuple(float(v) for v in m.groups())

    b20 = make_bands(n20, args.seed)
    for name in FILES[20]:
        write_jp2(os.path.join(gdir, "IMG_DATA", "R20m", f"{STEM}_{name}_20m.jp2"), b20[name], 20)
    for name in FILES[10]:
        write_jp2(os.path.join(gdir, "IMG_DATA", "R10m", f"{STEM}_{name}_10m.jp2"), upsample(b20[name], 2), 10)
    print(safe)


if __name__ == "__main__":
    main()
