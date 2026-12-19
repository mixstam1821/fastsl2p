"""Tests of the Python package (build it first: `maturin develop` or `pip install .`).

The test product (tests/data/safe) has real Sentinel-2 metadata and generated JPEG2000 bands;
tests/data/safe/reference holds SL2P-PYTHON's results on it (tools/make_safe_reference.py).
"""

import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

fastsl2p = pytest.importorskip("fastsl2p")

DATA = Path(__file__).parent / "data" / "safe"
SAFE = next(DATA.glob("*.SAFE"))
REF = DATA / "reference"
VARS = ["LAI", "fAPAR", "fCOVER", "CCC", "CWC", "Albedo"]
SIZE = {20: 110, 10: 220}


def ref(res, var):
    n = SIZE[res] ** 2
    a = np.fromfile(REF / f"{res}m" / f"{var}.f64", dtype="<f8")
    return a[:n].reshape(SIZE[res], -1), a[n:].reshape(SIZE[res], -1)


def ref_flag(res, name):
    return np.fromfile(REF / f"{res}m" / name, dtype="u1").reshape(SIZE[res], -1)


def assert_close(a, b, tol=1e-12):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    assert np.array_equal(np.isnan(a), np.isnan(b))
    m = ~np.isnan(b)
    rel = np.abs(a[m] - b[m]) / np.maximum(1.0, np.abs(b[m]))
    assert rel.max(initial=0.0) < tol, rel.max()


@pytest.fixture(scope="session")
def zipped(tmp_path_factory):
    """The test product as a zip file, the way products are downloaded."""
    z = tmp_path_factory.mktemp("zip") / (SAFE.name[:-5] + ".zip")
    with zipfile.ZipFile(z, "w") as zf:
        for p in sorted(SAFE.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(SAFE.parent).as_posix(), compress_type=zipfile.ZIP_STORED if p.suffix == ".jp2" else zipfile.ZIP_DEFLATED)
    return z


# ---------------------------------------------------------------- agreement with SL2P-PYTHON
@pytest.mark.parametrize("res", [20, 10])
def test_identical_to_sl2p_python(res):
    m = fastsl2p.run(SAFE, resolution=res, mask_nodata=False, dtype="float64")
    assert list(m) == VARS
    assert np.array_equal(m.input_flag, ref_flag(res, "inflag.u8"))
    for v in VARS:
        e, u = ref(res, v)
        assert_close(m[v].estimate, e)
        assert_close(m[v].uncertainty, u)
        assert np.array_equal(m[v].output_flag, ref_flag(res, f"{v}_outflag.u8"))


def test_float32_is_rounded_float64():
    a = fastsl2p.run(SAFE, "LAI,CCC")
    b = fastsl2p.run(SAFE, "LAI,CCC", dtype=np.float64)
    assert a["LAI"].estimate.dtype == np.float32
    for v in ("LAI", "CCC"):
        assert np.array_equal(a[v].estimate, b[v].estimate.astype(np.float32), equal_nan=True)


# ---------------------------------------------------------------- product handling
def test_info():
    i = fastsl2p.info(SAFE)
    assert (i.tile, i.spacecraft, i.processing_baseline, i.stem) == ("T34UCF", "Sentinel-2B", "05.09", "T34UCF_20230823T095559")
    assert i.boa_offsets is not None and set(i.boa_offsets) == {-1000.0}
    assert i.grids[20].shape == (110, 110) and i.grids[10].shape == (220, 220)
    assert i.grids[20].crs == "EPSG:32634" and i.angles.shape == (4, 23, 23)
    assert "T34UCF" in str(i)


def test_zip_equals_folder(zipped):
    a = fastsl2p.run(SAFE, "LAI,CWC", mask_clouds=True)
    b = fastsl2p.run(zipped, "LAI,CWC", mask_clouds=True)
    assert a.info.name == b.info.name
    for v in ("LAI", "CWC"):
        assert np.array_equal(a[v].estimate, b[v].estimate, equal_nan=True)


def test_window_and_bbox_equal_crop():
    full = fastsl2p.run(SAFE, "LAI", dtype="float64")
    w = fastsl2p.run(SAFE, "LAI", window=(10, 20, 60, 45), dtype="float64")
    assert w.shape == (25, 50) and w.window == (10, 20, 60, 45)
    assert np.array_equal(w["LAI"].estimate, full["LAI"].estimate[20:45, 10:60], equal_nan=True)
    assert w.grid.ulx == full.grid.ulx + 10 * full.grid.xdim and w.grid.uly == full.grid.uly + 20 * full.grid.ydim
    # a lon/lat box: the window holds the box's corners
    lon, lat = full.grid.lonlat()
    box = (float(lon[50, 40]), float(lat[60, 40]), float(lon[50, 70]), float(lat[40, 40]))
    b = fastsl2p.run(SAFE, "LAI", bbox=box, dtype="float64")
    c0, r0, c1, r1 = b.window
    assert c0 <= 40 and c1 >= 71 and r0 <= 41 and r1 >= 60
    assert np.array_equal(b["LAI"].estimate, full["LAI"].estimate[r0:r1, c0:c1], equal_nan=True)
    with pytest.raises(fastsl2p.Fastsl2pError, match="overlap"):
        fastsl2p.run(SAFE, "LAI", bbox=(0, 0, 1, 1))


def test_masks():
    m = fastsl2p.run(SAFE, "LAI", mask_clouds=True, return_scl=True)
    scl = m.scl
    clouds = np.isin(scl, fastsl2p.DEFAULT_SCL_MASK)
    assert clouds.any() and (~clouds).any()
    assert np.array_equal(m.masked, clouds | (scl == 0))
    assert np.isnan(m["LAI"].estimate[m.masked]).all()
    assert np.isfinite(m["LAI"].estimate[~m.masked]).all()
    # no-data masking is on by default; off it computes those pixels like SL2P-PYTHON
    keep = fastsl2p.run(SAFE, "LAI", mask_nodata=False)
    assert np.isfinite(keep["LAI"].estimate).all()
    only_water = fastsl2p.run(SAFE, "LAI", scl_classes=[6], mask_nodata=False, return_scl=True)
    assert np.array_equal(only_water.masked, only_water.scl == 6)


def test_compute_equals_run():
    m = fastsl2p.run(SAFE, "fCOVER,Albedo", dtype="float64")
    import rasterio  # noqa: F401  (only to know the reference reader works here)

    i = fastsl2p.info(SAFE)
    bands = {}
    for b in fastsl2p.BANDS_20M:
        p = next(SAFE.glob(f"GRANULE/*/IMG_DATA/R20m/*_{b}_20m.jp2"))
        with rasterio.open(p) as src:
            bands[b] = src.read(1)
    c = fastsl2p.compute(bands, i.angles, "fCOVER,Albedo", mask_nodata=True, grid=i.grids[20], dtype="float64")
    for v in ("fCOVER", "Albedo"):
        assert np.array_equal(c[v].estimate, m[v].estimate, equal_nan=True)
    # a window of the arrays, placed in the tile, gives the same values
    sub = {k: a[30:70, 5:50] for k, a in bands.items()}
    cw = fastsl2p.compute(sub, i.angles, "fCOVER", tile=(110, 110, 5, 30), dtype="float64")
    assert np.array_equal(cw["fCOVER"].estimate, m["fCOVER"].estimate[30:70, 5:50], equal_nan=True)
    with pytest.raises(fastsl2p.Fastsl2pError, match="missing bands"):
        fastsl2p.compute({"B03": bands["B03"]}, i.angles)


def test_errors(tmp_path):
    with pytest.raises(fastsl2p.Fastsl2pError):
        fastsl2p.run(tmp_path / "nothing.zip")
    with pytest.raises(fastsl2p.Fastsl2pError, match="unknown variable"):
        fastsl2p.run(SAFE, "NDVI")
    with pytest.raises(fastsl2p.Fastsl2pError, match="20 or 10"):
        fastsl2p.run(SAFE, resolution=60)
    with pytest.raises(KeyError):
        fastsl2p.run(SAFE, "LAI")["CCC"]


# ---------------------------------------------------------------- files
def test_save_and_cli_write_the_same_geotiffs(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    m = fastsl2p.run(SAFE, "LAI,CCC", mask_clouds=True)
    saved = m.save(tmp_path / "py", png=True)
    assert {p.name for p in saved} == {
        "T34UCF_20230823T095559_20m_LAI.tif", "T34UCF_20230823T095559_20m_LAI.png",
        "T34UCF_20230823T095559_20m_CCC.tif", "T34UCF_20230823T095559_20m_CCC.png",
        "T34UCF_20230823T095559_20m_flags.tif",
    }
    assert fastsl2p.main([str(SAFE), "-v", "LAI,CCC", "-c", "--png", "-q", "-o", str(tmp_path / "cli")]) == 0
    for name in ("LAI", "CCC", "flags"):
        f = f"T34UCF_20230823T095559_20m_{name}.tif"
        with rasterio.open(tmp_path / "py" / f) as a, rasterio.open(tmp_path / "cli" / f) as b:
            assert a.crs.to_epsg() == b.crs.to_epsg() == 32634
            assert a.transform == b.transform and tuple(a.transform)[:6] == m.grid.transform
            assert a.descriptions == b.descriptions
            assert np.array_equal(a.read(), b.read(), equal_nan=True)
            if name != "flags":
                assert np.array_equal(a.read(1), m[name].estimate, equal_nan=True)
                assert a.descriptions[0].startswith(name)
                assert np.isnan(a.nodata)
    png = (tmp_path / "py" / "T34UCF_20230823T095559_20m_LAI.png").read_bytes()
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert (tmp_path / "cli" / "T34UCF_20230823T095559_20m_LAI.png").read_bytes() == png


def test_run_to_files(tmp_path):
    paths = fastsl2p.run_to_files(SAFE, tmp_path, "LAI", bbox=None, window=(0, 0, 50, 40))
    assert [p.name for p in paths] == ["T34UCF_20230823T095559_20m_LAI.tif", "T34UCF_20230823T095559_20m_flags.tif"]
    assert all(p.exists() for p in paths)


def test_command_line_entry_point(tmp_path):
    exe = [sys.executable, "-m", "fastsl2p"]
    r = subprocess.run(exe + ["info", str(SAFE)], capture_output=True, text=True)
    assert r.returncode == 0 and "T34UCF" in r.stdout
    r = subprocess.run(exe + ["--bogus"], capture_output=True, text=True)
    assert r.returncode == 2 and "unknown option" in r.stderr
    r = subprocess.run(exe + [str(SAFE), "-v", "fCOVER", "-q", "-o", str(tmp_path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "T34UCF_20230823T095559_20m_fCOVER.tif").exists()


# ---------------------------------------------------------------- helpers
def test_grid_and_coordinates():
    g = fastsl2p.info(SAFE).grids[20]
    x, y = g.x(), g.y()
    assert x.shape == (110,) and x[0] == g.ulx + g.xdim / 2 and y[0] == g.uly + g.ydim / 2
    lon, lat = fastsl2p.utm_to_lonlat(32634, x[:3], y[:3])
    x2, y2 = fastsl2p.lonlat_to_utm(32634, lon, lat)
    assert np.allclose(x2, x[:3], atol=1e-6) and np.allclose(y2, y[:3], atol=1e-6)
    lo0, la0, lo1, la1 = g.lonlat_bounds()
    assert 17.8 < lo0 < lo1 < 19.7 and 54.0 < la0 < la1 < 55.1


def test_variables_and_quicklook():
    v = fastsl2p.VARIABLES["CCC"]
    assert (v.units, v.valid_range) == ("ug/cm2", (0.0, 600.0))
    assert len(v.palette(10)) == 10 and v.palette(2)[0] == "#f7f4e9"
    q = fastsl2p.colourize("LAI", np.array([[np.nan, 0.0], [3.0, 99.0]], dtype=np.float32))
    assert q.shape == (2, 2, 4) and q[0, 0, 3] == 0 and q[1, 1, 3] == 255
