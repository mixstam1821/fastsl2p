# SL2P in fastsl2p: what is computed, and how it was checked

## The algorithm

SL2P (Simplified Level 2 Prototype Processor; Weiss & Baret 2016) estimates vegetation
biophysical variables from top-of-canopy reflectance with small neural networks trained on
radiative-transfer simulations (PROSPECT + SAIL) of many canopies, soils and viewing geometries.

fastsl2p uses the networks of the Canada Centre for Remote Sensing's **SL2P-PYTHON** (the same as
LEAF-Toolbox), which correct problems of the ESA SNAP implementation documented by Fernandes et
al. (2023). The weights were exported from SL2P-PYTHON's `.pkl` files with SL2P-PYTHON's own
loading code (`tools/export_nets.py`) and are stored exactly (`src/nets_data.rs`).

Per pixel:

1. **Inputs.** cos(view zenith), cos(sun zenith), cos(relative azimuth), and the band
   reflectances `(DN + BOA_ADD_OFFSET) / BOA_QUANTIFICATION_VALUE`:
   * 20 m: B03 B04 B05 B06 B07 B8A B11 B12 (11 inputs),
   * 10 m: B02 B03 B04 B08 (7 inputs).
2. **Input flag.** Each reflectance becomes a digit `ceil(10 r) mod 10`; the digits form a code
   that is looked up in the table of codes seen in the training data. Not found -> flag 1.
3. **Networks.** For each variable two networks (estimate, uncertainty), each: input scaling,
   one hidden layer of 5 `tansig` neurons, linear output, output scaling.
4. **Output flag.** Estimate outside the valid range (LAI 0–8, fAPAR 0–1, fCOVER 0–1, CCC 0–600,
   CWC 0–0.55, albedo 0–0.2) -> flag 1. Estimates are not clipped.

**Angles.** `MTD_TL.xml` has 23 × 23 grids (5 km spacing) of sun angles and, per band and
detector, of view angles. As in SL2P-PYTHON: the band B8 grids of all detectors are merged (a cell
is taken where zenith and azimuth are both given; a later detector overwrites an earlier one), the
grids are resized to 22 × 22 with scikit-image's `resize`, then zoomed to the image size with
SciPy's `zoom(order=1)`. fastsl2p reproduces both steps bit for bit (including how missing cells
spread), and the relative azimuth `|SAA − VAA|`.

## What fastsl2p does differently (by design, not in results)

| | SL2P-PYTHON | fastsl2p |
|---|---|---|
| BOA offset | always −1000 | from `MTD_MSIL2A.xml` (−1000 from baseline 04.00 / January 2022, 0 before); `--offset` to force |
| Variables | one run per variable | any set in one pass |
| Memory | ~400 bytes per pixel per variable (full-size float arrays) | bands + outputs only |
| Area | whole tile | `bbox` / `window`: only that part decoded; identical values |
| Input | unzipped .SAFE | .zip, .SAFE, or streamed from a STAC catalogue (COGs); at 20 m the streamed B03/B04 are 2 × 2 averages of the 10 m COGs (the archive has no 20 m versions), very slightly different from ESA's R20m files |
| Masks | none | no-data masked by default (`--keep-nodata` to compute them); optional SCL cloud mask |
| Rectangular images | angles zoomed with the row factor on both axes (square images only) | correct per axis (identical for square images) |
| NumPy 2 | fails on uint16 bands (`OverflowError`) | not affected |
| ARM | NumPy's float->uint8 cast saturates on ARM, wraps on x86, so the input flag differs | always the x86 result |

## Verification

* **Engine** (`tests/reference.rs`): four synthetic scenes (20 m and 10 m, with and without
  missing angle cells; vegetation, soil, water, no-data, saturated 65535, values just below the
  offset, boundary values) run through SL2P-PYTHON (`tools/make_reference.py`). Every estimate,
  uncertainty, input flag, output flag and NaN position is compared.
* **Whole product** (`tests/safe_reference.rs`, `tests/test_python.py`): SL2P-PYTHON's own reader
  (`read_s2`), `prepare_sl2p_inp` and `SL2P` on the test product, all six variables, 20 m and 10 m
  (`tools/make_safe_reference.py`), against fastsl2p's reader and engine.
* **Consistency:** a window equals the same cut of the full tile; the zip equals the folder; the
  cloud layout (STAC item + COGs, `tools/make_test_stac.py`, served over HTTP by
  `tests/stac_server.py`, a mock of Earth Search with paging and range requests) equals the folder; the
  10 m SCL equals the 20 m SCL repeated; the command line and `Maps.save()` write identical files;
  GeoTIFFs read back with rasterio have the right CRS, transform and values.

Largest relative difference to SL2P-PYTHON in all of these: **2.2 × 10⁻¹³** (CCC, whose values
reach hundreds); all flags and NaN pixels identical.

**The test product.** Full Sentinel-2 products are ~1 GB, too big for a repository and not
downloadable in the build environment. `tools/make_test_safe.py` builds one from the **real
metadata** of S2B tile T34UCF, 23 August 2023, processing baseline 05.09 (`MTD_MSIL2A.xml` and
`MTD_TL.xml` from GDAL's test suite: real angle grids of seven detectors, real UTM geocoding, real
offsets) and **synthetic JPEG2000 bands** in the real folder layout and file names (fields, forest,
bare soil, water, a cloud with SCL classes, a no-data corner), at reduced size. To check a real
product yourself:

```bash
fastsl2p PRODUCT.SAFE -o out --float64 --keep-nodata
python tools/e2e_compare.py /path/to/SL2P-PYTHON PRODUCT.SAFE out --res 20
```

(SL2P-PYTHON needs ~12 GB of memory per variable for a full tile; use `--vars LAI`.)

**JPEG2000.** Decoded with the `openjp2` crate, a Rust port of OpenJPEG; lossless 16-bit data
decodes exactly (checked against the source arrays of the test files and against GDAL).

## References

* Weiss, M., Baret, F. (2016). S2ToolBox Level 2 products: LAI, FAPAR, FCOVER. Version 1.1. INRA.
  <https://step.esa.int/docs/extra/ATBD_S2ToolBox_L2B_V1.1.pdf>
* Fernandes, R. et al. (2023). Remote Sensing of Environment.
  <https://www.sciencedirect.com/science/article/pii/S0034425723001517>
* SL2P-PYTHON: <https://github.com/djamainajib/SL2P-PYTHON> · LEAF-Toolbox: <https://github.com/rfernand387/LEAF-Toolbox>
