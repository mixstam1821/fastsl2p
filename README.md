# fastsl2p

**Vegetation maps from Sentinel-2, fast: leaf area index, fAPAR, vegetation cover, chlorophyll and water content, with Rust.**

<p align="center">
  <img src="https://raw.githubusercontent.com/mixstam1821/fastsl2p/main/assets/dashboard.png" width="760" alt="fastsl2p Bokeh dashboard">
</p>

Give it a Sentinel-2 L2A product (the `.zip` as you download it), or just an area and dates (it
then streams only the pixels it needs from the free archive on AWS) and get georeferenced maps of
six vegetation variables, each with a per-pixel uncertainty and quality flags. One binary, written
in Rust, and the same engine as a Python package. No SNAP, no GDAL, no Java needed.

It computes the **SL2P** algorithm (Simplified Level 2 Prototype Processor, Weiss & Baret), in the
corrected version of the Canada Centre for Remote Sensing (SL2P-PYTHON / LEAF-Toolbox). The results
are the same as SL2P-PYTHON's to floating-point rounding: every value and every flag is checked by
the tests.

* **Fast and light:** a whole 110 × 110 km tile, all six variables, in about a minute on a 2-core
  laptop, in 1.2 GB of memory. SL2P-PYTHON needs about 12 GB *per variable* for the same tile.
* **Just your area:** `--bbox` decodes only that part of the tile; a 10 × 10 km field area at 10 m
  takes ~10 s.
* **No download needed:** `fastsl2p search` finds scenes over your area in the free Sentinel-2
  archive on AWS (no account), and fastsl2p reads only your area's pixels from the cloud: a field's
  whole season in a few commands, a few MB per date instead of 1 GB.
* **Or from files:** the downloaded `.zip` or the unpacked `.SAFE` folder. JPEG2000 is decoded
  in pure Rust, so there is nothing to install on Windows, macOS or Linux.
* **Cloud masking** from the product's scene classification (`-c`), no-data masked by default.
* **GeoTIFF** output (UTM, compressed, band names) that opens directly in QGIS; colour PNG quicklooks.
* **Python:** `fastsl2p.run()` gives NumPy arrays with their georeferencing; xarray export; Bokeh
  examples including a live dashboard with field statistics and a field time-series script.
* **Correct for every product:** reads the BOA offset from the metadata (products before 2022 have
  none; SL2P-PYTHON always subtracts 1000).

```bash
fastsl2p S2B_MSIL2A_20230823T095559_N0509_R122_T34UCF_20230823T124759.zip -o out/ -c --png

# nothing downloaded first: every clear date of a field's season, from the cloud
fastsl2p search --bbox 23.70,38.05,23.75,38.08 --dates 2024-04-01/2024-09-30 --cloud 30 --run -v LAI -c -o season/
```

---

## What it computes

| Variable | Meaning | Units | Valid range |
|---|---|---|---|
| `LAI` | leaf area index: leaf area per ground area | m²/m² | 0 – 8 |
| `fAPAR` | fraction of absorbed photosynthetically active radiation | – | 0 – 1 |
| `fCOVER` | fraction of the ground covered by green vegetation | – | 0 – 1 |
| `CCC` | canopy chlorophyll content (leaf chlorophyll × LAI) | µg/cm² | 0 – 600 |
| `CWC` | canopy water content (leaf water × LAI) | g/cm² | 0 – 0.55 |
| `Albedo` | black-sky albedo | – | 0 – 0.2 |

For every variable: an **estimate**, its **uncertainty** (1 σ, from SL2P's own uncertainty
networks), and an **output flag** (estimate outside the valid range). For every pixel an **input
flag**: 0 = valid, 1 = the reflectances are outside the range SL2P was trained on (treat the value
with care: water, bright soil, snow, thin cloud), 2 = masked (clouds, no data).

Typical uses: crop monitoring and yield models, forest and grassland condition, drought, field
statistics and time series, inputs for land-surface and carbon models.

## Install

**Python package** (includes the `fastsl2p` command):

```bash
pip install fastsl2p
```

**Command line binary:** download it from the [Releases](https://github.com/mixstam1821/fastsl2p/releases)
page (Linux, macOS, Windows), or build it:

```bash
# Rust from https://rustup.rs (distribution packages are often too old)
git clone https://github.com/mixstam1821/fastsl2p.git
cd fastsl2p
cargo install --path .          # -> ~/.cargo/bin/fastsl2p
```

No other libraries are needed.

## Get data

fastsl2p needs **Level-2A** products (surface reflectance), not Level-1C.

**No download (streaming):** fastsl2p can search and read the free Sentinel-2 L2A archive on AWS
([Earth Search](https://element84.com/earth-search/) by Element 84, collection
`sentinel-2-c1-l2a`, the whole archive since 2015, no account or key). See
[Streaming from the cloud](#streaming-from-the-cloud).

**Downloads:** free from Copernicus:

* [Copernicus Browser](https://browser.dataspace.copernicus.eu): pick an area and a date, filter
  *Sentinel-2 L2A* and a cloud cover limit, and download the product (a `.zip` of ~1 GB).
* Scripts: the [Copernicus Data Space APIs](https://documentation.dataspace.copernicus.eu/APIs.html)
  (OData / STAC), e.g. with `sentinelhub`, `cdse`, or plain `requests`.

Keep the `.zip`: fastsl2p reads it as it is.

## Usage

```bash
# What is in the product (date, tile, cloud cover, processing baseline, area)
fastsl2p info PRODUCT.zip

# All six variables at 20 m, clouds masked, GeoTIFFs + colour quicklooks
fastsl2p PRODUCT.zip -o out/ -c --png

# Only LAI and fCOVER, only an area (lon/lat box W,S,E,N), at 10 m
fastsl2p PRODUCT.zip -v LAI,fCOVER -c --bbox 18.50,54.30,18.66,54.39 -r 10 -o field/

# A pixel window of the tile instead of a lon/lat box
fastsl2p PRODUCT.zip --window 1000,2000,1500,2600 -o out/

# Mask your own choice of scene classes (e.g. only clouds and shadows)
fastsl2p PRODUCT.zip --scl 3,8,9,10 -o out/

# Everything, exactly like SL2P-PYTHON (no masking at all), in double precision
fastsl2p PRODUCT.SAFE --keep-nodata --float64 -o out/
```

### Streaming from the cloud

```bash
# 1. which dates are there? Prints one line per day: date, scene id, tile, cloud %, how much
#    of the box the scene covers (the tile covering it best; whole-tile cloud cover)
fastsl2p search --bbox 23.70,38.05,23.75,38.08 --dates 2024-04-01/2024-06-30 --cloud 20

# 2. one date: give its id (from the list, like S2B_T34SGH_<date>T<time>_L2A) instead of a file;
#    only the area's pixels are downloaded
fastsl2p SCENE_ID --bbox 23.70,38.05,23.75,38.08 -c --png -o field/

# 3. or all dates at once
fastsl2p search --bbox 23.70,38.05,23.75,38.08 --dates 2024-04-01/2024-06-30 --cloud 20 --run -v LAI,fCOVER -c -o season/
```

The scene data are cloud-optimized GeoTIFFs: fastsl2p fetches only the image tiles that touch
your area, in parallel. A STAC item URL or a saved item `.json` work in place of the id, and
`--api` / `--collection` select another STAC catalogue with the same layout. Small areas are the
sweet spot; for whole tiles, downloading the product is just as good. (The archive has the 10 m
bands only at 10 m, so at 20 m fastsl2p averages B03 and B04 over 2 × 2 pixels; this differs very
slightly from the 20 m files inside a downloaded product. At 10 m the inputs are identical.)

**20 m or 10 m?** 20 m (the default) uses eight bands, including the red-edge and short-wave
infrared ones, and is the recommended choice. 10 m uses only the four 10 m bands (blue, green, red,
near-infrared): sharper, but less information per pixel (CWC in particular).

**Output files** (named after the product):

| File | Bands |
|---|---|
| `T34UCF_20230823T095559_20m_LAI.tif` (one per variable) | float32: 1 = estimate, 2 = uncertainty; NaN = no value |
| `T34UCF_20230823T095559_20m_flags.tif` | uint8: 1 = input flag (0/1/2, see above), then one output flag per variable |
| `T34UCF_20230823T095559_20m_LAI.png` (with `--png`) | colour quicklook (transparent where no value) |

All options: `fastsl2p --help`.

<p align="center">
  <img src="https://raw.githubusercontent.com/mixstam1821/fastsl2p/main/assets/lai_quicklook.png" width="360" alt="LAI quicklook">
  <img src="https://raw.githubusercontent.com/mixstam1821/fastsl2p/main/assets/histograms.png" width="430" alt="histograms">
</p>
<p align="center"><sub>Pictures from the test product (real Sentinel-2 metadata, synthetic bands; see below).</sub></p>

### Python

```python
import fastsl2p

maps = fastsl2p.run("PRODUCT.zip", ["LAI", "fCOVER"], mask_clouds=True)
lai = maps["LAI"].estimate          # numpy float32 (height, width), NaN where masked
sd = maps["LAI"].uncertainty
good = maps.valid                   # inputs inside the SL2P training domain
maps.grid.crs, maps.grid.transform  # "EPSG:32634", affine (rasterio order)
print(maps.stats()["LAI"])          # mean, median, std, min, max over valid pixels
maps.save("out", png=True)          # the same GeoTIFFs as the command line
ds = maps.to_xarray()               # xarray.Dataset on UTM x / y coordinates

# a field: only that part of the tile is decoded
field = fastsl2p.run("PRODUCT.zip", bbox=(18.50, 54.30, 18.53, 54.32), resolution=10, mask_clouds=True)

# no download: search the AWS archive and stream only the field
bbox = (23.70, 38.05, 23.75, 38.08)
for scene in fastsl2p.search(bbox, "2024-04-01/2024-09-30", max_cloud=30):
    m = fastsl2p.run(scene, "LAI", bbox=bbox, mask_clouds=True)
    print(scene.date, m.stats()["LAI"]["mean"])

# your own arrays (read with rasterio, from a data cube, ...)
maps = fastsl2p.compute({"B03": b3, "B04": b4, ...}, angles, ["LAI"])
```

Full guide: [docs/PYTHON.md](docs/PYTHON.md). Bokeh examples (static plots, a live dashboard,
field time series): [examples/](examples/).

## Benchmarks

2-core cloud VM, one full tile (T34UCF, 5490 × 5490 pixels at 20 m, 10980 × 10980 at 10 m):

| | SL2P-PYTHON | fastsl2p |
|---|---|---|
| 20 m tile, all 6 variables, product to GeoTIFFs | does not fit in 7 GB (~12 GB per variable); reading the bands alone 29.5 s | **58 s, 1.25 GB** (30 s of it JPEG2000 decoding) |
| 10 m tile, LAI | does not fit (~50 GB) | 60 s, 3.0 GB |
| 10 × 10 km area at 10 m, 2 variables, clouds masked | (reads the whole tile) | **10 s, 0.34 GB** |
| quarter 20 m tile (7.5 Mpx), all 6 variables, computation only | 30.9 s, 3.4 GB | 4.0 s, 0.56 GB |

The networks are small (~70 multiply-adds per pixel), so after the JPEG2000 decoding the run time
is mostly memory traffic; both decoding and SL2P use all cores and scale with them.

## How it works, and how it was checked

1. **Read** the product: `MTD_MSIL2A.xml` (BOA offsets, quantification), `MTD_TL.xml` (UTM grid,
   23 × 23 sun and view angle grids, band B8 detectors merged), and the bands of `IMG_DATA/R20m`
   or `R10m`, only the needed window, decoded in parallel. From the cloud: the STAC item gives the
   band COGs (scale/offset from `raster:bands`) and the same `MTD_TL.xml`; only the COG tiles
   that touch the window are fetched, with HTTP range requests.
2. **Angles** per pixel: resized and interpolated exactly like SL2P-PYTHON (scikit-image +
   SciPy), bit for bit.
3. **SL2P** per pixel, in parallel: reflectance = (DN + offset) / 10000; the calibration-domain
   check (input flag); a one-hidden-layer network for the estimate and one for the uncertainty
   per variable; the valid-range check (output flag).
4. **Write** compressed GeoTIFFs (and PNGs), one variable at a time to keep memory low.

**Verification.** The network weights are exported from SL2P-PYTHON's own files with its own
code. The tests compare every estimate, uncertainty and flag with SL2P-PYTHON on synthetic scenes
(including missing angle cells, saturated and negative values) and on a complete product, both
resolutions: the largest relative difference is 2 × 10⁻¹³. Reading a window, a zip file, the
folder, or the cloud layout (STAC item + COGs with deflate, LZW, ZSTD or no compression, served
by a local mock of the Earth Search API with range requests) gives identical values. The test product combines the **real metadata** of S2B tile T34UCF,
23 August 2023 (processing baseline 05.09) with **synthetic JPEG2000 bands**, so that it is small
enough for the repository; `tools/e2e_compare.py` runs the same comparison on any real product.
Details: [docs/ALGORITHM.md](docs/ALGORITHM.md).

## Limitations

* Sentinel-2 **L2A** only (L1C top-of-atmosphere reflectance is not what SL2P was trained on).
  Landsat is planned.
* Streaming needs internet access to `earth-search.aws.element84.com` and the archive's S3 bucket;
  behind a proxy set `HTTPS_PROXY`.
* SL2P's own limits apply: LAI saturates above ~5–6 in dense canopies, and values where the input
  flag is 1 are extrapolations. The uncertainty is the algorithm's theoretical one, not a
  validation against ground data.
* On ARM computers (Apple silicon) NumPy converts out-of-range numbers differently, so
  SL2P-PYTHON's own input flag can differ there for a few pixels; fastsl2p always reproduces the
  x86 result.

## Credits

* Algorithm: Weiss, M., Baret, F. (2016). [*S2ToolBox Level 2 products: LAI, FAPAR, FCOVER*](https://step.esa.int/docs/extra/ATBD_S2ToolBox_L2B_V1.1.pdf), INRA.
* Corrections to the ESA implementation: [Fernandes, R. et al. (2023)](https://www.sciencedirect.com/science/article/pii/S0034425723001517), Remote Sensing of Environment.
* Corrected implementation and networks: Canada Centre for Remote Sensing,
  [SL2P-PYTHON](https://github.com/djamainajib/SL2P-PYTHON) and
  [LEAF-Toolbox](https://github.com/rfernand387/LEAF-Toolbox), MIT licence (see [NOTICE](NOTICE)).
  Please cite these when you publish results made with fastsl2p.
* fastsl2p: Michael Stamatis, MIT licence.
