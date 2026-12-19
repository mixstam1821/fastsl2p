# fastsl2p in Python

The Python package is the Rust engine compiled as a native module (PyO3), plus a thin Python layer
with keyword arguments, result classes and type hints. Same code, same results as the command line.

* [Install](#install)
* [Quick start](#quick-start)
* [`run()`: a product to maps](#run-a-product-to-maps)
* [The result: `Maps`](#the-result-maps)
* [Areas: `bbox` and `window`](#areas-bbox-and-window)
* [Streaming from the cloud: `search()` and `Scene`](#streaming-from-the-cloud-search-and-scene)
* [Masks and flags](#masks-and-flags)
* [Files: `save()` and `run_to_files()`](#files-save-and-run_to_files)
* [Your own arrays: `compute()`](#your-own-arrays-compute)
* [Other functions](#other-functions)
* [Recipes](#recipes)
* [Building from source](#building-from-source)

## Install

```bash
pip install fastsl2p            # wheels for Linux, macOS and Windows, Python >= 3.9
pip install "fastsl2p[xarray]"  # with xarray for Maps.to_xarray()
```

The only dependency is NumPy. `pip install fastsl2p` also installs the `fastsl2p` command (the
same as the Rust binary), and `python -m fastsl2p` works too.

## Quick start

```python
import fastsl2p

print(fastsl2p.info("S2B_MSIL2A_20230823T095559_N0509_R122_T34UCF_20230823T124759.zip"))

maps = fastsl2p.run("S2B_MSIL2A_20230823T095559_N0509_R122_T34UCF_20230823T124759.zip", mask_clouds=True)
print(maps)                       # <Maps LAI, fAPAR, fCOVER, CCC, CWC, Albedo 5490x5490 at 20 m ...>
lai = maps["LAI"].estimate        # numpy float32 (5490, 5490), NaN where masked
maps.save("out", png=True)
```

## `run()`: a product to maps

```python
fastsl2p.run(product, variables=None, *, resolution=20, bbox=None, window=None,
             mask_clouds=False, scl_classes=None, mask_nodata=True, offset=None,
             dtype="float32", return_scl=False, threads=None) -> Maps
```

| Argument | |
|---|---|
| `product` | the L2A `.zip` as downloaded, the `.SAFE` folder, its `MTD_MSIL2A.xml`, a `GRANULE/L2A_*` folder, a folder holding one `.SAFE`; or a cloud scene: a `Scene` from `search()`, a scene id (`"S2B_T34UCF_20230823T095559_L2A"`), a STAC item URL or `.json` |
| `variables` | list of names (`"LAI"`, `"fAPAR"`, `"fCOVER"`, `"CCC"`, `"CWC"`, `"Albedo"`; case-insensitive), a string `"LAI,fCOVER"`, or `None` / `"all"` |
| `resolution` | `20` (8 bands, recommended) or `10` (the 4 bands at 10 m) |
| `bbox` | `(lon_min, lat_min, lon_max, lat_max)` in degrees: only this area |
| `window` | `(col0, row0, col1, row1)`: only this pixel window of the tile (at `resolution`) |
| `mask_clouds` | mask SCL classes `DEFAULT_SCL_MASK` = 0 no data, 1 saturated, 3 cloud shadow, 8/9 cloud, 10 cirrus, 11 snow |
| `scl_classes` | mask these SCL classes instead (`SCL_CLASSES` has their names) |
| `mask_nodata` | mask pixels with no data (all bands 0); default True. False = SL2P-PYTHON behaviour |
| `offset` | BOA offset for every band, instead of reading it from the product (`-1000` or `0`) |
| `dtype` | `"float32"` or `"float64"` estimates and uncertainties (float64 = bit-comparable with SL2P-PYTHON) |
| `return_scl` | also return the scene classification on the same grid (`maps.scl`) |
| `threads` | worker threads (default: all cores) |
| `api`, `collection` | STAC catalogue used to look up a scene id (default Earth Search, `sentinel-2-c1-l2a`) |

Errors (unreadable product, unknown variable, area outside the tile, ...) raise
`fastsl2p.Fastsl2pError`. The GIL is released while Rust works, so you can run several products
in threads.

## The result: `Maps`

`Maps` is a mapping `name -> VariableMap`, plus the shared information:

```python
maps["LAI"]                  # VariableMap (names are case-insensitive)
list(maps)                   # ['LAI', 'fCOVER', ...]
maps.input_flag              # uint8 (h, w): 0 valid, 1 outside training domain, 2 masked
maps.valid                   # bool: input_flag == 0
maps.masked                  # bool: input_flag == 2
maps.grid                    # Grid of the maps (UTM)
maps.tile                    # Grid of the full tile at this resolution
maps.window                  # (col0, row0, col1, row1) in the tile
maps.info                    # ProductInfo: name, tile, spacecraft, sensing_time, cloud_cover, baseline, offsets
maps.offset                  # the BOA offset used, and where it came from
maps.resolution              # 20 or 10
maps.scl                     # with return_scl=True
maps.stats()                 # {"LAI": {"mean", "median", "std", "min", "max", "count"}, ...} over valid pixels
maps.save(out_dir, png=False)
maps.to_xarray()
```

`VariableMap`:

```python
v = maps["LAI"]
v.estimate, v.uncertainty    # float32/float64 (h, w), NaN where masked
v.output_flag                # uint8: 1 = estimate outside the valid range
v.units, v.info              # "m2/m2", VariableInfo(long_name, valid_range, display_range, ...)
v.quicklook()                # (h, w, 4) uint8 RGBA colour image
```

`Grid` (north-up, metres):

```python
g = maps.grid
g.crs, g.epsg                # "EPSG:32634", 32634
g.width, g.height, g.shape
g.transform                  # (a, b, c, d, e, f) for rasterio / affine.Affine(*g.transform)
g.geotransform               # GDAL order
g.bounds                     # (left, bottom, right, top)
g.x(), g.y()                 # pixel-centre coordinates
g.lonlat()                   # lon, lat of every pixel centre (h, w)
g.lonlat_bounds()
```

## Areas: `bbox` and `window`

```python
field = fastsl2p.run("PRODUCT.zip", bbox=(18.50, 54.30, 18.53, 54.32), resolution=10)
```

* The window is the smallest pixel rectangle that holds the lon/lat box (the box's edges are
  followed, since they are curved in UTM).
* Only that part of the JPEG2000 bands is decoded, so small areas are much faster than the tile.
* Values are **identical** to computing the whole tile and cutting the window out (the angles are
  interpolated over the full tile). The tests check this.
* A box that does not overlap the tile raises `Fastsl2pError` ("does not overlap").

## Streaming from the cloud: `search()` and `Scene`

```python
fastsl2p.search(bbox, dates, *, max_cloud=None, best_per_day=True, limit=500, api=None, collection=None) -> list[Scene]
```

Searches the free Sentinel-2 L2A archive on AWS (Element 84 Earth Search, no account or key).
`dates` is `"2024-05-01/2024-09-30"`, one day `"2024-06-15"`, or open `"2024-05-01/.."`;
`max_cloud` filters on the tile's cloud cover. Neighbouring tiles overlap, so by default only the
scene covering the box best is kept for each day (`best_per_day=False` returns all).

```python
bbox = (23.70, 38.05, 23.75, 38.08)
scenes = fastsl2p.search(bbox, "2024-04-01/2024-09-30", max_cloud=30)
s = scenes[0]
s.id, s.date, s.tile, s.cloud_cover, s.coverage   # coverage: fraction of the box in the footprint
s.href, s.item                                     # STAC item URL and dict

maps = fastsl2p.run(s, ["LAI", "fCOVER"], bbox=bbox, mask_clouds=True)
```

`run`, `run_to_files` and `info` take a `Scene`, a scene id, or a STAC item URL like a file.
Only the image tiles that touch the area are downloaded (HTTP range requests, in parallel), so a
field costs a few MB per date. `Scene.from_json(text)` makes a scene from STAC item JSON of any
client (e.g. `pystac`), as long as it has the Earth Search asset layout (`red`, `green`, ...,
`scl`, `granule_metadata`).

At 20 m, B03 and B04 come from the 10 m COGs averaged over 2 × 2 pixels (the archive has no 20 m
versions); this differs very slightly from a downloaded product's R20m files. At 10 m the inputs
are identical. Behind a proxy, set `HTTPS_PROXY`.

## Masks and flags

* `maps.input_flag == 1`: the band reflectances fall outside the combinations SL2P was trained on.
  The value is still computed but is an extrapolation: water, bright bare soil, snow, cloud edges.
  For statistics use `maps.valid`.
* `maps.input_flag == 2`: masked; estimate and uncertainty are NaN.
* `maps[v].output_flag == 1`: the estimate is outside the variable's valid range (e.g. LAI < 0).
  SL2P does not clip it; clip yourself if you need to: `np.clip(lai, 0, 8)`.
* The default no-data mask only takes pixels where a band is 0 (outside the swath). Cloud masking
  is off by default, so that results match SL2P-PYTHON unless you ask for it.

## Files: `save()` and `run_to_files()`

`maps.save(out_dir, png=False, prefix=None)` writes the same files as the command line:
`<stem>_<VAR>.tif` (estimate, uncertainty), `<stem>_flags.tif`, and with `png=True` colour
quicklooks. `<stem>` is e.g. `T34UCF_20230823T095559_20m`.

`fastsl2p.run_to_files(product, out_dir, variables, ..., png=False)` does the whole thing in Rust,
one variable at a time (lowest memory: bands + one variable), and returns the paths.

## Your own arrays: `compute()`

For bands you already have in memory (from rasterio, a data cube, another reader):

```python
fastsl2p.compute(bands, angles, variables=None, *, resolution=20, offset=-1000.0, scale=0.0001,
                 mask=None, mask_nodata=False, grid=None, tile=None, dtype="float32", threads=None) -> Maps
```

* `bands`: uint16 L2A digital numbers: a dict `{"B03": a, ...}` with the bands of
  `fastsl2p.BANDS_20M` (`B03 B04 B05 B06 B07 B8A B11 B12`) or `BANDS_10M` (`B02 B03 B04 B08`), or a
  list / (bands, h, w) array in that order.
* `angles`: `(4, 23, 23)` sun zenith, sun azimuth, view zenith, view azimuth grids from
  `MTD_TL.xml` (`fastsl2p.info(product).angles` has them), or `(4, 22, 22)` already resized.
* `mask`: optional (h, w), non-zero = masked. `grid`: a `Grid` (enables `save()`).
* `tile`: `(tile_width, tile_height, col0, row0)` when the arrays are a window of a tile.

```python
import rasterio, fastsl2p

info = fastsl2p.info("PRODUCT.SAFE")
bands = {}
for b in fastsl2p.BANDS_20M:
    with rasterio.open(f"PRODUCT.SAFE/GRANULE/.../IMG_DATA/R20m/T34UCF_20230823T095559_{b}_20m.jp2") as src:
        bands[b] = src.read(1)
maps = fastsl2p.compute(bands, info.angles, ["LAI"], grid=info.grids[20])
```

## Other functions

| | |
|---|---|
| `info(product) -> ProductInfo` | metadata, full-tile grids (`.grids[10/20/60]`), angle grids; `print()` it |
| `run_to_files(...)` | see above |
| `colourize(variable, estimate)` | RGBA quicklook array with the variable's colour scale |
| `utm_to_lonlat(epsg, x, y)`, `lonlat_to_utm(epsg, lon, lat)` | fast vectorised conversions (WGS 84 / UTM) |
| `VARIABLES` | `{name: VariableInfo}`; `VariableInfo.palette(n)` gives hex colours for Bokeh / matplotlib |
| `SCL_CLASSES`, `DEFAULT_SCL_MASK`, `BANDS_20M`, `BANDS_10M` | constants |
| `main(argv)` | the command line |

## Recipes

**Field time series**, straight from the cloud:

```python
import fastsl2p
bbox = (23.70, 38.05, 23.72, 38.06)
for s in fastsl2p.search(bbox, "2024-03-01/2024-09-30", max_cloud=40):
    m = fastsl2p.run(s, "LAI", bbox=bbox, mask_clouds=True)
    if m.valid.mean() > 0.5:
        print(s.date, round(m.stats()["LAI"]["mean"], 2))
```

The same works with a list of downloaded products instead of `search()`.

A complete script with CSV and a Bokeh plot: `examples/python/field_timeseries.py`.

**Several products in parallel** (the GIL is released; give each a share of the cores):

```python
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(2) as ex:
    results = list(ex.map(lambda p: fastsl2p.run(p, "LAI", threads=4), products))
```

**matplotlib**:

```python
import matplotlib.pyplot as plt
l, b, r, t = maps.grid.bounds
plt.imshow(maps["LAI"].estimate, extent=(l, r, b, t), vmin=0, vmax=6, cmap="YlGn")
plt.colorbar(label="LAI [m²/m²]")
```

**rasterio** (write a single band your way):

```python
import rasterio
from affine import Affine
with rasterio.open("lai.tif", "w", driver="GTiff", width=maps.grid.width, height=maps.grid.height,
                   count=1, dtype="float32", crs=maps.grid.crs, transform=Affine(*maps.grid.transform)) as dst:
    dst.write(maps["LAI"].estimate, 1)
```

**Bokeh**: see `examples/bokeh/` (static plots, a live dashboard with field statistics).

## Building from source

```bash
pip install maturin
maturin develop                  # build + install into the active virtualenv (release-python profile)
pip install -r requirements-dev.txt
pytest
```

`maturin build` writes a wheel to `target/wheels/`. The `python` Cargo feature (set in
`pyproject.toml`) adds the bindings; a plain `cargo build` does not need Python at all. Passing
`--features` on the maturin command line *replaces* the pyproject list, so always include `python`.
