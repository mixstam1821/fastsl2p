# Changelog

## 0.1.0 (unreleased)

First release.

* SL2P vegetation variables from Sentinel-2 L2A: LAI, fAPAR, fCOVER, CCC, CWC, black-sky albedo,
  each with uncertainty and output flag, plus the input (training-domain) flag; 20 m and 10 m
  networks of SL2P-PYTHON (CCRS). Results equal to SL2P-PYTHON to floating-point rounding.
* Reads the downloaded `.zip` or the `.SAFE` folder; JPEG2000 decoded in pure Rust.
* Streaming from the free AWS archive (Earth Search STAC, `sentinel-2-c1-l2a`): `fastsl2p search`
  / `fastsl2p.search()`, then scene ids, `Scene`s or item URLs in place of files; only the COG
  tiles of the area are downloaded (HTTP range requests; deflate, LZW, ZSTD).
* BOA offset and quantification from the product metadata (correct before and after baseline 04.00).
* `--bbox` (lon/lat) and `--window`: only that part of the tile is decoded; identical values.
* Cloud masking from the scene classification (`-c`, `--scl`); no-data masked by default.
* GeoTIFF output (UTM, deflate, band names, NaN no-data) and colour PNG quicklooks.
* `fastsl2p info`.
* Python package: `run`, `run_to_files`, `compute`, `info`, `Maps` (stats, save, xarray), `Grid`.
* Bokeh examples (static plots, live dashboard with field statistics), field time-series script.
