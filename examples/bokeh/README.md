# Plotting fastsl2p maps with Bokeh

`fastsl2p.run()` returns NumPy arrays plus their georeferencing, which is all Bokeh needs.

```bash
pip install fastsl2p bokeh
cd examples/bokeh
```

| File | What it is |
|---|---|
| `fastsl2p_bokeh.py` | small helpers used by the scripts (import them in your own code too) |
| `bokeh_plots.py` | five static plots, each a standalone HTML file |
| `bokeh_dashboard.py` | a live dashboard (Bokeh server): any variable, cloud mask, compute the view at 10 m, field statistics |
| `../python/field_timeseries.py` | LAI / fCOVER time series of a field over many products (CSV + Bokeh plot) |

## 1. The two things to know

**Maps are on UTM, basemaps on Web Mercator.** Sentinel-2 tiles are in a UTM zone; Bokeh's map
tiles are EPSG:3857. `MercGrid` resamples maps onto a Web-Mercator grid (nearest pixel, using
fastsl2p's fast coordinate conversion) so they sit on a real basemap:

```python
from fastsl2p_bokeh import MercGrid
mg = MercGrid(maps.grid, max_size=1600)        # once per grid
img = mg.sample(maps["LAI"].estimate)           # float32, row 0 = south (as Bokeh draws images)
```

**Rows go upwards in Bokeh.** fastsl2p's row 0 is north; `MercGrid.sample` already flips. For a
plain plot on the UTM grid without basemap: `p.image(image=[a[::-1]], x=left, y=bottom, dw=..., dh=...)`
(`plot_in_utm` does this).

## 2. Minimal example

```python
import fastsl2p
from bokeh.plotting import show
from fastsl2p_bokeh import MercGrid, add_variable, map_figure

maps = fastsl2p.run("PRODUCT.zip", ["LAI"], mask_clouds=True, bbox=(18.4, 54.25, 18.8, 54.45))
mg = MercGrid(maps.grid)
p = map_figure(mg, title="Leaf area index")          # satellite basemap (Esri, no API key)
add_variable(p, maps, mg, "LAI")                     # colour bar + hover: LAI ± uncertainty, flag, lon/lat
show(p)
```

The colour scales are the ones of fastsl2p's PNG quicklooks: `fastsl2p.VARIABLES["LAI"].palette()`
gives them as 256 hex colours, `display_range` their limits.

## 3. Static plots

```bash
python bokeh_plots.py PRODUCT.zip --out plots              # whole tile
python bokeh_plots.py PRODUCT.zip --bbox 18.4,54.25,18.8,54.45   # an area
```

`lai_map.html`, `estimate_uncertainty.html` (linked), `all_variables.html` (six linked maps),
`flags.html` (valid / outside training domain / masked), `histograms.html`. `--no-tiles` for
offline use. Whole tiles make big HTML files (tens of MB): use `--bbox` for sharing.

## 4. Live dashboard

```bash
bokeh serve --show bokeh_dashboard.py --args PRODUCT.zip
bokeh serve --show bokeh_dashboard.py --args SCENE_ID     # a cloud scene: an id from `fastsl2p search`
```

With a cloud scene, start zoomed in: "Whole tile" streams all bands of the tile (~1 GB); "Compute
this view" downloads only the area on screen.

* Variable, layer (estimate / uncertainty / input flag), opacity, basemap.
* Cloud masking on/off.
* **Compute this view**: zoom in and compute just that area at 10 m or 20 m (fast, only the area
  is decoded). **Whole tile** goes back.
* **Field statistics**: choose the box-select tool (dashed square) and drag over a field: mean,
  median, std and mean uncertainty of every variable over its valid pixels, its area in hectares,
  and a histogram.
* **Save GeoTIFFs** writes what is shown (all variables, plus PNGs) to `./dashboard_out`.

Computation runs in a background thread (fastsl2p releases the GIL), so the page stays responsive.
A whole 20 m tile takes about a minute on 2 cores.

## 5. Time series of a field

```bash
python ../python/field_timeseries.py --bbox 18.50,54.30,18.53,54.32 products/*.zip --html field.html
```

For each product only the field is decoded and clouds are masked; dates with less than half the
field valid are skipped. Writes `field_timeseries.csv` and an interactive plot with ±1 σ whiskers.
