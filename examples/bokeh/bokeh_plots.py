"""Five static Bokeh plots of fastsl2p maps, each a standalone HTML file (no server needed).

    python bokeh_plots.py PRODUCT.zip [--bbox W,S,E,N] [--out plots]

1. lai_map.html             LAI on a satellite basemap, colour bar, hover with value ± uncertainty
2. estimate_uncertainty.html LAI and its uncertainty side by side, linked pan/zoom
3. all_variables.html       the six variables in a grid, linked
4. flags.html               where SL2P is trustworthy: valid / outside training domain / masked
5. histograms.html          distribution of every variable over the valid pixels
"""

import argparse
from pathlib import Path

import numpy as np
from bokeh.io import output_file, save
from bokeh.layouts import column, gridplot
from bokeh.models import Div, LinearColorMapper, Legend, LegendItem, NumeralTickFormatter
from bokeh.plotting import figure

import fastsl2p
from fastsl2p_bokeh import MercGrid, add_variable, colour_bar, colour_mapper, map_figure

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("product")
ap.add_argument("--bbox", help="W,S,E,N in degrees (default: the whole tile)")
ap.add_argument("--out", default="plots")
ap.add_argument("--no-tiles", action="store_true", help="no basemap (offline)")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(exist_ok=True)
tiles = None if a.no_tiles else "Esri.WorldImagery"

bbox = tuple(float(v) for v in a.bbox.split(",")) if a.bbox else None
maps = fastsl2p.run(a.product, bbox=bbox, mask_clouds=True)
print(maps)
mg = MercGrid(maps.grid, max_size=1400)
date = (maps.info.sensing_time or "")[:10]
name = f"{maps.info.tile} {date}"

# 1. LAI on a basemap
p = map_figure(mg, title=f"Leaf area index, {name}", tiles=tiles)
add_variable(p, maps, mg, "LAI")
output_file(out / "lai_map.html", title="LAI")
save(p)

# 2. estimate and uncertainty, linked
p1 = map_figure(mg, title="LAI estimate", tiles=tiles)
add_variable(p1, maps, mg, "LAI")
p2 = map_figure(mg, title="LAI uncertainty (1 sigma)", tiles=tiles, x_range=p1.x_range, y_range=p1.y_range)
m = colour_mapper("LAI", uncertainty=True)
p2.image(image=[mg.sample(maps["LAI"].uncertainty)], **{k: v[0] for k, v in mg.placement.items()}, color_mapper=m, global_alpha=0.9)
p2.add_layout(colour_bar(m, "m2/m2"), "right")
output_file(out / "estimate_uncertainty.html", title="LAI and uncertainty")
save(gridplot([[p1, p2]], sizing_mode="stretch_both"))

# 3. all six variables
figs = []
for v in maps:
    f = map_figure(mg, title=f"{v}: {maps[v].info.long_name}", tiles=tiles, **({} if not figs else dict(x_range=figs[0].x_range, y_range=figs[0].y_range)))
    add_variable(f, maps, mg, v)
    figs.append(f)
output_file(out / "all_variables.html", title="SL2P variables")
save(gridplot(figs, ncols=3, sizing_mode="stretch_both"))

# 4. flags: three categories
p = map_figure(mg, title="Input flag: where to trust SL2P", tiles=tiles)
fl = mg.sample(maps.input_flag, fill=np.nan)
colours = ["#1a9850", "#fdae61", "#808080"]
r = p.image(image=[fl], **{k: v[0] for k, v in mg.placement.items()}, color_mapper=LinearColorMapper(palette=colours, low=-0.5, high=2.5, nan_color=(0, 0, 0, 0)), global_alpha=0.8)
items = []
for c, label in zip(colours, ["valid", "outside training domain", "masked (clouds / no data)"]):
    # legend swatches: points far outside the shown area
    g = p.scatter(x=[mg.x0 - 1e7], y=[mg.y0 - 1e7], color=c, size=12, marker="square")
    items.append(LegendItem(label=label, renderers=[g]))
p.add_layout(Legend(items=items, location="top_left"))
pct = [100 * np.mean(maps.input_flag == k) for k in range(3)]
output_file(out / "flags.html", title="flags")
save(column(Div(text=f"<b>{name}</b>: valid {pct[0]:.1f}% · outside domain {pct[1]:.1f}% · masked {pct[2]:.1f}%", height=24), p, sizing_mode="stretch_both"))

# 5. histograms over valid pixels
hs = []
for v in maps:
    e = maps[v].estimate[maps.valid]
    e = e[np.isfinite(e)]
    lo, hi = maps[v].info.display_range
    counts, edges = np.histogram(e, bins=60, range=(lo, hi))
    h = figure(title=f"{v} [{maps[v].units}]  mean {e.mean():.3g}, median {np.median(e):.3g}", height=260, sizing_mode="stretch_width", tools="save")
    h.quad(top=counts, bottom=0, left=edges[:-1], right=edges[1:], fill_color=maps[v].info.palette(60), line_color=None)
    h.y_range.start = 0
    h.yaxis.formatter = NumeralTickFormatter(format="0a")
    h.yaxis.axis_label = "pixels"
    hs.append(h)
output_file(out / "histograms.html", title="histograms")
save(gridplot(hs, ncols=2, sizing_mode="stretch_width"))

print("wrote", ", ".join(str(p) for p in sorted(out.glob("*.html"))))
