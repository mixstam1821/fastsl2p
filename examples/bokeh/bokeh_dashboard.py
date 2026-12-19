"""Interactive fastsl2p dashboard (Bokeh server): vegetation maps of a Sentinel-2 product, live.

    bokeh serve --show bokeh_dashboard.py --args PRODUCT.zip

Then open http://localhost:5006/bokeh_dashboard. What it does:

* Shows any of the six variables (estimate, uncertainty, or the flags) on a satellite basemap,
  with hover: value ± uncertainty, flag, lon/lat.
* Cloud masking on/off (recomputed in a second or two).
* "Compute this view": zoom in on your area and compute it at full 10 m or 20 m resolution;
  only that part of the tile is decoded, so it is fast.
* Box-select a field (the dashed-square tool) -> mean, median, spread and area of every variable
  inside it, plus a histogram.
* "Save GeoTIFFs" writes what is on screen (all variables) to ./dashboard_out.

Computation runs in a background thread (fastsl2p releases the GIL), so the page stays responsive.
"""

import sys
import threading
import time
from functools import partial

import numpy as np
from bokeh.events import SelectionGeometry
from bokeh.io import curdoc
from bokeh.layouts import column, row
from bokeh.models import (
    BoxSelectTool, Button, CheckboxGroup, ColumnDataSource, Div, HoverTool, LinearColorMapper, RadioButtonGroup, Select, Slider,
)
from bokeh.plotting import figure

import fastsl2p
from fastsl2p_bokeh import MercGrid, colour_bar, colour_mapper, lonlat_formatters, merc_to_lonlat

PRODUCT = sys.argv[1] if len(sys.argv) > 1 else None
if PRODUCT is None:
    raise SystemExit("usage: bokeh serve --show bokeh_dashboard.py --args PRODUCT.zip")
INFO = fastsl2p.info(PRODUCT)
VARS = list(fastsl2p.VARIABLES)
LAYERS = ["estimate", "uncertainty", "input flag"]
BASEMAPS = {"Esri imagery": "Esri.WorldImagery", "Esri grey": "Esri.WorldGrayCanvas", "OpenStreetMap": "OpenStreetMap.Mapnik", "(none)": None}
MAX_SCREEN = 1600
doc = curdoc()
state = {"maps": None, "mg": None, "busy": False}

# ---------------------------------------------------------------- widgets
title = Div(text=f"<h3 style='margin:4px 0;word-break:break-all'>{INFO.name}</h3>{INFO.spacecraft or ''} · tile {INFO.tile} · {(INFO.sensing_time or '')[:19]} · cloud cover {INFO.cloud_cover or 0:.1f}%")
var_sel = Select(title="Variable", value="LAI", options=[(v, f"{v} – {fastsl2p.VARIABLES[v].long_name}") for v in VARS], width=260)
layer = RadioButtonGroup(labels=LAYERS, active=0)
opts = CheckboxGroup(labels=["mask clouds, shadows, cirrus, snow (SCL)"], active=[0])
res = RadioButtonGroup(labels=["20 m", "10 m"], active=0)
view_btn = Button(label="Compute this view", button_type="primary", width=260)
tile_btn = Button(label="Whole tile (20 m)", width=260)
save_btn = Button(label="Save GeoTIFFs", width=260)
alpha = Slider(title="Opacity", start=0, end=1, step=0.05, value=0.85, width=260)
base = Select(title="Basemap", value="Esri imagery", options=list(BASEMAPS), width=260)
status = Div(text="", width=260)
stats = Div(text="<i>Box-select an area (dashed-square tool) for statistics.</i>", width=420)

# ---------------------------------------------------------------- figure
p = figure(x_axis_type="mercator", y_axis_type="mercator", match_aspect=True, sizing_mode="stretch_both",
           tools="pan,wheel_zoom,box_zoom,reset,save", active_scroll="wheel_zoom")
p.grid.visible = False
state["tile"] = p.add_tile(BASEMAPS[base.value], retina=True)
src = ColumnDataSource(dict(image=[np.zeros((1, 1), np.float32)], unc=[np.zeros((1, 1), np.float32)], flag=[np.zeros((1, 1), np.float32)], x=[0], y=[0], dw=[1], dh=[1]))
mapper = colour_mapper("LAI")
img = p.image(image="image", x="x", y="y", dw="dw", dh="dh", source=src, color_mapper=mapper, global_alpha=alpha.value)
cbar = colour_bar(mapper, "LAI [m2/m2]")
p.add_layout(cbar, "right")
hover = HoverTool(renderers=[img], tooltips=[("value", "@image{0.000}"), ("uncertainty", "@unc{0.000}"), ("input flag", "@flag{0} (0 ok, 1 outside domain, 2 masked)"), ("lon", "$x{custom}"), ("lat", "$y{custom}")], formatters=lonlat_formatters())
box = BoxSelectTool(dimensions="both", continuous=False)
p.add_tools(hover, box)
sel_box = ColumnDataSource(dict(x=[], y=[], w=[], h=[]))
p.rect("x", "y", "w", "h", source=sel_box, fill_alpha=0.05, line_color="red", line_width=2, line_dash="dashed")

hist = figure(height=220, width=420, title="Histogram of the selection", tools="save", toolbar_location=None)
hist_src = ColumnDataSource(dict(left=[], right=[], top=[]))
hist.quad(left="left", right="right", top="top", bottom=0, source=hist_src, fill_color="#41ab5d", line_color=None)
hist.y_range.start = 0


# ---------------------------------------------------------------- drawing
def layer_array(maps, mg, var, lay):
    if lay == "estimate":
        return mg.sample(maps[var].estimate)
    if lay == "uncertainty":
        return mg.sample(maps[var].uncertainty)
    return mg.sample(maps.input_flag, fill=np.nan)


def redraw(reset_range=False):
    maps, mg = state["maps"], state["mg"]
    if maps is None:
        return
    var, lay = var_sel.value, LAYERS[layer.active]
    d = mg.placement
    d["image"] = [layer_array(maps, mg, var, lay)]
    d["unc"] = [mg.sample(maps[var].uncertainty)]
    d["flag"] = [mg.sample(maps.input_flag, fill=2)]
    if lay == "input flag":
        m = LinearColorMapper(palette=["#1a9850", "#fdae61", "#808080"], low=-0.5, high=2.5, nan_color=(0, 0, 0, 0))
        cbar.title = "0 valid · 1 outside domain · 2 masked"
    else:
        m = colour_mapper(var, uncertainty=lay == "uncertainty")
        cbar.title = f"{var} {lay} [{maps[var].units}]"
    img.glyph.color_mapper = m
    cbar.color_mapper = m
    src.data = d
    if reset_range:
        p.x_range.start, p.x_range.end = mg.x0, mg.x1
        p.y_range.start, p.y_range.end = mg.y0, mg.y1


def compute(bbox=None, resolution=20):
    """Runs fastsl2p in a thread, then updates the page."""
    if state["busy"]:
        return
    state["busy"] = True
    status.text = f"<b>computing {'the view' if bbox else 'the whole tile'} at {resolution} m …</b>"

    def work():
        t = time.time()
        try:
            maps = fastsl2p.run(PRODUCT, VARS, resolution=resolution, bbox=bbox, mask_clouds=0 in opts.active)
            mg = MercGrid(maps.grid, max_size=MAX_SCREEN)
            msg = f"{maps.shape[1]} × {maps.shape[0]} px at {resolution} m in {time.time() - t:.1f} s<br>{100 * maps.valid.mean():.1f}% valid · {100 * np.mean(maps.input_flag == 1):.1f}% outside domain · {100 * maps.masked.mean():.1f}% masked"
            doc.add_next_tick_callback(partial(done, maps, mg, msg, bbox is None))
        except fastsl2p.Fastsl2pError as e:
            doc.add_next_tick_callback(partial(failed, str(e)))

    threading.Thread(target=work, daemon=True).start()


def done(maps, mg, msg, reset):
    state.update(maps=maps, mg=mg, busy=False)
    status.text = msg
    redraw(reset_range=reset)


def failed(msg):
    state["busy"] = False
    status.text = f"<span style='color:#b00'>{msg}</span>"


def view_bbox():
    lon, lat = merc_to_lonlat([p.x_range.start, p.x_range.end], [p.y_range.start, p.y_range.end])
    return (float(lon[0]), float(lat[0]), float(lon[1]), float(lat[1]))


# ---------------------------------------------------------------- statistics of a selected box
def on_select(event):
    maps = state["maps"]
    g = event.geometry
    if maps is None or g.get("type") != "rect":
        return
    xs, ys = (g["x0"], g["x1"]), (g["y0"], g["y1"])
    sel_box.data = dict(x=[sum(xs) / 2], y=[sum(ys) / 2], w=[abs(xs[1] - xs[0])], h=[abs(ys[1] - ys[0])])
    # box corners -> UTM -> pixel window of the maps' grid
    lon, lat = merc_to_lonlat(np.array([xs[0], xs[1], xs[0], xs[1]]), np.array([ys[0], ys[0], ys[1], ys[1]]))
    ux, uy = fastsl2p.lonlat_to_utm(maps.grid.epsg, lon, lat)
    gr = maps.grid
    c0, c1 = int(max(0, np.floor((ux.min() - gr.ulx) / gr.xdim))), int(min(gr.width, np.ceil((ux.max() - gr.ulx) / gr.xdim)))
    r0, r1 = int(max(0, np.floor((uy.max() - gr.uly) / gr.ydim))), int(min(gr.height, np.ceil((uy.min() - gr.uly) / gr.ydim)))
    if c1 <= c0 or r1 <= r0:
        stats.text = "<i>The box is outside the computed area.</i>"
        return
    ok = maps.valid[r0:r1, c0:c1]
    area_ha = ok.sum() * abs(gr.xdim * gr.ydim) / 1e4
    rows = []
    for v in maps:
        e = maps[v].estimate[r0:r1, c0:c1][ok]
        u = maps[v].uncertainty[r0:r1, c0:c1][ok]
        if e.size:
            rows.append(f"<tr><td><b>{v}</b></td><td>{e.mean():.3g}</td><td>{np.median(e):.3g}</td><td>{e.std():.3g}</td><td>{u.mean():.3g}</td><td>{maps[v].units}</td></tr>")
    stats.text = (
        f"<b>Selection</b>: {c1 - c0} × {r1 - r0} px, {ok.sum()} valid ({area_ha:.1f} ha), {100 * (1 - ok.mean()):.0f}% excluded<br>"
        "<table style='border-collapse:collapse' cellpadding=3><tr><th></th><th>mean</th><th>median</th><th>std</th><th>mean unc.</th><th></th></tr>"
        + "".join(rows) + "</table>"
    )
    v = var_sel.value
    e = maps[v].estimate[r0:r1, c0:c1][ok]
    if e.size:
        lo, hi = fastsl2p.VARIABLES[v].display_range
        counts, edges = np.histogram(e, bins=40, range=(lo, hi))
        hist_src.data = dict(left=edges[:-1], right=edges[1:], top=counts)
        hist.title.text = f"{v} in the selection [{maps[v].units}]"


def on_save():
    maps = state["maps"]
    if maps is not None:
        paths = maps.save("dashboard_out", png=True)
        status.text = f"saved {len(paths)} files to dashboard_out/"


def on_basemap(attr, old, new):
    if state["tile"] is not None:
        p.renderers = [r for r in p.renderers if r is not state["tile"]]
        state["tile"] = None
    if BASEMAPS[new]:
        t = p.add_tile(BASEMAPS[new], retina=True)
        p.renderers = [t] + [r for r in p.renderers if r is not t]  # basemap below the map
        state["tile"] = t


def on_mask(attr, old, new):
    maps = state["maps"]
    whole = maps is None or maps.window == (0, 0, maps.tile.width, maps.tile.height)
    compute(bbox=None if whole else view_bbox(), resolution=maps.resolution if maps else 20)


var_sel.on_change("value", lambda a, o, n: redraw())
layer.on_change("active", lambda a, o, n: redraw())
alpha.on_change("value", lambda a, o, n: setattr(img.glyph, "global_alpha", n))
opts.on_change("active", on_mask)
view_btn.on_click(lambda: compute(bbox=view_bbox(), resolution=20 if res.active == 0 else 10))
tile_btn.on_click(lambda: compute(None, 20))
save_btn.on_click(on_save)
base.on_change("value", on_basemap)
p.on_event(SelectionGeometry, on_select)

controls = column(title, var_sel, layer, opts, alpha, base, Div(text="<b>Area</b>"), res, view_btn, tile_btn, save_btn, status, stats, hist, width=440)
doc.add_root(row(controls, p, sizing_mode="stretch_both"))
doc.title = "fastsl2p dashboard"
compute(None, 20)
