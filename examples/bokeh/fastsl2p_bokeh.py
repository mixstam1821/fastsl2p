"""Small helpers to show fastsl2p maps in Bokeh (shared by the examples in this folder).

* fastsl2p maps are on the tile's UTM grid; Bokeh's basemap tiles are Web Mercator (EPSG:3857).
  ``to_mercator`` resamples maps onto a Web-Mercator grid (nearest pixel, done with fastsl2p's
  own fast coordinate conversion), so they sit on a real basemap.
* ``plot_in_utm`` shows them on their own grid instead (no resampling, no basemap).
* Colours: the same colour scales as fastsl2p's PNG quicklooks, NaN transparent.
"""

from __future__ import annotations

import numpy as np
from bokeh.models import ColorBar, ColumnDataSource, CustomJSHover, HoverTool, LinearColorMapper
from bokeh.plotting import figure

import fastsl2p

R = 6378137.0
DEFAULT_TILES = "Esri.WorldImagery"  # satellite basemap, no API key; "Esri.WorldGrayCanvas" for a plain one


# ---------------------------------------------------------------- coordinates
def lonlat_to_merc(lon, lat):
    lon, lat = np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)
    return R * np.radians(lon), R * np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))


def merc_to_lonlat(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return np.degrees(x / R), np.degrees(2 * np.arctan(np.exp(y / R)) - np.pi / 2)


class MercGrid:
    """A Web-Mercator grid that covers a fastsl2p grid; ``sample`` resamples arrays onto it."""

    def __init__(self, grid: fastsl2p.Grid, max_size: int = 1600):
        lon0, lat0, lon1, lat1 = grid.lonlat_bounds()
        (self.x0, self.x1), (self.y0, self.y1) = lonlat_to_merc([lon0, lon1], [lat0, lat1])
        # Mercator pixel ~ the UTM pixel scaled by 1/cos(lat), capped at max_size pixels a side
        scale = 1.0 / np.cos(np.radians((lat0 + lat1) / 2))
        px = max(abs(grid.xdim) * scale, (self.x1 - self.x0) / max_size, (self.y1 - self.y0) / max_size)
        self.width = max(1, int(np.ceil((self.x1 - self.x0) / px)))
        self.height = max(1, int(np.ceil((self.y1 - self.y0) / px)))
        self.x1, self.y1 = self.x0 + self.width * px, self.y0 + self.height * px
        # source pixel of every target pixel (row 0 = south, as Bokeh draws images)
        mx = self.x0 + (np.arange(self.width) + 0.5) * px
        my = self.y0 + (np.arange(self.height) + 0.5) * px
        lon, lat = merc_to_lonlat(*np.meshgrid(mx, my))
        ux, uy = fastsl2p.lonlat_to_utm(grid.epsg, lon, lat)
        col = np.floor((ux - grid.ulx) / grid.xdim).astype(np.int64)
        row = np.floor((uy - grid.uly) / grid.ydim).astype(np.int64)
        self.inside = (col >= 0) & (col < grid.width) & (row >= 0) & (row < grid.height)
        self.index = np.where(self.inside, row * grid.width + col, 0)

    @property
    def placement(self) -> dict:
        return {"x": [self.x0], "y": [self.y0], "dw": [self.x1 - self.x0], "dh": [self.y1 - self.y0]}

    def sample(self, a: np.ndarray, fill=np.nan) -> np.ndarray:
        """A UTM-grid array (row 0 = north) on this grid (row 0 = south), as float32."""
        out = a.reshape(-1)[self.index].astype(np.float32)
        out[~self.inside] = fill
        return out

    def sample_rgba(self, rgba: np.ndarray) -> np.ndarray:
        """(H, W, 4) uint8 -> (h, w) uint32 for ``image_rgba``; transparent outside."""
        flat = np.ascontiguousarray(rgba).view(np.uint32).reshape(-1)
        out = flat[self.index]
        out[~self.inside] = 0
        return out


# ---------------------------------------------------------------- figures
def colour_mapper(variable: str, uncertainty: bool = False) -> LinearColorMapper:
    """The quicklook colour scale of a variable (uncertainty: 0 .. half the display range)."""
    v = fastsl2p.VARIABLES[variable]
    lo, hi = v.display_range
    if uncertainty:
        from bokeh.palettes import Magma256

        return LinearColorMapper(palette=Magma256[::-1], low=0, high=(hi - lo) / 2, nan_color=(0, 0, 0, 0))
    return LinearColorMapper(palette=v.palette(), low=lo, high=hi, nan_color=(0, 0, 0, 0))


def colour_bar(mapper, title: str) -> ColorBar:
    return ColorBar(color_mapper=mapper, title=title, label_standoff=8, width=12, location=(0, 0))


def map_figure(mg: MercGrid, *, title="", tiles: str | None = DEFAULT_TILES, **kw):
    """A Web-Mercator figure over ``mg`` with lon/lat axes and an optional basemap."""
    opts = dict(
        title=title,
        x_range=(mg.x0, mg.x1),
        y_range=(mg.y0, mg.y1),
        x_axis_type="mercator",
        y_axis_type="mercator",
        match_aspect=True,
        tools="pan,wheel_zoom,box_zoom,reset,save",
        active_scroll="wheel_zoom",
        sizing_mode="stretch_both",
    )
    opts.update(kw)
    p = figure(**opts)
    if tiles:
        p.add_tile(tiles, retina=True)
    p.grid.visible = False
    return p


def lonlat_formatters() -> dict:
    """Hover formatters: EPSG:3857 metres -> degrees, in the browser."""
    lon = CustomJSHover(code="return (value / 6378137 * 180 / Math.PI).toFixed(5) + '°'")
    lat = CustomJSHover(code="return ((2 * Math.atan(Math.exp(value / 6378137)) - Math.PI / 2) * 180 / Math.PI).toFixed(5) + '°'")
    return {"$x": lon, "$y": lat}


def variable_source(maps: fastsl2p.Maps, mg: MercGrid, variable: str) -> ColumnDataSource:
    """Image columns for one variable: estimate, uncertainty and the input flag (for hover)."""
    v = maps[variable]
    d = mg.placement
    d["image"] = [mg.sample(v.estimate)]
    d["uncertainty"] = [mg.sample(v.uncertainty)]
    d["flag"] = [mg.sample(maps.input_flag, fill=2)]
    return ColumnDataSource(d)


def add_variable(p, maps: fastsl2p.Maps, mg: MercGrid, variable: str, alpha: float = 0.9, colorbar: bool = True, hover: bool = True):
    """Draws a variable on a map figure with colour bar and a hover showing value ± uncertainty."""
    src = variable_source(maps, mg, variable)
    mapper = colour_mapper(variable)
    r = p.image(image="image", x="x", y="y", dw="dw", dh="dh", source=src, color_mapper=mapper, global_alpha=alpha)
    units = maps[variable].units
    if colorbar:
        p.add_layout(colour_bar(mapper, f"{variable} [{units}]"), "right")
    if hover:
        p.add_tools(
            HoverTool(
                renderers=[r],
                tooltips=[
                    (variable, f"@image{{0.000}} ± @uncertainty{{0.000}} {units}"),
                    ("input flag", "@flag{0} (0 ok, 1 outside domain, 2 masked)"),
                    ("lon", "$x{custom}"),
                    ("lat", "$y{custom}"),
                ],
                formatters=lonlat_formatters(),
            )
        )
    return r, src


def plot_in_utm(maps: fastsl2p.Maps, variable: str, layer: str = "estimate", **kw):
    """A plain (no basemap) figure of a variable on its own UTM grid, no resampling."""
    g = maps.grid
    l, b, r_, t = g.bounds
    p = figure(title=f"{variable} {layer}", x_range=(l, r_), y_range=(b, t), match_aspect=True, sizing_mode="stretch_both", **kw)
    a = getattr(maps[variable], layer)
    mapper = colour_mapper(variable, uncertainty=layer == "uncertainty")
    p.image(image=[np.ascontiguousarray(a[::-1])], x=l, y=b, dw=r_ - l, dh=t - b, color_mapper=mapper)
    p.add_layout(colour_bar(mapper, maps[variable].units), "right")
    p.xaxis.axis_label, p.yaxis.axis_label = f"easting ({g.crs}) [m]", "northing [m]"
    return p
