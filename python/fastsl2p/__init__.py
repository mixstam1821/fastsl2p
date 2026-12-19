"""fastsl2p — vegetation maps from Sentinel-2 L2A with SL2P, fast.

Leaf area index (LAI), fAPAR, fractional vegetation cover (fCOVER), canopy chlorophyll (CCC) and
water content (CWC) and black-sky albedo, each with a per-pixel uncertainty and quality flags.
Same results as the Canada Centre for Remote Sensing's SL2P-PYTHON, computed in Rust.

Quick start::

    import fastsl2p

    maps = fastsl2p.run("S2B_MSIL2A_20230823T095559_N0509_R122_T34UCF_20230823T124759.zip",
                        variables=["LAI", "fCOVER"], mask_clouds=True)
    lai = maps["LAI"].estimate          # numpy float32 (height, width), NaN = no value
    sd = maps["LAI"].uncertainty
    ok = maps.valid                     # True where the inputs are inside the SL2P training domain
    maps.grid.crs                       # "EPSG:32634"
    x, y = maps.grid.x(), maps.grid.y() # UTM pixel-centre coordinates
    maps.save("out", png=True)          # GeoTIFFs (+ colour PNGs), like the command line

    # only a field / an area (only that part of the tile is decoded: fast)
    field = fastsl2p.run("PRODUCT.zip", bbox=(18.50, 54.30, 18.60, 54.36), mask_clouds=True)

    # no download at all: search the free AWS archive and stream just the area
    bbox = (23.70, 38.05, 23.75, 38.08)
    for scene in fastsl2p.search(bbox, "2024-04-01/2024-06-30", max_cloud=20):
        m = fastsl2p.run(scene, "LAI", bbox=bbox, mask_clouds=True)
        print(scene.date, m.stats()["LAI"]["mean"])

See docs/PYTHON.md for the full guide.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np

from . import _fastsl2p
from ._fastsl2p import BANDS_10M, BANDS_20M, DEFAULT_SCL_MASK, Fastsl2pError, __version__

__all__ = [
    "BANDS_10M",
    "BANDS_20M",
    "DEFAULT_SCL_MASK",
    "DEFAULT_STAC_API",
    "DEFAULT_STAC_COLLECTION",
    "Fastsl2pError",
    "Grid",
    "Maps",
    "ProductInfo",
    "Scene",
    "SCL_CLASSES",
    "VARIABLES",
    "VariableInfo",
    "VariableMap",
    "__version__",
    "colourize",
    "compute",
    "info",
    "lonlat_to_utm",
    "main",
    "run",
    "run_to_files",
    "search",
    "utm_to_lonlat",
]

PathLike = Union[str, "os.PathLike[str]"]

#: The STAC catalogue used by :func:`search` and for scene ids (Element 84 Earth Search on AWS).
DEFAULT_STAC_API: str = _fastsl2p.DEFAULT_STAC_API
DEFAULT_STAC_COLLECTION: str = _fastsl2p.DEFAULT_STAC_COLLECTION

#: Sentinel-2 L2A scene classification (SCL) classes.
SCL_CLASSES = {
    0: "no data",
    1: "saturated or defective",
    2: "dark area pixels",
    3: "cloud shadows",
    4: "vegetation",
    5: "not vegetated",
    6: "water",
    7: "unclassified",
    8: "cloud medium probability",
    9: "cloud high probability",
    10: "thin cirrus",
    11: "snow or ice",
}


# ---------------------------------------------------------------------------
# Scenes of the cloud archive
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Scene:
    """A Sentinel-2 L2A scene of a STAC catalogue (from :func:`search`); pass it to :func:`run`,
    :func:`run_to_files` or :func:`info` to stream only what is needed."""

    id: str
    """e.g. ``S2B_T34UCF_20230823T095559_L2A``."""
    datetime: str
    tile: Optional[str]
    platform: Optional[str]
    cloud_cover: Optional[float]
    """Cloud cover of the whole tile, percent."""
    coverage: Optional[float]
    """Fraction (0..1) of the search box inside the scene's footprint."""
    processing_baseline: Optional[str]
    href: Optional[str]
    """URL of the STAC item."""
    json: str = field(repr=False, compare=False)
    """The STAC item as JSON text."""

    @property
    def date(self) -> str:
        return self.datetime[:10]

    @property
    def item(self) -> dict:
        """The STAC item as a dict."""
        import json as _json

        return _json.loads(self.json)

    @classmethod
    def _from_dict(cls, d: Mapping[str, Any]) -> "Scene":
        return cls(d["id"], d["datetime"], d.get("tile"), d.get("platform"), d.get("cloud_cover"), d.get("coverage"), d.get("processing_baseline"), d.get("href"), d["json"])

    @classmethod
    def from_json(cls, text: str, href: Optional[str] = None) -> "Scene":
        """A scene from STAC item JSON (e.g. one you saved, or from another STAC client)."""
        return cls._from_dict(_fastsl2p.parse_item(text, href))


def search(
    bbox: Sequence[float],
    dates: str,
    *,
    max_cloud: Optional[float] = None,
    best_per_day: bool = True,
    limit: int = 500,
    api: Optional[str] = None,
    collection: Optional[str] = None,
) -> list[Scene]:
    """Finds Sentinel-2 L2A scenes over a lon/lat box in the free AWS archive (Earth Search).

    Args:
        bbox: (lon_min, lat_min, lon_max, lat_max) in degrees.
        dates: ``"2024-05-01/2024-09-30"``, a single day ``"2024-06-15"``, or ``"2024-05-01/.."``.
        max_cloud: only scenes with at most this cloud cover (percent, whole tile).
        best_per_day: neighbouring tiles overlap; keep for every day only the scene covering the box
            best (default). False returns every tile.
        limit: at most this many scenes.
        api, collection: another STAC API / collection (defaults: :data:`DEFAULT_STAC_API`,
            :data:`DEFAULT_STAC_COLLECTION`).

    Returns scenes sorted by date. No account or key is needed.
    """
    res = _fastsl2p.search(tuple(float(v) for v in bbox), dates, max_cloud=max_cloud, limit=limit, best_per_day=best_per_day, api=api, collection=collection)
    return [Scene._from_dict(d) for d in res]


ProductLike = Union[PathLike, Scene]


def _product_args(product: ProductLike) -> dict:
    """Arguments for the native functions: a Scene goes as its JSON, anything else as text."""
    if isinstance(product, Scene):
        return {"stac_item": product.json}
    if isinstance(product, Mapping):  # a STAC item dict
        import json as _json

        return {"stac_item": _json.dumps(product)}
    return {"product": os.fspath(product)}


# ---------------------------------------------------------------------------
# Descriptions
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VariableInfo:
    """One SL2P variable."""

    name: str
    long_name: str
    units: str
    """``m2/m2`` (LAI), ``ug/cm2`` (CCC), ``g/cm2`` (CWC), ``-`` for fractions."""
    valid_range: tuple[float, float]
    """Estimates outside this range are flagged in the output flag."""
    display_range: tuple[float, float]
    """Range of the colour scale of the quicklooks."""
    colours: tuple[tuple[int, int, int], ...]
    """Anchor colours of the quicklook colour scale, low to high."""

    def palette(self, n: int = 256) -> list[str]:
        """The quicklook colour scale as ``n`` hex colours (e.g. for Bokeh's ``LinearColorMapper``)."""
        anchors = np.array(self.colours, dtype=float)
        t = np.linspace(0, len(anchors) - 1, n)
        k = np.minimum(np.floor(t).astype(int), len(anchors) - 2)
        f = (t - k)[:, None]
        rgb = np.round(anchors[k] * (1 - f) + anchors[k + 1] * f).astype(int)
        return ["#%02x%02x%02x" % tuple(c) for c in rgb]


#: The six variables, by name: LAI, fAPAR, fCOVER, CCC, CWC, Albedo.
VARIABLES: dict[str, VariableInfo] = {
    d["name"]: VariableInfo(
        d["name"], d["long_name"], d["units"], tuple(d["valid_range"]), tuple(d["display_range"]), tuple(tuple(c) for c in d["colours"])
    )
    for d in _fastsl2p.VARIABLES
}


def _variable_names(variables: Union[None, str, Sequence[str]]) -> Optional[list[str]]:
    if variables is None:
        return None
    if isinstance(variables, str):
        if variables.lower() == "all":
            return None
        variables = [v.strip() for v in variables.split(",")]
    return list(variables)


@dataclass(frozen=True)
class ProductInfo:
    """Information about a Sentinel-2 L2A product (from its metadata)."""

    name: str
    tile: Optional[str]
    spacecraft: Optional[str]
    sensing_time: Optional[str]
    cloud_cover: Optional[float]
    """Cloud cover of the tile, percent."""
    stem: str
    """Stem of the band file names, e.g. ``T34UCF_20230823T095559``."""
    processing_baseline: Optional[str] = None
    quantification: Optional[float] = None
    boa_offsets: Optional[tuple[float, ...]] = None
    """BOA_ADD_OFFSET of the 13 bands (B01..B12 incl. B8A); None when the product has none."""
    grids: Mapping[int, "Grid"] = field(default_factory=dict, compare=False)
    """Full tile grids by resolution in metres (10, 20, 60); only from :func:`info`."""
    angles: Optional[np.ndarray] = field(default=None, compare=False, repr=False)
    """(4, 23, 23) sun zenith, sun azimuth, view zenith, view azimuth grids (degrees, NaN = none)."""
    text: str = field(default="", compare=False, repr=False)

    def __str__(self) -> str:
        return self.text or repr(self)


def _product_info(d: Mapping[str, Any]) -> ProductInfo:
    offs = d.get("boa_offsets")
    return ProductInfo(
        name=d["name"],
        tile=d.get("tile"),
        spacecraft=d.get("spacecraft"),
        sensing_time=d.get("sensing_time"),
        cloud_cover=d.get("cloud_cover"),
        stem=d["stem"],
        processing_baseline=d.get("processing_baseline"),
        quantification=d.get("quantification"),
        boa_offsets=tuple(offs) if offs is not None else None,
        grids={int(k): Grid._from_dict(g) for k, g in d.get("grids", {}).items()},
        angles=d.get("angles"),
        text=d.get("text", ""),
    )


@dataclass(frozen=True)
class Grid:
    """A north-up projected grid (the tile's UTM zone)."""

    epsg: int
    ulx: float
    """Map x of the upper-left corner of the upper-left pixel (metres)."""
    uly: float
    xdim: float
    """Pixel width (metres)."""
    ydim: float
    """Pixel height (metres, negative: north-up)."""
    width: int
    height: int

    @classmethod
    def _from_dict(cls, d: Mapping[str, Any]) -> "Grid":
        return cls(int(d["epsg"]), float(d["ulx"]), float(d["uly"]), float(d["xdim"]), float(d["ydim"]), int(d["width"]), int(d["height"]))

    def _to_dict(self) -> dict[str, Any]:
        return dict(epsg=self.epsg, ulx=self.ulx, uly=self.uly, xdim=self.xdim, ydim=self.ydim, width=self.width, height=self.height)

    @property
    def crs(self) -> str:
        return f"EPSG:{self.epsg}"

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)

    @property
    def transform(self) -> tuple[float, float, float, float, float, float]:
        """Affine coefficients in rasterio / ``affine.Affine`` order: (a, b, c, d, e, f)."""
        return (self.xdim, 0.0, self.ulx, 0.0, self.ydim, self.uly)

    @property
    def geotransform(self) -> tuple[float, float, float, float, float, float]:
        """GDAL GeoTransform order: (ulx, xdim, 0, uly, 0, ydim)."""
        return (self.ulx, self.xdim, 0.0, self.uly, 0.0, self.ydim)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """(left, bottom, right, top) in metres."""
        return (self.ulx, self.uly + self.ydim * self.height, self.ulx + self.xdim * self.width, self.uly)

    def x(self) -> np.ndarray:
        """Map x of the pixel centres (width,)."""
        return self.ulx + (np.arange(self.width) + 0.5) * self.xdim

    def y(self) -> np.ndarray:
        """Map y of the pixel centres (height,), north to south."""
        return self.uly + (np.arange(self.height) + 0.5) * self.ydim

    def lonlat(self) -> tuple[np.ndarray, np.ndarray]:
        """Longitude and latitude (degrees) of every pixel centre, each (height, width)."""
        xx, yy = np.meshgrid(self.x(), self.y())
        return utm_to_lonlat(self.epsg, xx, yy)

    def lonlat_bounds(self) -> tuple[float, float, float, float]:
        """Approximate (lon_min, lat_min, lon_max, lat_max) of the grid (edges sampled)."""
        l, b, r, t = self.bounds
        s = np.linspace(0, 1, 33)
        xs = np.concatenate([l + s * (r - l), l + s * (r - l), np.full(33, l), np.full(33, r)])
        ys = np.concatenate([np.full(33, b), np.full(33, t), b + s * (t - b), b + s * (t - b)])
        lon, lat = utm_to_lonlat(self.epsg, xs, ys)
        return (float(lon.min()), float(lat.min()), float(lon.max()), float(lat.max()))


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
@dataclass(eq=False)
class VariableMap:
    """Estimate, uncertainty and output flag of one variable."""

    name: str
    estimate: np.ndarray
    """float32 (or float64) (height, width); NaN where masked."""
    uncertainty: np.ndarray
    output_flag: np.ndarray
    """uint8: 1 where the estimate is outside the valid range."""

    @property
    def info(self) -> VariableInfo:
        return VARIABLES[self.name]

    @property
    def units(self) -> str:
        return self.info.units

    def quicklook(self) -> np.ndarray:
        """(height, width, 4) uint8 RGBA colour image of the estimate (transparent where NaN)."""
        return colourize(self.name, self.estimate)

    def __repr__(self) -> str:
        e = self.estimate
        with np.errstate(all="ignore"):
            good = e[np.isfinite(e)]
        s = f"mean {good.mean():.3g}, range {good.min():.3g}..{good.max():.3g}" if good.size else "no values"
        return f"<VariableMap {self.name} {e.shape[1]}x{e.shape[0]} {e.dtype}: {s} {self.units}>"


class Maps(Mapping[str, VariableMap]):
    """Result of :func:`run` / :func:`compute`: a mapping variable name -> :class:`VariableMap`."""

    def __init__(self, d: Mapping[str, Any]):
        self._vars = {v["name"]: VariableMap(v["name"], v["estimate"], v["uncertainty"], v["output_flag"]) for v in d["variables"]}
        self.input_flag: np.ndarray = d["input_flag"]
        """uint8: 0 valid, 1 reflectances outside the SL2P training domain (use with care), 2 masked."""
        self.grid: Optional[Grid] = Grid._from_dict(d["georef"]) if "georef" in d else None
        """Georeferencing of the maps (None for :func:`compute` without ``grid``)."""
        self.tile: Optional[Grid] = Grid._from_dict(d["tile"]) if "tile" in d else None
        """The full tile grid at this resolution (the maps may be a window of it)."""
        self.window: Optional[tuple[int, int, int, int]] = tuple(d["window"]) if "window" in d else None
        """(col0, row0, col1, row1) of the maps in the tile."""
        self.info: Optional[ProductInfo] = _product_info(d["info"]) if "info" in d else None
        self.offset: Optional[str] = d.get("offset")
        """The BOA offset that was used and where it came from."""
        self.resolution: int = int(d.get("resolution", 20))
        self.scl: Optional[np.ndarray] = d.get("scl")
        """Scene classification on the same grid (only with ``return_scl=True``)."""
        self._stem: str = d.get("stem", "sl2p")

    # Mapping protocol
    def __getitem__(self, name: str) -> VariableMap:
        for k in self._vars:
            if k.lower() == name.lower():
                return self._vars[k]
        raise KeyError(f"{name!r} not computed (have: {', '.join(self._vars)})")

    def __iter__(self) -> Iterator[str]:
        return iter(self._vars)

    def __len__(self) -> int:
        return len(self._vars)

    @property
    def shape(self) -> tuple[int, int]:
        return self.input_flag.shape  # type: ignore[return-value]

    @property
    def valid(self) -> np.ndarray:
        """bool (height, width): computed and inside the SL2P training domain (input flag 0)."""
        return self.input_flag == 0

    @property
    def masked(self) -> np.ndarray:
        """bool (height, width): masked pixels (no data / clouds; input flag 2)."""
        return self.input_flag == 2

    def stats(self) -> dict[str, dict[str, float]]:
        """Mean, median, std, min, max and valid-pixel count of every variable over valid pixels."""
        out = {}
        ok = self.valid
        for k, v in self._vars.items():
            e = v.estimate[ok & np.isfinite(v.estimate)]
            out[k] = (
                dict(mean=float(e.mean()), median=float(np.median(e)), std=float(e.std()), min=float(e.min()), max=float(e.max()), count=int(e.size))
                if e.size
                else dict(mean=np.nan, median=np.nan, std=np.nan, min=np.nan, max=np.nan, count=0)
            )
        return out

    def save(self, out_dir: PathLike = ".", png: bool = False, prefix: Optional[str] = None) -> list[Path]:
        """Writes the GeoTIFFs (and PNG quicklooks) exactly like the command line does."""
        if self.grid is None:
            raise Fastsl2pError("these maps have no georeferencing (compute(..., grid=...) adds it)")
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        stem = prefix or self._stem
        g = self.grid._to_dict()
        md = [("SL2P_RESOLUTION", f"{self.resolution}m"), ("SOFTWARE", f"fastsl2p {__version__}")]
        if self.info:
            md.append(("SL2P_PRODUCT", self.info.name))
        if self.offset:
            md.append(("SL2P_BOA_OFFSET", self.offset))
        paths = []
        for k, v in self._vars.items():
            p = out / f"{stem}_{k}.tif"
            e, u = np.ascontiguousarray(v.estimate), np.ascontiguousarray(v.uncertainty)
            _fastsl2p.write_geotiff(
                str(p), [e, u.astype(e.dtype)], g, [f"{k} estimate ({v.units})", f"{k} uncertainty ({v.units})"], "nan", md + [("SL2P_VARIABLE", k)]
            )
            paths.append(p)
            if png:
                q = out / f"{stem}_{k}.png"
                lo, hi = v.info.display_range
                _fastsl2p.write_png(
                    str(q), v.quicklook(), [("Title", f"{stem} {k}"), ("Colour scale", f"{lo:g} to {hi:g} {v.units}"), ("Software", f"fastsl2p {__version__}")]
                )
                paths.append(q)
        bands = [np.ascontiguousarray(self.input_flag)] + [np.ascontiguousarray(v.output_flag) for v in self._vars.values()]
        names = [_fastsl2p.INPUT_FLAG_DESCRIPTION] + [
            f"{k} output flag (1 = estimate outside {VARIABLES[k].valid_range[0]:g}..{VARIABLES[k].valid_range[1]:g})" for k in self._vars
        ]
        p = out / f"{stem}_flags.tif"
        _fastsl2p.write_geotiff(str(p), bands, g, names, None, md + [("SL2P_VARIABLE", "flags")])
        paths.append(p)
        return paths

    def to_xarray(self):
        """An ``xarray.Dataset``: per variable ``<VAR>`` and ``<VAR>_uncertainty``, plus ``input_flag``,
        on UTM ``x`` / ``y`` coordinates (needs xarray)."""
        import xarray as xr

        coords = {}
        if self.grid is not None:
            coords = {"y": ("y", self.grid.y(), {"units": "m", "standard_name": "projection_y_coordinate"}), "x": ("x", self.grid.x(), {"units": "m", "standard_name": "projection_x_coordinate"})}
        data = {}
        for k, v in self._vars.items():
            a = {"long_name": v.info.long_name, "units": v.units, "valid_range": list(v.info.valid_range)}
            data[k] = (("y", "x"), v.estimate, a)
            data[f"{k}_uncertainty"] = (("y", "x"), v.uncertainty, {"long_name": f"{v.info.long_name} uncertainty", "units": v.units})
            data[f"{k}_output_flag"] = (("y", "x"), v.output_flag, {"long_name": f"{k} outside its valid range"})
        data["input_flag"] = (("y", "x"), self.input_flag, {"long_name": _fastsl2p.INPUT_FLAG_DESCRIPTION})
        attrs = {"source": f"fastsl2p {__version__} (SL2P)"}
        if self.grid is not None:
            attrs.update(crs=self.grid.crs, transform=list(self.grid.transform))
        if self.info is not None:
            attrs.update(product=self.info.name, sensing_time=self.info.sensing_time or "")
        return xr.Dataset(data, coords=coords, attrs=attrs)

    def __repr__(self) -> str:
        h, w = self.shape
        where = f" of {self.info.name}" if self.info else ""
        pct = 100.0 * float(np.mean(self.input_flag == 1)) if self.input_flag.size else 0.0
        msk = 100.0 * float(np.mean(self.input_flag == 2)) if self.input_flag.size else 0.0
        return f"<Maps {', '.join(self._vars)} {w}x{h} at {self.resolution} m{where}; {pct:.1f}% outside training domain, {msk:.1f}% masked>"


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------
def info(product: ProductLike, *, api: Optional[str] = None, collection: Optional[str] = None) -> ProductInfo:
    """Information about a product (``.zip``, ``.SAFE`` folder, :class:`Scene`, scene id or STAC item
    URL); ``print()`` it for a summary."""
    return _product_info(_fastsl2p.info(**_product_args(product), api=api, collection=collection))


def run(
    product: ProductLike,
    variables: Union[None, str, Sequence[str]] = None,
    *,
    resolution: int = 20,
    bbox: Optional[Sequence[float]] = None,
    window: Optional[Sequence[int]] = None,
    mask_clouds: bool = False,
    scl_classes: Optional[Sequence[int]] = None,
    mask_nodata: bool = True,
    offset: Optional[float] = None,
    dtype: Union[str, type] = "float32",
    return_scl: bool = False,
    threads: Optional[int] = None,
    api: Optional[str] = None,
    collection: Optional[str] = None,
) -> Maps:
    """Computes SL2P vegetation maps of a Sentinel-2 L2A product, in memory.

    Args:
        product: the product ``.zip`` as downloaded, the unpacked ``.SAFE`` folder, or a scene of the
            free AWS archive, streamed (only the needed part is downloaded): a :class:`Scene` from
            :func:`search`, its id (``"S2B_T34UCF_20230823T095559_L2A"``), or its STAC item URL.
        variables: names (``"LAI"``, ``"fAPAR"``, ``"fCOVER"``, ``"CCC"``, ``"CWC"``, ``"Albedo"``),
            a comma-separated string, or None / ``"all"`` for all six.
        resolution: 20 (8 bands, recommended) or 10 (the four 10 m bands).
        bbox: (lon_min, lat_min, lon_max, lat_max) in degrees: only this area (only that part of
            the bands is decoded, so small areas are fast).
        window: (col0, row0, col1, row1): only this pixel window of the tile.
        mask_clouds: mask clouds, cloud shadows, cirrus, snow and saturated pixels (SCL classes
            :data:`DEFAULT_SCL_MASK`).
        scl_classes: mask these SCL classes instead (see :data:`SCL_CLASSES`).
        mask_nodata: mask pixels without data (all bands 0). ``False`` computes them, as SL2P-PYTHON.
        offset: BOA offset for every band instead of the product's metadata (-1000 / 0).
        dtype: ``"float32"`` (default) or ``"float64"`` for the estimates and uncertainties.
        return_scl: also return the scene classification on the same grid (``maps.scl``).
        threads: number of threads (default: all cores).
        api, collection: STAC API / collection used to look up a scene id.
    """
    f64 = np.dtype(dtype) == np.float64
    if not f64 and np.dtype(dtype) != np.float32:
        raise Fastsl2pError(f"dtype {dtype!r}: use float32 or float64")
    d = _fastsl2p.run(
        **_product_args(product),
        api=api,
        collection=collection,
        resolution=resolution,
        variables=_variable_names(variables),
        bbox=tuple(float(v) for v in bbox) if bbox is not None else None,
        window=tuple(int(v) for v in window) if window is not None else None,
        offset=offset,
        mask_nodata=mask_nodata,
        mask_clouds=mask_clouds,
        scl_classes=list(scl_classes) if scl_classes is not None else None,
        float64=f64,
        return_scl=return_scl,
        threads=threads,
    )
    return Maps(d)


def run_to_files(
    product: ProductLike,
    out_dir: PathLike = ".",
    variables: Union[None, str, Sequence[str]] = None,
    *,
    resolution: int = 20,
    bbox: Optional[Sequence[float]] = None,
    window: Optional[Sequence[int]] = None,
    mask_clouds: bool = False,
    scl_classes: Optional[Sequence[int]] = None,
    mask_nodata: bool = True,
    offset: Optional[float] = None,
    png: bool = False,
    dtype: Union[str, type] = "float32",
    threads: Optional[int] = None,
    quiet: bool = True,
    api: Optional[str] = None,
    collection: Optional[str] = None,
) -> list[Path]:
    """Like :func:`run`, but writes the GeoTIFFs (and PNGs) like the command line, one variable at
    a time (lowest memory). Returns the written paths."""
    paths = _fastsl2p.run_to_files(
        **_product_args(product),
        out_dir=os.fspath(out_dir),
        api=api,
        collection=collection,
        resolution=resolution,
        variables=_variable_names(variables),
        bbox=tuple(float(v) for v in bbox) if bbox is not None else None,
        window=tuple(int(v) for v in window) if window is not None else None,
        offset=offset,
        mask_nodata=mask_nodata,
        mask_clouds=mask_clouds,
        scl_classes=list(scl_classes) if scl_classes is not None else None,
        png=png,
        float64=np.dtype(dtype) == np.float64,
        threads=threads,
        quiet=quiet,
    )
    return [Path(p) for p in paths]


def compute(
    bands: Union[Sequence[np.ndarray], Mapping[str, np.ndarray], np.ndarray],
    angles: np.ndarray,
    variables: Union[None, str, Sequence[str]] = None,
    *,
    resolution: int = 20,
    offset: Union[None, float, Sequence[float]] = -1000.0,
    scale: float = 0.0001,
    mask: Optional[np.ndarray] = None,
    mask_nodata: bool = False,
    grid: Optional[Grid] = None,
    tile: Optional[tuple[int, int, int, int]] = None,
    dtype: Union[str, type] = "float32",
    threads: Optional[int] = None,
) -> Maps:
    """SL2P on your own arrays (e.g. read with rasterio or from another source).

    Args:
        bands: L2A digital numbers (uint16): a dict ``{"B03": array, ...}``, a list in the order of
            :data:`BANDS_20M` / :data:`BANDS_10M`, or a (bands, height, width) array.
        angles: (4, 23, 23) grids as in MTD_TL.xml (resized like SL2P-PYTHON), or (4, 22, 22)
            already resized; order sun zenith, sun azimuth, view zenith (B8), view azimuth (B8).
        offset: BOA offset, one value or one per band (default -1000, processing baseline >= 04.00).
        scale: reflectance = (DN + offset) * scale.
        mask: optional (height, width) array; pixels where it is non-zero/True are masked.
        grid: georeferencing of the arrays (enables ``maps.save()``).
        tile: (tile_width, tile_height, col0, row0) when the arrays are a window of a tile, so the
            angles are interpolated over the whole tile (same values as computing the full tile).
    """
    names = BANDS_20M if resolution == 20 else BANDS_10M
    if isinstance(bands, Mapping):
        missing = [b for b in names if b not in bands]
        if missing:
            raise Fastsl2pError(f"missing bands: {', '.join(missing)} (need {', '.join(names)})")
        bl = [bands[b] for b in names]
    else:
        bl = list(bands)
    bl = [np.ascontiguousarray(b, dtype=np.uint16) for b in bl]
    offs = None if offset is None else ([float(offset)] * len(names) if np.isscalar(offset) else [float(o) for o in offset])  # type: ignore[arg-type]
    d = _fastsl2p.compute(
        bl,
        np.ascontiguousarray(angles, dtype=np.float64),
        resolution=resolution,
        variables=_variable_names(variables),
        offsets=offs,
        scale=scale,
        mask_nodata=mask_nodata,
        mask=None if mask is None else np.ascontiguousarray(mask).astype(np.uint8),
        placement=tuple(tile) if tile is not None else None,
        float64=np.dtype(dtype) == np.float64,
        threads=threads,
    )
    d = dict(d)
    d["resolution"] = resolution
    if grid is not None:
        d["georef"] = grid._to_dict()
    return Maps(d)


def colourize(variable: str, estimate: np.ndarray) -> np.ndarray:
    """(height, width, 4) uint8 RGBA quicklook of an estimate with the variable's colour scale."""
    return _fastsl2p.colourize(variable, np.ascontiguousarray(estimate, dtype=np.float32))


def utm_to_lonlat(epsg: int, x: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
    """UTM (EPSG 326zz / 327zz) coordinates to longitude, latitude (degrees)."""
    xa, ya = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    return _fastsl2p.utm_to_lonlat(int(epsg), np.ascontiguousarray(xa), np.ascontiguousarray(ya))


def lonlat_to_utm(epsg: int, lon: Any, lat: Any) -> tuple[np.ndarray, np.ndarray]:
    """Longitude, latitude (degrees) to UTM (EPSG 326zz / 327zz) coordinates."""
    xa, ya = np.broadcast_arrays(np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64))
    return _fastsl2p.lonlat_to_utm(int(epsg), np.ascontiguousarray(xa), np.ascontiguousarray(ya))


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The ``fastsl2p`` command line (same as the Rust binary)."""
    code = _fastsl2p.cli_main(list(sys.argv[1:] if argv is None else argv))
    if argv is None:
        sys.exit(code)
    return code
