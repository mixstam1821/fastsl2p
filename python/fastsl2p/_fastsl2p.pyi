# Type stubs of the compiled module (src/python.rs). Use the functions of the `fastsl2p` package
# instead; they wrap these with keyword arguments and result classes.
from typing import Any, Optional, Sequence

import numpy as np

__version__: str
VARIABLES: list[dict[str, Any]]
BANDS_20M: list[str]
BANDS_10M: list[str]
DEFAULT_SCL_MASK: list[int]
INPUT_FLAG_DESCRIPTION: str
DEFAULT_STAC_API: str
DEFAULT_STAC_COLLECTION: str

class Fastsl2pError(Exception): ...

def cli_main(argv: list[str]) -> int: ...
def info(product: Optional[str] = None, stac_item: Optional[str] = None, api: Optional[str] = None, collection: Optional[str] = None) -> dict[str, Any]: ...
def search(
    bbox: tuple[float, float, float, float],
    dates: str,
    max_cloud: Optional[float] = None,
    limit: int = 500,
    best_per_day: bool = True,
    api: Optional[str] = None,
    collection: Optional[str] = None,
) -> list[dict[str, Any]]: ...
def parse_item(json: str, href: Optional[str] = None) -> dict[str, Any]: ...
def run(
    product: Optional[str] = None,
    resolution: int = 20,
    variables: Optional[list[str]] = None,
    bbox: Optional[tuple[float, float, float, float]] = None,
    window: Optional[tuple[int, int, int, int]] = None,
    offset: Optional[float] = None,
    mask_nodata: bool = True,
    mask_clouds: bool = False,
    scl_classes: Optional[list[int]] = None,
    float64: bool = False,
    return_scl: bool = False,
    threads: Optional[int] = None,
    stac_item: Optional[str] = None,
    api: Optional[str] = None,
    collection: Optional[str] = None,
) -> dict[str, Any]: ...
def run_to_files(
    product: Optional[str] = None,
    out_dir: str = ".",
    resolution: int = 20,
    variables: Optional[list[str]] = None,
    bbox: Optional[tuple[float, float, float, float]] = None,
    window: Optional[tuple[int, int, int, int]] = None,
    offset: Optional[float] = None,
    mask_nodata: bool = True,
    mask_clouds: bool = False,
    scl_classes: Optional[list[int]] = None,
    png: bool = False,
    float64: bool = False,
    threads: Optional[int] = None,
    quiet: bool = True,
    stac_item: Optional[str] = None,
    api: Optional[str] = None,
    collection: Optional[str] = None,
) -> list[str]: ...
def compute(
    bands: list[np.ndarray],
    angles: np.ndarray,
    resolution: int = 20,
    variables: Optional[list[str]] = None,
    offsets: Optional[list[float]] = None,
    scale: float = 0.0001,
    mask_nodata: bool = False,
    mask: Optional[np.ndarray] = None,
    placement: Optional[tuple[int, int, int, int]] = None,
    float64: bool = False,
    threads: Optional[int] = None,
) -> dict[str, Any]: ...
def write_geotiff(
    path: str,
    bands: Sequence[np.ndarray],
    georef: dict[str, Any],
    descriptions: Optional[list[str]] = None,
    nodata: Optional[str] = None,
    metadata: Optional[list[tuple[str, str]]] = None,
) -> None: ...
def utm_to_lonlat(epsg: int, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...
def lonlat_to_utm(epsg: int, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...
def colourize(variable: str, estimate: np.ndarray) -> np.ndarray: ...
def write_png(path: str, rgba: np.ndarray, text: Optional[list[tuple[str, str]]] = None) -> None: ...
