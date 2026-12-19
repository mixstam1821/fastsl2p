#!/usr/bin/env python3
"""Builds a STAC item + cloud-optimized GeoTIFFs from the test .SAFE product, in the layout of
Element 84's Earth Search (collection sentinel-2-c1-l2a), for the streaming tests.

    python tools/make_test_stac.py tests/data/safe/*.SAFE tests/data/stac

* Asset keys, raster:bands (scale 0.0001, offset -0.1, nodata 0) and properties as Earth Search.
* B02 B03 B04 B08 at 10 m (from R10m), the others and SCL at 20 m (from R20m), as Earth Search
  (which has no 20 m versions of the 10 m bands).
* Small tiles (128 px COGs, 32 px tiled GeoTIFFs) so windows cross tile edges; different
  compressions to test every decoder: deflate + predictor (most bands), LZW (B05), ZSTD (B06), none (B07).
* hrefs are relative to item.json (the tests rewrite them to a local web server too).

Needs GDAL (osgeo) with the COG driver.
"""
import glob
import json
import os
import shutil
import sys

from osgeo import gdal, osr

gdal.UseExceptions()
safe, out = sys.argv[1], sys.argv[2]
granule = glob.glob(os.path.join(safe, "GRANULE", "*"))[0]
img = os.path.join(granule, "IMG_DATA")
if os.path.exists(out):
    shutil.rmtree(out)
os.makedirs(os.path.join(out, "cogs"))

ASSETS = {  # key: (band file id, resolution, compression)
    "blue": ("B02", 10, "DEFLATE"), "green": ("B03", 10, "DEFLATE"), "red": ("B04", 10, "DEFLATE"), "nir": ("B08", 10, "DEFLATE"),
    "rededge1": ("B05", 20, "LZW"), "rededge2": ("B06", 20, "ZSTD"), "rededge3": ("B07", 20, "NONE"),
    "nir08": ("B8A", 20, "DEFLATE"), "swir16": ("B11", 20, "DEFLATE"), "swir22": ("B12", 20, "DEFLATE"), "scl": ("SCL", 20, "DEFLATE"),
}
assets = {}
for key, (band, res, comp) in ASSETS.items():
    src = glob.glob(os.path.join(img, f"R{res}m", f"*_{band}_{res}m.jp2"))[0]
    dst = os.path.join("cogs", f"{band}.tif")
    if comp in ("LZW", "ZSTD"):
        # plain tiled GeoTIFF with small tiles (the COG driver's minimum is 128): many tiles, edge tiles
        opts = [f"COMPRESS={comp}", "PREDICTOR=2", "TILED=YES", "BLOCKXSIZE=32", "BLOCKYSIZE=32"]
        gdal.Translate(os.path.join(out, dst), src, format="GTiff", creationOptions=opts, noData=0)
    else:
        opts = [f"COMPRESS={comp}", "BLOCKSIZE=128", "OVERVIEWS=NONE"] + (["PREDICTOR=YES"] if comp == "DEFLATE" else [])
        gdal.Translate(os.path.join(out, dst), src, format="COG", creationOptions=opts, noData=0)
    a = {"href": dst, "type": "image/tiff; application=geotiff; profile=cloud-optimized", "roles": ["data"]}
    if band == "SCL":
        a["raster:bands"] = [{"nodata": 0, "data_type": "uint8", "spatial_resolution": res}]
    else:
        a["raster:bands"] = [{"nodata": 0, "data_type": "uint16", "spatial_resolution": res, "scale": 0.0001, "offset": -0.1}]
        a["eo:bands"] = [{"name": band}]
    assets[key] = a
    # also a JPEG2000 variant, as Earth Search's older collection has: must be ignored
    if key == "red":
        assets["red-jp2"] = {"href": "does-not-exist.jp2", "type": "image/jp2", "roles": ["data"]}
shutil.copy(os.path.join(granule, "MTD_TL.xml"), os.path.join(out, "granule_metadata.xml"))
shutil.copy(os.path.join(safe, "MTD_MSIL2A.xml"), os.path.join(out, "product_metadata.xml"))
assets["granule_metadata"] = {"href": "granule_metadata.xml", "type": "application/xml", "roles": ["metadata"]}
assets["product_metadata"] = {"href": "product_metadata.xml", "type": "application/xml", "roles": ["metadata"]}

# footprint: tile corners in lon/lat
ds = gdal.Open(os.path.join(out, "cogs", "B8A.tif"))
gt = ds.GetGeoTransform()
w, h = ds.RasterXSize, ds.RasterYSize
s = osr.SpatialReference()
s.ImportFromEPSG(32634)
t = osr.SpatialReference()
t.ImportFromEPSG(4326)
t.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
ct = osr.CoordinateTransformation(s, t)
ring = [list(ct.TransformPoint(gt[0] + c * gt[1], gt[3] + r * gt[5])[:2]) for c, r in [(0, 0), (w, 0), (w, h), (0, h), (0, 0)]]
item = {
    "type": "Feature",
    "stac_version": "1.1.0",
    "id": "S2B_T34UCF_20230823T095559_L2A",
    "collection": "sentinel-2-c1-l2a",
    "bbox": [min(p[0] for p in ring), min(p[1] for p in ring), max(p[0] for p in ring), max(p[1] for p in ring)],
    "geometry": {"type": "Polygon", "coordinates": [ring]},
    "properties": {
        "datetime": "2023-08-23T10:05:35.271000Z",  # later than the id time, as in Earth Search
        "platform": "sentinel-2b",
        "constellation": "sentinel-2",
        "instruments": ["msi"],
        "eo:cloud_cover": 6.86,
        "proj:code": "EPSG:32634",
        "mgrs:utm_zone": 34,
        "mgrs:latitude_band": "U",
        "mgrs:grid_square": "CF",
        "s2:processing_baseline": "05.09",
        "s2:product_type": "S2MSI2A",
    },
    "links": [],
    "assets": assets,
}
with open(os.path.join(out, "item.json"), "w") as f:
    json.dump(item, f, indent=1)
print("wrote", out)
