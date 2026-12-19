"""fastsl2p in a few lines: product in, vegetation maps and statistics out.

    python quickstart.py PRODUCT.zip
"""

import sys

import fastsl2p

product = sys.argv[1]

# What is in the product?
print(fastsl2p.info(product))
print()

# All six variables at 20 m, clouds masked
maps = fastsl2p.run(product, mask_clouds=True)
print(maps)
for name, s in maps.stats().items():
    print(f"  {name:7s} mean {s['mean']:8.3f}   median {s['median']:8.3f}   [{fastsl2p.VARIABLES[name].units}]  over {s['count']} valid pixels")

# The arrays: numpy, on the tile's UTM grid
lai = maps["LAI"].estimate          # float32 (height, width), NaN where masked
lai_sd = maps["LAI"].uncertainty    # 1-sigma uncertainty
trust = maps.valid                  # inputs inside the SL2P training domain
print(f"\nLAI array {lai.shape}, grid {maps.grid.crs}, pixel {maps.grid.xdim:g} m, bounds {maps.grid.bounds}")

# Write GeoTIFFs + colour quicklooks, exactly like the command line
for p in maps.save("quickstart_out", png=True):
    print("wrote", p)

# xarray, if installed
try:
    ds = maps.to_xarray()
    print(ds)
except ImportError:
    pass
