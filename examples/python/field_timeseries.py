"""LAI / fCOVER / CCC time series of one field.

    # straight from the free AWS archive: nothing to download first
    python field_timeseries.py --bbox 23.70,38.05,23.72,38.06 --dates 2024-03-01/2024-09-30 --cloud 40 --html field.html

    # or from products you downloaded
    python field_timeseries.py --bbox 18.50,54.30,18.53,54.32 products/*.zip --html field.html

For every scene only the field's area is read (from the cloud: only those bytes are downloaded),
clouds are masked, and the mean and spread over the valid pixels are kept. Dates where most of
the field is masked are skipped.
"""

import argparse
import csv

import numpy as np

import fastsl2p

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("products", nargs="*", help="downloaded products (.zip / .SAFE); or use --dates")
ap.add_argument("--bbox", required=True, help="W,S,E,N in degrees")
ap.add_argument("--dates", help="search the AWS archive, e.g. 2024-03-01/2024-09-30")
ap.add_argument("--cloud", type=float, default=60, help="with --dates: skip scenes with more cloud (whole tile, %%)")
ap.add_argument("--vars", default="LAI,fCOVER,CCC")
ap.add_argument("--res", type=int, default=20, choices=[10, 20])
ap.add_argument("--min-valid", type=float, default=0.5, help="skip dates with less than this valid fraction")
ap.add_argument("--csv", default="field_timeseries.csv")
ap.add_argument("--html", help="also write a Bokeh plot")
a = ap.parse_args()
bbox = tuple(float(v) for v in a.bbox.split(","))
names = a.vars.split(",")

if a.dates:
    scenes = fastsl2p.search(bbox, a.dates, max_cloud=a.cloud)
    print(f"{len(scenes)} scenes in the archive")
    sources = scenes + a.products
elif a.products:
    sources = a.products
else:
    ap.error("give products, or --dates to search the AWS archive")

rows = []
for prod in sources:
    try:
        m = fastsl2p.run(prod, names, resolution=a.res, bbox=bbox, mask_clouds=True)
    except fastsl2p.Fastsl2pError as e:  # e.g. the field is not in this tile
        print(f"skip {prod}: {e}")
        continue
    frac = float(m.valid.mean())
    date = (m.info.sensing_time or "")[:10]
    if frac < a.min_valid:
        print(f"skip {date}: only {100 * frac:.0f}% of the field valid")
        continue
    row = {"date": date, "product": m.info.name, "valid_fraction": round(frac, 3)}
    for v, s in m.stats().items():
        row[f"{v}_mean"], row[f"{v}_std"] = s["mean"], s["std"]
    rows.append(row)
    print(f"{date}  " + "  ".join(f"{v} {row[f'{v}_mean']:.3f}±{row[f'{v}_std']:.3f}" for v in names) + f"  ({100 * frac:.0f}% valid)")

rows.sort(key=lambda r: r["date"])
if rows:
    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", a.csv)

if a.html and rows:
    from bokeh.io import output_file, save
    from bokeh.layouts import column
    from bokeh.models import ColumnDataSource, Whisker
    from bokeh.plotting import figure

    dates = np.array([np.datetime64(r["date"]) for r in rows])
    figs = []
    for v in names:
        mean = np.array([r[f"{v}_mean"] for r in rows])
        std = np.array([r[f"{v}_std"] for r in rows])
        src = ColumnDataSource(dict(date=dates, mean=mean, lo=mean - std, hi=mean + std))
        linked = {"x_range": figs[0].x_range} if figs else {}
        f = figure(x_axis_type="datetime", height=260, sizing_mode="stretch_width", title=f"{v} [{fastsl2p.VARIABLES[v].units}] of the field {a.bbox}",
                   tools="pan,wheel_zoom,box_zoom,reset,save,hover", tooltips=[("date", "@date{%F}"), (v, "@mean{0.000}")], **linked)
        f.hover.formatters = {"@date": "datetime"}
        f.line("date", "mean", source=src, line_width=2, color="#238443")
        f.scatter("date", "mean", source=src, size=7, color="#238443")
        f.add_layout(Whisker(source=src, base="date", lower="lo", upper="hi", line_color="#238443"))
        figs.append(f)
    output_file(a.html, title="field time series")
    save(column(figs, sizing_mode="stretch_width"))
    print("wrote", a.html)
