//! The `fastsl2p` command line, as a library function so that the binary and the Python
//! package's `fastsl2p` command run the same code.

use std::path::PathBuf;

use crate::pipeline::{self, Input, Request, WriteOptions};
use crate::safe::{Window, DEFAULT_SCL_MASK};
use crate::stac;
use crate::{Resolution, Variable};

pub const USAGE: &str = "\
fastsl2p - vegetation maps (LAI, fAPAR, fCOVER, CCC, CWC, albedo) from Sentinel-2 L2A with SL2P

USAGE:
    fastsl2p <PRODUCT> [OPTIONS]                       compute maps
    fastsl2p info <PRODUCT>                            show product information
    fastsl2p search --bbox W,S,E,N --dates A/B [...]   find scenes in the free AWS archive
    fastsl2p search --bbox W,S,E,N --dates A/B --run [OPTIONS]   ... and compute them all

    PRODUCT   a Sentinel-2 L2A product: the .zip as downloaded, the unpacked .SAFE folder,
              or a scene of the free AWS archive (Earth Search), streamed - only the needed part
              is downloaded: its id (e.g. S2B_T34UCF_20230823T095559_L2A, from `search`), its
              STAC item URL, or a saved item .json

OPTIONS:
    -o, --out DIR          output folder (default: current folder)
    -v, --vars LIST        comma-separated LAI,fAPAR,fCOVER,CCC,CWC,Albedo or all (default: all)
    -r, --res 20|10        20 m: 8 bands (default, recommended); 10 m: the four 10 m bands only
    -b, --bbox W,S,E,N     only this lon/lat box (degrees); only that part of the tile is decoded
        --window C0,R0,C1,R1   only this pixel window of the tile (columns C0..C1, rows R0..R1)
    -c, --mask-clouds      mask clouds, cloud shadows, cirrus, snow, saturated pixels (from the SCL band)
        --scl LIST         mask these SCL classes instead (e.g. 3,8,9,10)
        --keep-nodata      compute no-data pixels too (all bands 0), as SL2P-PYTHON does
        --offset X         BOA offset for every band instead of the product metadata
                           (-1000 for processing baseline >= 04.00, 0 before)
        --png              also write a colour PNG quicklook per variable
        --float64          write estimates as float64 (default float32)
    -j, --threads N        worker threads (default: all cores)

SEARCH OPTIONS:
    -b, --bbox W,S,E,N     area (degrees), required
    -d, --dates A/B        dates, e.g. 2024-05-01/2024-09-30, or one day 2024-06-15
        --cloud N          only scenes with at most N% cloud cover (whole tile)
        --all-tiles        list every tile of each pass (default: the one covering the area best)
        --limit N          at most N scenes (default 500)
        --run              compute every scene found, for the --bbox area (other options as above)
        --api URL          STAC API (default https://earth-search.aws.element84.com/v1)
        --collection C     STAC collection (default sentinel-2-c1-l2a)
    -q, --quiet            no progress output
    -h, --help             this help
    -V, --version          version

OUTPUT (named after the product, e.g. T34UCF_20230823T095559_20m_LAI.tif):
    <stem>_<VAR>.tif     band 1 = estimate, band 2 = uncertainty (NaN = no value)
    <stem>_flags.tif     band 1 = input flag: 0 valid, 1 reflectances outside the SL2P training
                         domain (use with care), 2 masked; then per variable an output flag:
                         1 = estimate outside its valid range
    GeoTIFFs in the tile's UTM projection, deflate-compressed, with band names.

UNITS: LAI m2/m2, fAPAR and fCOVER 0-1, CCC ug/cm2, CWC g/cm2, Albedo 0-1

EXAMPLES:
    fastsl2p S2B_MSIL2A_20230823T095559_N0509_R122_T34UCF_20230823T124759.zip -o out --png
    fastsl2p PRODUCT.zip -v LAI,fCOVER -c --bbox 18.5,54.3,18.8,54.5 -o field
    fastsl2p search --bbox 23.70,38.05,23.75,38.08 --dates 2024-04-01/2024-06-30 --cloud 20
    fastsl2p SCENE_ID --bbox 23.70,38.05,23.75,38.08 -c --png -o field      (SCENE_ID from search)
    fastsl2p search --bbox 23.70,38.05,23.75,38.08 --dates 2024-04-01/2024-06-30 --cloud 20 --run -v LAI -c -o series";

struct Args {
    req: Request,
    write: WriteOptions,
    threads: Option<usize>,
    quiet: bool,
}

struct SearchArgs {
    query: stac::Search,
    all_tiles: bool,
    run: Option<Box<Args>>,
}

enum Cmd {
    Help,
    Version,
    Info(String, String, String),
    Run(Box<Args>),
    Search(Box<SearchArgs>),
}

fn numbers<T: std::str::FromStr>(s: &str, n: usize, what: &str) -> Result<Vec<T>, String> {
    let v: Vec<T> = s.split(',').map(|x| x.trim().parse::<T>()).collect::<Result<_, _>>().map_err(|_| format!("{what} {s:?}: expected {n} comma-separated numbers"))?;
    if v.len() != n {
        return Err(format!("{what} {s:?}: expected {n} comma-separated numbers"));
    }
    Ok(v)
}

fn parse(argv: &[String]) -> Result<Cmd, String> {
    let mut a = argv.iter().cloned();
    let mut product: Option<String> = None;
    let mut req = Request::new("");
    let mut write = WriteOptions { out_dir: PathBuf::from("."), float64: false, png: false };
    let (mut threads, mut quiet, mut info, mut search) = (None, false, false, false);
    let (mut dates, mut cloud, mut all_tiles, mut limit, mut run) = (None::<String>, None::<f64>, false, 500usize, false);
    while let Some(arg) = a.next() {
        let mut val = |name: &str| a.next().ok_or_else(|| format!("{name} needs a value"));
        match arg.as_str() {
            "-h" | "--help" | "help" => return Ok(Cmd::Help),
            "-V" | "--version" => return Ok(Cmd::Version),
            "info" if product.is_none() && !info && !search => info = true,
            "search" if product.is_none() && !info && !search => search = true,
            "-d" | "--dates" => dates = Some(val(&arg)?),
            "--cloud" => cloud = Some(val(&arg)?.parse().map_err(|_| "--cloud needs a number")?),
            "--all-tiles" => all_tiles = true,
            "--limit" => limit = val(&arg)?.parse().map_err(|_| "--limit needs a number")?,
            "--run" => run = true,
            "--api" => req.api = val(&arg)?,
            "--collection" => req.collection = val(&arg)?,
            "-o" | "--out" => write.out_dir = PathBuf::from(val(&arg)?),
            "-r" | "--res" => {
                req.resolution = match val(&arg)?.trim_end_matches('m') {
                    "20" => Resolution::S2_20m,
                    "10" => Resolution::S2_10m,
                    v => return Err(format!("--res {v}: use 20 or 10")),
                }
            }
            "-v" | "--vars" => {
                let v = val(&arg)?;
                req.variables = if v.eq_ignore_ascii_case("all") {
                    Variable::ALL.to_vec()
                } else {
                    v.split(',').map(|s| Variable::from_name(s.trim()).ok_or_else(|| format!("unknown variable {s:?} (LAI, fAPAR, fCOVER, CCC, CWC, Albedo)"))).collect::<Result<_, _>>()?
                };
            }
            "-b" | "--bbox" => {
                let v = numbers::<f64>(&val(&arg)?, 4, "--bbox")?;
                req.bbox = Some([v[0], v[1], v[2], v[3]]);
            }
            "--window" => {
                let v = numbers::<usize>(&val(&arg)?, 4, "--window")?;
                req.window = Some(Window { col0: v[0], row0: v[1], col1: v[2], row1: v[3] });
            }
            "-c" | "--mask-clouds" => req.scl_mask = Some(DEFAULT_SCL_MASK.to_vec()),
            "--scl" => {
                let v = val(&arg)?;
                req.scl_mask = Some(v.split(',').map(|x| x.trim().parse::<u8>().map_err(|_| format!("--scl {v:?}: expected class numbers 0-11"))).collect::<Result<_, _>>()?);
            }
            "--keep-nodata" => req.mask_nodata = false,
            "--offset" => req.offset = Some(val(&arg)?.parse().map_err(|_| "--offset needs a number")?),
            "--png" => write.png = true,
            "--float64" => write.float64 = true,
            "-j" | "--threads" => threads = Some(val(&arg)?.parse::<usize>().map_err(|_| "--threads needs a number")?),
            "-q" | "--quiet" => quiet = true,
            s if s.starts_with('-') && s.len() > 1 => return Err(format!("unknown option {s}")),
            s if product.is_none() && !search => product = Some(s.to_string()),
            s => return Err(format!("unexpected argument {s}")),
        }
    }
    if search {
        let bbox = req.bbox.ok_or("search needs --bbox W,S,E,N")?;
        let dates = dates.ok_or("search needs --dates, e.g. 2024-05-01/2024-09-30")?;
        let query = stac::Search { api: req.api.clone(), collection: req.collection.clone(), bbox, datetime: dates, max_cloud: cloud, limit };
        let run = run.then(|| Box::new(Args { req, write, threads, quiet }));
        return Ok(Cmd::Search(Box::new(SearchArgs { query, all_tiles, run })));
    }
    if dates.is_some() || run {
        return Err("--dates / --run belong to `fastsl2p search`".into());
    }
    let product = product.ok_or("no product given")?;
    if info {
        return Ok(Cmd::Info(product, req.api, req.collection));
    }
    req.product = product;
    Ok(Cmd::Run(Box::new(Args { req, write, threads, quiet })))
}

/// Text of `fastsl2p info`.
pub fn info_text(product: &str, api: &str, collection: &str) -> Result<String, String> {
    let p = Input::open(product, api, collection)?;
    info_text_of(&p)
}

/// Text of `fastsl2p info` for an opened product.
pub fn info_text_of(p: &Input) -> Result<String, String> {
    let i = p.info();
    let mut s = format!("product       {}\n", i.name);
    let opt = |o: &Option<String>| o.clone().unwrap_or_else(|| "?".into());
    s += &format!("spacecraft    {}\n", opt(&i.spacecraft));
    s += &format!("tile          {}\n", opt(&i.tile));
    s += &format!("sensing time  {}\n", opt(&i.sensing_time));
    s += &format!("cloud cover   {}\n", i.cloud_cover.map(|c| format!("{c:.2}%")).unwrap_or_else(|| "?".into()));
    if let Some(it) = p.stac_item() {
        s += &format!("source        STAC {} (streamed)\n", it.self_href.as_deref().unwrap_or(&it.id));
        s += &format!("baseline      {}\n", it.processing_baseline.as_deref().unwrap_or("?"));
    }
    if let Some(r) = p.safe().and_then(|p| p.radiometry.as_ref()) {
        s += &format!("baseline      {}\n", opt(&r.processing_baseline));
        s += &format!("BOA offset    {}\n", if r.has_offsets { format!("{} (B8A)", r.offset("B8A").unwrap_or(0.0)) } else { "none (0)".into() });
        s += &format!("quantification {}\n", r.quantification);
    }
    for m in [10, 20] {
        if let Ok(g) = p.georef(m) {
            let (lon0, lat1) = crate::utm::utm_to_lonlat(g.epsg, g.ulx, g.uly).unwrap_or((f64::NAN, f64::NAN));
            let (lon1, lat0) = crate::utm::utm_to_lonlat(g.epsg, g.ulx + g.xdim * g.width as f64, g.uly + g.ydim * g.height as f64).unwrap_or((f64::NAN, f64::NAN));
            s += &format!("grid {m:>2} m     {} x {} px, EPSG:{}, upper-left {} {}  (~ lon {lon0:.3}..{lon1:.3}, lat {lat0:.3}..{lat1:.3})\n", g.width, g.height, g.epsg, g.ulx, g.uly);
        }
    }
    let a = p.angles_23();
    let mean = |v: &Vec<f64>| {
        let f: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
        f.iter().sum::<f64>() / f.len().max(1) as f64
    };
    s += &format!("sun zenith    {:.2} deg (mean), view zenith {:.2} deg (mean)", mean(&a[0]), mean(&a[2]));
    Ok(s)
}

fn run_search(sa: SearchArgs) -> i32 {
    let found = match stac::search(&sa.query) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("error: {e}");
            return 1;
        }
    };
    let n_all = found.len();
    let items = if sa.all_tiles { found } else { stac::best_per_day(found, sa.query.bbox) };
    let Some(a) = sa.run else {
        println!("{:<20} {:<36} {:>7} {:>8} {:>9}", "date (UTC)", "id", "tile", "cloud %", "covers %");
        for it in &items {
            println!(
                "{:<20} {:<36} {:>7} {:>8} {:>9.0}",
                it.datetime.get(..19).unwrap_or(&it.datetime),
                it.id,
                it.tile.as_deref().unwrap_or("?"),
                it.cloud_cover.map(|c| format!("{c:.1}")).unwrap_or_else(|| "?".into()),
                100.0 * it.coverage(sa.query.bbox)
            );
        }
        eprintln!("{} scenes ({} found{})", items.len(), n_all, if sa.all_tiles { "" } else { ", best tile per day" });
        return 0;
    };
    let quiet = a.quiet;
    let log = move |s: String| {
        if !quiet {
            eprintln!("{s}")
        }
    };
    let mut failed = 0;
    for (k, it) in items.iter().enumerate() {
        log(format!("[{}/{}] {}", k + 1, items.len(), it.id));
        let mut req = a.req.clone();
        req.stac_item = Some(it.clone());
        let run = || pipeline::process(&req, &a.write, &log).map(|_| ());
        let r = match a.threads {
            Some(n) => rayon::ThreadPoolBuilder::new().num_threads(n).build().map_err(|e| e.to_string()).and_then(|p| p.install(run)),
            None => run(),
        };
        if let Err(e) = r {
            eprintln!("  error: {e}");
            failed += 1;
        }
    }
    if failed > 0 {
        eprintln!("{failed} of {} scenes failed", items.len());
        1
    } else {
        0
    }
}

/// Runs the command line with `argv` (without the program name); returns the exit code.
pub fn cli_main(argv: Vec<String>) -> i32 {
    match parse(&argv) {
        Ok(Cmd::Help) => {
            println!("{USAGE}");
            0
        }
        Ok(Cmd::Version) => {
            println!("fastsl2p {}", env!("CARGO_PKG_VERSION"));
            0
        }
        Ok(Cmd::Search(sa)) => run_search(*sa),
        Ok(Cmd::Info(p, api, col)) => match info_text(&p, &api, &col) {
            Ok(t) => {
                println!("{t}");
                0
            }
            Err(e) => {
                eprintln!("error: {e}");
                1
            }
        },
        Ok(Cmd::Run(a)) => {
            let quiet = a.quiet;
            let log = move |s: String| {
                if !quiet {
                    eprintln!("{s}")
                }
            };
            let run = || pipeline::process(&a.req, &a.write, &log).map(|_| ());
            let r = match a.threads {
                Some(n) => match rayon::ThreadPoolBuilder::new().num_threads(n).build() {
                    Ok(pool) => pool.install(run),
                    Err(e) => Err(e.to_string()),
                },
                None => run(),
            };
            match r {
                Ok(()) => 0,
                Err(e) => {
                    eprintln!("error: {e}");
                    1
                }
            }
        }
        Err(e) => {
            eprintln!("error: {e}\nRun `fastsl2p --help` for the options.");
            2
        }
    }
}
