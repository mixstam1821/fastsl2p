//! Product in, maps out: the steps shared by the command line and the Python module.

use std::path::PathBuf;


use crate::geotiff::{self, Band};
use crate::quicklook;
use crate::safe::{Bands, GeoRef, Product, ProductInfo, Window};
use crate::stac::{self, RemoteProduct, StacItem};
use crate::{AngleGrids, OutValue, Output, Resolution, Sl2p, Variable};

/// Where a product comes from: a local .zip / .SAFE, or a scene of a STAC catalogue (streamed).
pub enum Input {
    Safe(Box<Product>),
    Stac(Box<RemoteProduct>),
}

impl Input {
    /// Opens a product given as text: a .zip / .SAFE path, a STAC item URL or .json file, or an
    /// item id of the catalogue (e.g. S2B_T34UCF_20230823T095559_L2A).
    pub fn open(product: &str, api: &str, collection: &str) -> Result<Input, String> {
        let path = std::path::Path::new(product);
        if crate::http::is_url(product) {
            return Ok(Input::Stac(Box::new(RemoteProduct::open(StacItem::load(product)?)?)));
        }
        if path.exists() {
            if path.is_file() && path.extension().is_some_and(|e| e.eq_ignore_ascii_case("json")) {
                return Ok(Input::Stac(Box::new(RemoteProduct::open(StacItem::load(product)?)?)));
            }
            return Ok(Input::Safe(Box::new(Product::open(path)?)));
        }
        if stac::looks_like_item_id(product) {
            return Ok(Input::Stac(Box::new(RemoteProduct::open(StacItem::by_id(api, collection, product)?)?)));
        }
        Product::open(path).map(|p| Input::Safe(Box::new(p)))
    }

    pub fn info(&self) -> &ProductInfo {
        match self {
            Input::Safe(p) => &p.info,
            Input::Stac(p) => &p.info,
        }
    }
    pub fn georef(&self, metres: u32) -> Result<GeoRef, String> {
        match self {
            Input::Safe(p) => p.georef(metres),
            Input::Stac(p) => p.georef(metres),
        }
    }
    pub fn angle_grids(&self) -> AngleGrids {
        match self {
            Input::Safe(p) => p.angle_grids(),
            Input::Stac(p) => p.angle_grids(),
        }
    }
    pub fn angles_23(&self) -> &[Vec<f64>; 4] {
        match self {
            Input::Safe(p) => &p.angles_23,
            Input::Stac(p) => &p.angles_23,
        }
    }
    pub fn read_bands(&self, res: Resolution, window: Option<Window>) -> Result<Bands, String> {
        match self {
            Input::Safe(p) => p.read_bands(res, window),
            Input::Stac(p) => p.read_bands(res, window),
        }
    }
    pub fn read_scl(&self, res: Resolution, window: Option<Window>) -> Result<Vec<u8>, String> {
        match self {
            Input::Safe(p) => p.read_scl(res, window),
            Input::Stac(p) => p.read_scl(res, window),
        }
    }
    /// The SAFE product, if this is one.
    pub fn safe(&self) -> Option<&Product> {
        match self {
            Input::Safe(p) => Some(p),
            Input::Stac(_) => None,
        }
    }
    /// The STAC item, if this is one.
    pub fn stac_item(&self) -> Option<&StacItem> {
        match self {
            Input::Safe(_) => None,
            Input::Stac(p) => Some(&p.item),
        }
    }
}

/// What to compute.
#[derive(Clone, Debug)]
pub struct Request {
    /// `.SAFE` folder, `.zip` file, `MTD_MSIL2A.xml`, granule folder, STAC item URL / .json, or
    /// catalogue item id.
    pub product: String,
    /// A STAC item to use instead of `product` (e.g. a search result).
    pub stac_item: Option<StacItem>,
    /// STAC API and collection used to look up item ids.
    pub api: String,
    pub collection: String,
    pub resolution: Resolution,
    pub variables: Vec<Variable>,
    /// Only this lon/lat box (degrees: lon_min, lat_min, lon_max, lat_max).
    pub bbox: Option<[f64; 4]>,
    /// Only this pixel window of the tile (at `resolution`); not with `bbox`.
    pub window: Option<Window>,
    /// BOA offset for every band instead of the product metadata.
    pub offset: Option<f64>,
    /// Mask pixels where any band is 0 (L2A no-data).
    pub mask_nodata: bool,
    /// Mask pixels whose scene classification (SCL) is one of these classes.
    pub scl_mask: Option<Vec<u8>>,
}

impl Request {
    pub fn new(product: impl AsRef<std::ffi::OsStr>) -> Request {
        let product = product.as_ref().to_string_lossy().into_owned();
        Request { product, stac_item: None, api: stac::DEFAULT_API.into(), collection: stac::DEFAULT_COLLECTION.into(), resolution: Resolution::S2_20m, variables: Variable::ALL.to_vec(), bbox: None, window: None, offset: None, mask_nodata: true, scl_mask: None }
    }
}

/// A product opened and its bands read, ready to run.
pub struct Job {
    pub product: Input,
    pub bands: Bands,
    pub angles: AngleGrids,
    /// Pixels masked by the SCL classes (1) or not (0); `None` without SCL masking.
    pub mask: Option<Vec<u8>>,
    pub sl2p: Sl2p,
    /// Human-readable description of the BOA offsets used.
    pub offset_note: String,
    pub resolution: Resolution,
    pub variables: Vec<Variable>,
}

pub fn res_name(r: Resolution) -> &'static str {
    match r {
        Resolution::S2_20m => "20m",
        Resolution::S2_10m => "10m",
    }
}

impl Job {
    pub fn prepare(req: &Request) -> Result<Job, String> {
        if req.variables.is_empty() {
            return Err("no variables requested".into());
        }
        let product = match &req.stac_item {
            Some(it) => Input::Stac(Box::new(RemoteProduct::open(it.clone())?)),
            None => Input::open(&req.product, &req.api, &req.collection)?,
        };
        let res = req.resolution;
        let mut sl2p = Sl2p::new(res).with_nodata_mask(req.mask_nodata);
        let offset_note = match (req.offset, &product) {
            (Some(o), _) => {
                sl2p = sl2p.with_band_offset(o);
                format!("{o} (given)")
            }
            (None, Input::Stac(p)) => {
                let r: Vec<(f64, f64)> = res.bands().iter().map(|b| p.radiometry(b)).collect();
                let offs: Vec<f64> = r.iter().map(|x| x.0).collect();
                sl2p = sl2p.with_band_offsets(&offs)?.with_scale(r[0].1);
                p.radiometry_note.clone()
            }
            (None, Input::Safe(p)) => match &p.radiometry {
                Some(r) => {
                    let offs: Vec<f64> = res.bands().iter().map(|b| r.offset(b).unwrap_or(0.0)).collect();
                    sl2p = sl2p.with_band_offsets(&offs)?.with_scale(1.0 / r.quantification);
                    let pb = r.processing_baseline.as_deref().unwrap_or("?");
                    if r.has_offsets {
                        let o = if offs.iter().all(|&x| x == offs[0]) { format!("{}", offs[0]) } else { format!("{offs:?}") };
                        format!("{o} (MTD_MSIL2A.xml, baseline {pb})")
                    } else {
                        format!("0 (baseline {pb} has no BOA_ADD_OFFSET)")
                    }
                }
                None => "-1000 (no MTD_MSIL2A.xml found; SL2P-PYTHON default)".to_string(),
            },
        };
        let m = if res == Resolution::S2_20m { 20 } else { 10 };
        let tile = product.georef(m)?;
        let window = match (req.bbox, req.window) {
            (Some(_), Some(_)) => return Err("give a bbox or a window, not both".into()),
            (Some([a, b, c, d]), None) => Some(tile.window_for_lonlat(a, b, c, d)?),
            (None, Some(w)) => {
                w.check(tile.width, tile.height)?;
                Some(w)
            }
            (None, None) => None,
        };
        let bands = product.read_bands(res, window)?;
        let mask = match &req.scl_mask {
            Some(classes) => {
                let scl = product.read_scl(res, Some(bands.window))?;
                let mut lut = [0u8; 256];
                for &c in classes {
                    lut[c as usize] = 1;
                }
                Some(scl.iter().map(|&c| lut[c as usize]).collect())
            }
            None => None,
        };
        let angles = product.angle_grids();
        Ok(Job { product, bands, angles, mask, sl2p, offset_note, resolution: res, variables: req.variables.clone() })
    }

    /// Georeferencing of the computed area.
    pub fn georef(&self) -> &GeoRef {
        &self.bands.georef
    }

    /// Runs SL2P for `vars` over the area.
    pub fn run<T: OutValue>(&self, vars: &[Variable]) -> Result<Output<T>, String> {
        let mut scene = self.bands.scene(&self.angles);
        if let Some(m) = &self.mask {
            scene = scene.with_mask(m);
        }
        self.sl2p.run(&scene, vars)
    }

    /// Output file stem, e.g. "T34UCF_20230823T095559_20m".
    pub fn stem(&self) -> String {
        format!("{}_{}", self.product.info().stem, res_name(self.resolution))
    }

    fn metadata(&self, var: &str) -> Vec<(&'static str, String)> {
        let w = self.bands.window;
        let mut md = vec![
            ("SL2P_VARIABLE", var.to_string()),
            ("SL2P_RESOLUTION", res_name(self.resolution).to_string()),
            ("SL2P_PRODUCT", self.product.info().name.clone()),
            ("SL2P_BOA_OFFSET", self.offset_note.clone()),
            ("SL2P_WINDOW", format!("cols {}..{} rows {}..{} of the tile", w.col0, w.col1, w.row0, w.row1)),
            ("SOFTWARE", format!("fastsl2p {}", env!("CARGO_PKG_VERSION"))),
        ];
        if let Some(t) = &self.product.info().sensing_time {
            md.push(("SL2P_SENSING_TIME", t.clone()));
        }
        md
    }
}

/// Description of the input flag band.
pub const INPUT_FLAG_DESCRIPTION: &str = "input flag (0 valid, 1 reflectances outside the SL2P training domain, 2 masked)";

/// Which files to write.
#[derive(Clone, Debug)]
pub struct WriteOptions {
    pub out_dir: PathBuf,
    /// Estimates and uncertainties as float64 instead of float32.
    pub float64: bool,
    /// Also write a colour PNG quicklook per variable.
    pub png: bool,
}

/// Runs every requested variable (one at a time, to keep memory low) and writes the GeoTIFFs
/// (and PNG quicklooks). `log` receives one progress line per file. Returns the written paths.
pub fn write_outputs(job: &Job, opts: &WriteOptions, log: &dyn Fn(String)) -> Result<Vec<PathBuf>, String> {
    std::fs::create_dir_all(&opts.out_dir).map_err(|e| format!("{}: {e}", opts.out_dir.display()))?;
    let g = job.georef().clone();
    let stem = job.stem();
    let mut written = Vec::new();
    let mut input_flag: Option<Vec<u8>> = None;
    let mut out_flags = Vec::new();
    for &v in &job.variables {
        let t = std::time::Instant::now();
        let path = opts.out_dir.join(format!("{stem}_{}.tif", v.name()));
        let d = [format!("{} estimate ({})", v.name(), v.units()), format!("{} uncertainty ({})", v.name(), v.units())];
        let md = job.metadata(v.name());
        let (inf, of, est32) = if opts.float64 {
            let mut o = job.run::<f64>(&[v])?;
            let vo = o.variables.pop().unwrap();
            geotiff::write(&path, &g, &[Band::F64(&vo.estimate), Band::F64(&vo.uncertainty)], &[&d[0], &d[1]], &md, Some("nan"))?;
            let e32 = if opts.png { vo.estimate.iter().map(|&x| x as f32).collect() } else { Vec::new() };
            (o.input_flag, vo.output_flag, e32)
        } else {
            let mut o = job.run::<f32>(&[v])?;
            let vo = o.variables.pop().unwrap();
            geotiff::write(&path, &g, &[Band::F32(&vo.estimate), Band::F32(&vo.uncertainty)], &[&d[0], &d[1]], &md, Some("nan"))?;
            (o.input_flag, vo.output_flag, vo.estimate)
        };
        written.push(path.clone());
        let mut line = format!("  {:<7} {:5.2} s  {:5.1}% above/below the valid range  -> {}", v.name(), t.elapsed().as_secs_f64(), pct(&of, 1), path.display());
        if opts.png {
            let p = opts.out_dir.join(format!("{stem}_{}.png", v.name()));
            let (lo, hi) = quicklook::display_range(v);
            quicklook::write_png(&p, g.width, g.height, &quicklook::colourize(v, &est32), &[("Title", format!("{} {}", stem, v.name())), ("Colour scale", format!("{lo} to {hi} {}", v.units())), ("Software", format!("fastsl2p {}", env!("CARGO_PKG_VERSION")))])?;
            line += &format!(", {}", p.file_name().unwrap().to_string_lossy());
            written.push(p);
        }
        log(line);
        out_flags.push((v, of));
        input_flag.get_or_insert(inf);
    }
    let inf = input_flag.unwrap();
    let mut bl = vec![Band::U8(&inf)];
    let mut names = vec![INPUT_FLAG_DESCRIPTION.to_string()];
    for (v, f) in &out_flags {
        bl.push(Band::U8(f));
        names.push(format!("{} output flag (1 = estimate outside {}..{})", v.name(), v.range().0, v.range().1));
    }
    let path = opts.out_dir.join(format!("{stem}_flags.tif"));
    let nr: Vec<&str> = names.iter().map(String::as_str).collect();
    geotiff::write(&path, &g, &bl, &nr, &job.metadata("flags"), None)?;
    log(format!("  flags   {:.1}% outside the training domain, {:.1}% masked  -> {}", pct(&inf, 1), pct(&inf, 2), path.display()));
    written.push(path);
    Ok(written)
}

fn pct(flags: &[u8], value: u8) -> f64 {
    100.0 * flags.iter().filter(|&&f| f == value).count() as f64 / flags.len().max(1) as f64
}

/// Convenience: everything the command line does, for one request.
pub fn process(req: &Request, opts: &WriteOptions, log: &dyn Fn(String)) -> Result<Vec<PathBuf>, String> {
    let t0 = std::time::Instant::now();
    let job = Job::prepare(req)?;
    let g = job.georef();
    let i = job.product.info();
    log(format!(
        "{}  {}{}  {} x {} px at {} (EPSG:{}), offset {}",
        i.name,
        i.sensing_time.as_deref().unwrap_or(""),
        i.cloud_cover.map(|c| format!(", {c:.1}% cloud")).unwrap_or_default(),
        g.width,
        g.height,
        res_name(job.resolution),
        g.epsg,
        job.offset_note
    ));
    log(format!("  read and decoded {} bands in {:.2} s", job.bands.data.len(), t0.elapsed().as_secs_f64()));
    let w = write_outputs(&job, opts, log)?;
    log(format!("done in {:.2} s", t0.elapsed().as_secs_f64()));
    Ok(w)
}
