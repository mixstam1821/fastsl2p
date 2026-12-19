//! Python bindings (PyO3): the native module `fastsl2p._fastsl2p`.
//!
//! Compiled only with `--features python` (maturin turns it on, see pyproject.toml). The
//! user-facing API with keyword arguments, docstrings and type hints is the pure-Python package
//! `python/fastsl2p/__init__.py`; this module stays small.
//!
//! * Every call releases the GIL (`py.detach`) while Rust works.
//! * Results are handed to NumPy without a copy (the Rust `Vec` becomes the array's buffer).

use numpy::{IntoPyArray, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::geotiff::{self, Band};
use crate::pipeline::{self, Input, Job, Request, WriteOptions};
use crate::safe::{GeoRef, Window, DEFAULT_SCL_MASK};
use crate::stac::{self, StacItem};
use crate::{AngleGrids, OutValue, Output, Resolution, Scene, Sl2p, Variable};

pyo3::create_exception!(fastsl2p, Fastsl2pError, PyException, "Raised for every error fastsl2p reports (bad options, unreadable products, ...).");

fn err(e: String) -> PyErr {
    Fastsl2pError::new_err(e)
}

fn resolution(r: u32) -> PyResult<Resolution> {
    match r {
        20 => Ok(Resolution::S2_20m),
        10 => Ok(Resolution::S2_10m),
        _ => Err(err(format!("resolution {r}: use 20 or 10"))),
    }
}

fn variables(v: Vec<String>) -> PyResult<Vec<Variable>> {
    v.iter().map(|s| Variable::from_name(s).ok_or_else(|| err(format!("unknown variable {s:?} (LAI, fAPAR, fCOVER, CCC, CWC, Albedo)")))).collect()
}

/// Runs `f` on a pool of `threads` threads (all cores if None), without the GIL.
fn work<T: Send>(py: Python<'_>, threads: Option<usize>, f: impl FnOnce() -> Result<T, String> + Send) -> PyResult<T> {
    py.detach(|| match threads {
        Some(n) => rayon::ThreadPoolBuilder::new().num_threads(n).build().map_err(|e| e.to_string())?.install(f),
        None => f(),
    })
    .map_err(err)
}

fn georef_dict<'py>(py: Python<'py>, g: &GeoRef) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("epsg", g.epsg)?;
    d.set_item("ulx", g.ulx)?;
    d.set_item("uly", g.uly)?;
    d.set_item("xdim", g.xdim)?;
    d.set_item("ydim", g.ydim)?;
    d.set_item("width", g.width)?;
    d.set_item("height", g.height)?;
    Ok(d)
}

fn georef_from(d: &Bound<'_, PyDict>) -> PyResult<GeoRef> {
    let get = |k: &str| -> PyResult<Bound<'_, PyAny>> { d.get_item(k)?.ok_or_else(|| err(format!("georef: {k} missing"))) };
    Ok(GeoRef {
        epsg: get("epsg")?.extract()?,
        ulx: get("ulx")?.extract()?,
        uly: get("uly")?.extract()?,
        xdim: get("xdim")?.extract()?,
        ydim: get("ydim")?.extract()?,
        width: get("width")?.extract()?,
        height: get("height")?.extract()?,
    })
}

fn output_dict<'py, T: OutValue + numpy::Element>(py: Python<'py>, o: Output<T>) -> PyResult<Bound<'py, PyDict>> {
    let (w, h) = (o.width, o.height);
    let d = PyDict::new(py);
    d.set_item("input_flag", o.input_flag.into_pyarray(py).reshape([h, w])?)?;
    let vars = PyList::empty(py);
    for vo in o.variables {
        let v = PyDict::new(py);
        v.set_item("name", vo.variable.name())?;
        v.set_item("estimate", vo.estimate.into_pyarray(py).reshape([h, w])?)?;
        v.set_item("uncertainty", vo.uncertainty.into_pyarray(py).reshape([h, w])?)?;
        v.set_item("output_flag", vo.output_flag.into_pyarray(py).reshape([h, w])?)?;
        vars.append(v)?;
    }
    d.set_item("variables", vars)?;
    Ok(d)
}

fn info_dict<'py>(py: Python<'py>, p: &Input) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let i = p.info();
    d.set_item("name", &i.name)?;
    d.set_item("tile", &i.tile)?;
    d.set_item("spacecraft", &i.spacecraft)?;
    d.set_item("sensing_time", &i.sensing_time)?;
    d.set_item("cloud_cover", i.cloud_cover)?;
    d.set_item("stem", &i.stem)?;
    if let Some(r) = p.safe().and_then(|s| s.radiometry.as_ref()) {
        d.set_item("processing_baseline", &r.processing_baseline)?;
        d.set_item("quantification", r.quantification)?;
        d.set_item("boa_offsets", if r.has_offsets { Some(r.offsets.to_vec()) } else { None })?;
    }
    if let Some(it) = p.stac_item() {
        d.set_item("processing_baseline", &it.processing_baseline)?;
        d.set_item("source", it.self_href.as_deref().unwrap_or(&it.id))?;
    } else {
        d.set_item("source", "local")?;
    }
    Ok(d)
}

fn item_dict<'py>(py: Python<'py>, it: &StacItem, bbox: Option<[f64; 4]>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("id", &it.id)?;
    d.set_item("datetime", &it.datetime)?;
    d.set_item("tile", &it.tile)?;
    d.set_item("platform", &it.platform)?;
    d.set_item("cloud_cover", it.cloud_cover)?;
    d.set_item("processing_baseline", &it.processing_baseline)?;
    d.set_item("epsg", it.epsg)?;
    d.set_item("href", &it.self_href)?;
    d.set_item("coverage", bbox.map(|b| it.coverage(b)))?;
    d.set_item("json", &it.json)?;
    Ok(d)
}

/// Searches a STAC catalogue for Sentinel-2 L2A scenes over a lon/lat box. Returns a list of dicts
/// (id, datetime, tile, platform, cloud_cover, processing_baseline, epsg, href, coverage, json).
#[pyfunction]
#[pyo3(signature = (bbox, dates, max_cloud = None, limit = 500, best_per_day = true, api = None, collection = None))]
#[allow(clippy::too_many_arguments)]
fn search<'py>(py: Python<'py>, bbox: [f64; 4], dates: String, max_cloud: Option<f64>, limit: usize, best_per_day: bool, api: Option<String>, collection: Option<String>) -> PyResult<Bound<'py, PyList>> {
    let q = stac::Search { api: api.unwrap_or_else(|| stac::DEFAULT_API.into()), collection: collection.unwrap_or_else(|| stac::DEFAULT_COLLECTION.into()), bbox, datetime: dates, max_cloud, limit };
    let items = py.detach(|| stac::search(&q)).map_err(err)?;
    let items = if best_per_day { stac::best_per_day(items, bbox) } else { items };
    let out = PyList::empty(py);
    for it in &items {
        out.append(item_dict(py, it, Some(bbox))?)?;
    }
    Ok(out)
}

/// Parses a STAC item (JSON text) into the dict `search` returns.
#[pyfunction]
#[pyo3(signature = (json, href = None))]
fn parse_item<'py>(py: Python<'py>, json: String, href: Option<String>) -> PyResult<Bound<'py, PyDict>> {
    let it = StacItem::from_json(&json, href.as_deref()).map_err(err)?;
    item_dict(py, &it, None)
}

fn open_input(product: Option<String>, stac_item: Option<String>, api: &str, collection: &str) -> Result<Input, String> {
    match (stac_item, product) {
        (Some(j), _) => Ok(Input::Stac(Box::new(stac::RemoteProduct::open(StacItem::from_json(&j, None)?)?))),
        (None, Some(p)) => Input::open(&p, api, collection),
        (None, None) => Err("give a product or a STAC item".into()),
    }
}

/// Runs the command line exactly like the `fastsl2p` binary; returns the exit code.
#[pyfunction]
fn cli_main(py: Python<'_>, argv: Vec<String>) -> i32 {
    py.detach(|| crate::cli::cli_main(argv))
}

/// Product information: dict with name, tile, spacecraft, sensing_time, cloud_cover, stem,
/// processing_baseline, quantification, boa_offsets, source, grids {10: georef, 20: georef}, angles (4, 23, 23).
#[pyfunction]
#[pyo3(signature = (product = None, stac_item = None, api = None, collection = None))]
fn info<'py>(py: Python<'py>, product: Option<String>, stac_item: Option<String>, api: Option<String>, collection: Option<String>) -> PyResult<Bound<'py, PyDict>> {
    let api = api.unwrap_or_else(|| stac::DEFAULT_API.into());
    let col = collection.unwrap_or_else(|| stac::DEFAULT_COLLECTION.into());
    let p = py.detach(|| open_input(product, stac_item, &api, &col)).map_err(err)?;
    let d = info_dict(py, &p)?;
    let grids = PyDict::new(py);
    for m in [10u32, 20, 60] {
        if let Ok(g) = p.georef(m) {
            grids.set_item(m, georef_dict(py, &g)?)?;
        }
    }
    d.set_item("grids", grids)?;
    let a: Vec<f64> = p.angles_23().iter().flatten().copied().collect();
    d.set_item("angles", a.into_pyarray(py).reshape([4, 23, 23])?)?;
    d.set_item("text", crate::cli::info_text_of(&p).map_err(err)?)?;
    Ok(d)
}

#[allow(clippy::too_many_arguments)]
fn request(
    product: Option<String>,
    stac_item: Option<String>,
    api: Option<String>,
    collection: Option<String>,
    res: u32,
    vars: Vec<String>,
    bbox: Option<[f64; 4]>,
    window: Option<[usize; 4]>,
    offset: Option<f64>,
    mask_nodata: bool,
    mask_clouds: bool,
    scl_classes: Option<Vec<u8>>,
) -> PyResult<Request> {
    let mut r = Request::new(product.unwrap_or_default());
    if let Some(j) = stac_item {
        r.stac_item = Some(StacItem::from_json(&j, None).map_err(err)?);
    } else if r.product.is_empty() {
        return Err(err("give a product or a STAC item".into()));
    }
    if let Some(a) = api {
        r.api = a;
    }
    if let Some(c) = collection {
        r.collection = c;
    }
    r.resolution = resolution(res)?;
    r.variables = variables(vars)?;
    r.bbox = bbox;
    r.window = window.map(|w| Window { col0: w[0], row0: w[1], col1: w[2], row1: w[3] });
    r.offset = offset;
    r.mask_nodata = mask_nodata;
    r.scl_mask = match (scl_classes, mask_clouds) {
        (Some(c), _) => Some(c),
        (None, true) => Some(DEFAULT_SCL_MASK.to_vec()),
        (None, false) => None,
    };
    Ok(r)
}

/// Computes the maps of a product in memory. Returns a dict: info, georef, tile (full tile georef),
/// window (col0, row0, col1, row1), offset, resolution, input_flag, variables (list of dicts with
/// name, estimate, uncertainty, output_flag), and scl (uint8, if `return_scl`).
#[pyfunction]
#[pyo3(signature = (product = None, resolution = 20, variables = None, bbox = None, window = None, offset = None, mask_nodata = true, mask_clouds = false, scl_classes = None, float64 = false, return_scl = false, threads = None, stac_item = None, api = None, collection = None))]
#[allow(clippy::too_many_arguments)]
fn run<'py>(
    py: Python<'py>,
    product: Option<String>,
    resolution: u32,
    variables: Option<Vec<String>>,
    bbox: Option<[f64; 4]>,
    window: Option<[usize; 4]>,
    offset: Option<f64>,
    mask_nodata: bool,
    mask_clouds: bool,
    scl_classes: Option<Vec<u8>>,
    float64: bool,
    return_scl: bool,
    threads: Option<usize>,
    stac_item: Option<String>,
    api: Option<String>,
    collection: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let vars = variables.unwrap_or_else(|| Variable::ALL.iter().map(|v| v.name().to_string()).collect());
    let req = request(product, stac_item, api, collection, resolution, vars, bbox, window, offset, mask_nodata, mask_clouds, scl_classes)?;
    enum Res {
        F32(Output<f32>),
        F64(Output<f64>),
    }
    let (job, out, scl) = work(py, threads, || {
        let job = Job::prepare(&req)?;
        let out = if float64 { Res::F64(job.run::<f64>(&req.variables)?) } else { Res::F32(job.run::<f32>(&req.variables)?) };
        let scl = if return_scl { Some(job.product.read_scl(job.resolution, Some(job.bands.window))?) } else { None };
        Ok((job, out, scl))
    })?;
    let d = match out {
        Res::F32(o) => output_dict(py, o)?,
        Res::F64(o) => output_dict(py, o)?,
    };
    let g = job.georef();
    d.set_item("info", info_dict(py, &job.product)?)?;
    d.set_item("georef", georef_dict(py, g)?)?;
    d.set_item("tile", georef_dict(py, &job.bands.tile)?)?;
    let w = job.bands.window;
    d.set_item("window", (w.col0, w.row0, w.col1, w.row1))?;
    d.set_item("offset", &job.offset_note)?;
    d.set_item("resolution", resolution)?;
    d.set_item("stem", job.stem())?;
    if let Some(s) = scl {
        d.set_item("scl", s.into_pyarray(py).reshape([g.height, g.width])?)?;
    }
    Ok(d)
}

/// Computes the maps of a product and writes the files like the command line; returns their paths.
#[pyfunction]
#[pyo3(signature = (product = None, out_dir = ".".into(), resolution = 20, variables = None, bbox = None, window = None, offset = None, mask_nodata = true, mask_clouds = false, scl_classes = None, png = false, float64 = false, threads = None, quiet = true, stac_item = None, api = None, collection = None))]
#[allow(clippy::too_many_arguments)]
fn run_to_files(
    py: Python<'_>,
    product: Option<String>,
    out_dir: std::path::PathBuf,
    resolution: u32,
    variables: Option<Vec<String>>,
    bbox: Option<[f64; 4]>,
    window: Option<[usize; 4]>,
    offset: Option<f64>,
    mask_nodata: bool,
    mask_clouds: bool,
    scl_classes: Option<Vec<u8>>,
    png: bool,
    float64: bool,
    threads: Option<usize>,
    quiet: bool,
    stac_item: Option<String>,
    api: Option<String>,
    collection: Option<String>,
) -> PyResult<Vec<String>> {
    let vars = variables.unwrap_or_else(|| Variable::ALL.iter().map(|v| v.name().to_string()).collect());
    let req = request(product, stac_item, api, collection, resolution, vars, bbox, window, offset, mask_nodata, mask_clouds, scl_classes)?;
    let opts = WriteOptions { out_dir, float64, png };
    let log = move |s: String| {
        if !quiet {
            eprintln!("{s}")
        }
    };
    let paths = work(py, threads, || pipeline::process(&req, &opts, &log))?;
    Ok(paths.iter().map(|p| p.to_string_lossy().into_owned()).collect())
}

/// SL2P on your own arrays. `bands`: list of 2-D uint16 arrays (L2A digital numbers) in the order
/// of the resolution's bands; `angles`: (4, 23, 23) MTD_TL.xml grids or (4, 22, 22) resized grids,
/// order SZA, SAA, VZA, VAA (degrees). `offsets`: one per band (default -1000).
#[pyfunction]
#[pyo3(signature = (bands, angles, resolution = 20, variables = None, offsets = None, scale = 0.0001, mask_nodata = false, mask = None, placement = None, float64 = false, threads = None))]
#[allow(clippy::too_many_arguments)]
fn compute<'py>(
    py: Python<'py>,
    bands: Vec<PyReadonlyArrayDyn<'py, u16>>,
    angles: PyReadonlyArrayDyn<'py, f64>,
    resolution: u32,
    variables: Option<Vec<String>>,
    offsets: Option<Vec<f64>>,
    scale: f64,
    mask_nodata: bool,
    mask: Option<PyReadonlyArrayDyn<'py, u8>>,
    placement: Option<[usize; 4]>,
    float64: bool,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let res = self::resolution(resolution)?;
    let vars = self::variables(variables.unwrap_or_else(|| Variable::ALL.iter().map(|v| v.name().to_string()).collect()))?;
    let need = res.bands().len();
    if bands.len() != need {
        return Err(err(format!("{} m needs {need} bands ({}), got {}", resolution, res.bands().join(" "), bands.len())));
    }
    let shape = bands[0].shape().to_vec();
    if shape.len() != 2 || bands.iter().any(|b| b.shape() != shape.as_slice()) {
        return Err(err(format!("bands must be 2-D arrays of one shape (first: {shape:?})")));
    }
    let (h, w) = (shape[0], shape[1]);
    let slices: Vec<&[u16]> = bands.iter().map(|b| b.as_slice()).collect::<Result<_, _>>().map_err(|_| err("bands must be C-contiguous (use numpy.ascontiguousarray)".into()))?;
    let ash = angles.shape().to_vec();
    let a = angles.as_slice().map_err(|_| err("angles must be C-contiguous".into()))?;
    let grids = match ash.as_slice() {
        [4, 23, 23] => {
            let n = 23 * 23;
            AngleGrids::from_mtd_23x23(&a[..n], &a[n..2 * n], &a[2 * n..3 * n], &a[3 * n..])
        }
        [4, 22, 22] => {
            let g = |k: usize| -> [[f64; 22]; 22] { std::array::from_fn(|r| std::array::from_fn(|c| a[k * 484 + r * 22 + c])) };
            AngleGrids::from_22x22(g(0), g(1), g(2), g(3))
        }
        _ => return Err(err(format!("angles must have shape (4, 23, 23) or (4, 22, 22), got {ash:?}"))),
    };
    let m = match &mask {
        Some(m) => {
            if m.shape() != [h, w] {
                return Err(err(format!("mask shape {:?}, bands {:?}", m.shape(), [h, w])));
            }
            Some(m.as_slice().map_err(|_| err("mask must be C-contiguous".into()))?)
        }
        None => None,
    };
    let mut sl2p = Sl2p::new(res).with_scale(scale).with_nodata_mask(mask_nodata);
    if let Some(o) = &offsets {
        sl2p = sl2p.with_band_offsets(o).map_err(err)?;
    }
    let mut scene = Scene::new(w, h, slices, &grids);
    if let Some(m) = m {
        scene = scene.with_mask(m);
    }
    if let Some([tw, th, c0, r0]) = placement {
        scene = scene.in_tile(tw, th, c0, r0);
    }
    if float64 {
        let o = work(py, threads, || sl2p.run::<f64>(&scene, &vars))?;
        output_dict(py, o)
    } else {
        let o = work(py, threads, || sl2p.run::<f32>(&scene, &vars))?;
        output_dict(py, o)
    }
}

/// Writes 2-D arrays (all float32, all float64 or all uint8) as the bands of a GeoTIFF.
#[pyfunction]
#[pyo3(signature = (path, bands, georef, descriptions = None, nodata = None, metadata = None))]
fn write_geotiff<'py>(
    py: Python<'py>,
    path: std::path::PathBuf,
    bands: Vec<Bound<'py, PyAny>>,
    georef: Bound<'py, PyDict>,
    descriptions: Option<Vec<String>>,
    nodata: Option<String>,
    metadata: Option<Vec<(String, String)>>,
) -> PyResult<()> {
    let g = georef_from(&georef)?;
    let f32s: Vec<PyReadonlyArrayDyn<f32>> = bands.iter().filter_map(|b| b.extract().ok()).collect();
    let f64s: Vec<PyReadonlyArrayDyn<f64>> = bands.iter().filter_map(|b| b.extract().ok()).collect();
    let u8s: Vec<PyReadonlyArrayDyn<u8>> = bands.iter().filter_map(|b| b.extract().ok()).collect();
    let n = bands.len();
    let contig = || err("bands must be C-contiguous".into());
    let bl: Vec<Band> = if f32s.len() == n {
        f32s.iter().map(|a| a.as_slice().map(Band::F32)).collect::<Result<_, _>>().map_err(|_| contig())?
    } else if f64s.len() == n {
        f64s.iter().map(|a| a.as_slice().map(Band::F64)).collect::<Result<_, _>>().map_err(|_| contig())?
    } else if u8s.len() == n {
        u8s.iter().map(|a| a.as_slice().map(Band::U8)).collect::<Result<_, _>>().map_err(|_| contig())?
    } else {
        return Err(err("bands must all be float32, all float64 or all uint8 numpy arrays".into()));
    };
    let names: Vec<String> = descriptions.unwrap_or_default();
    if !names.is_empty() && names.len() != n {
        return Err(err(format!("{} descriptions for {n} bands", names.len())));
    }
    let nr: Vec<&str> = names.iter().map(String::as_str).collect();
    let md: Vec<(&str, String)> = metadata.iter().flatten().map(|(k, v)| (k.as_str(), v.clone())).collect();
    py.detach(|| geotiff::write(&path, &g, &bl, &nr, &md, nodata.as_deref())).map_err(err)
}

/// UTM (EPSG 326zz / 327zz) easting/northing arrays to lon/lat arrays (degrees).
#[pyfunction]
fn utm_to_lonlat<'py>(py: Python<'py>, epsg: u32, x: PyReadonlyArrayDyn<'py, f64>, y: PyReadonlyArrayDyn<'py, f64>) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    convert(py, x, y, |a, b| crate::utm::utm_to_lonlat(epsg, a, b))
}

/// Lon/lat arrays (degrees) to UTM (EPSG 326zz / 327zz) easting/northing arrays.
#[pyfunction]
fn lonlat_to_utm<'py>(py: Python<'py>, epsg: u32, lon: PyReadonlyArrayDyn<'py, f64>, lat: PyReadonlyArrayDyn<'py, f64>) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    convert(py, lon, lat, |a, b| crate::utm::lonlat_to_utm(epsg, a, b))
}

fn convert<'py>(py: Python<'py>, u: PyReadonlyArrayDyn<'py, f64>, v: PyReadonlyArrayDyn<'py, f64>, f: impl Fn(f64, f64) -> Result<(f64, f64), String> + Sync) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    if u.shape() != v.shape() {
        return Err(err(format!("shape mismatch: {:?} vs {:?}", u.shape(), v.shape())));
    }
    let shape = u.shape().to_vec();
    let us = u.to_vec().map_err(|e| err(e.to_string()))?;
    let vs = v.to_vec().map_err(|e| err(e.to_string()))?;
    let (a, b) = py
        .detach(|| {
            use rayon::prelude::*;
            let r: Result<Vec<(f64, f64)>, String> = us.par_iter().zip(&vs).map(|(&p, &q)| f(p, q)).collect();
            r.map(|r| r.into_iter().unzip::<f64, f64, Vec<f64>, Vec<f64>>())
        })
        .map_err(err)?;
    Ok((a.into_pyarray(py).reshape(shape.clone())?.into_any(), b.into_pyarray(py).reshape(shape)?.into_any()))
}

/// Colour quicklook of a variable's estimate: (h, w, 4) uint8 RGBA, transparent where NaN.
#[pyfunction]
fn colourize<'py>(py: Python<'py>, variable: String, estimate: PyReadonlyArrayDyn<'py, f32>) -> PyResult<Bound<'py, PyAny>> {
    let v = Variable::from_name(&variable).ok_or_else(|| err(format!("unknown variable {variable:?}")))?;
    let shape = estimate.shape().to_vec();
    if shape.len() != 2 {
        return Err(err("estimate must be a 2-D array".into()));
    }
    let data = estimate.to_vec().map_err(|e| err(e.to_string()))?;
    let rgba = py.detach(|| crate::quicklook::colourize(v, &data));
    Ok(rgba.into_pyarray(py).reshape([shape[0], shape[1], 4])?.into_any())
}

/// Writes a (h, w, 4) uint8 RGBA array as PNG.
#[pyfunction]
#[pyo3(signature = (path, rgba, text = None))]
fn write_png(py: Python<'_>, path: std::path::PathBuf, rgba: PyReadonlyArrayDyn<'_, u8>, text: Option<Vec<(String, String)>>) -> PyResult<()> {
    let sh = rgba.shape().to_vec();
    if sh.len() != 3 || sh[2] != 4 {
        return Err(err(format!("rgba must have shape (h, w, 4), got {sh:?}")));
    }
    let data = rgba.as_slice().map_err(|_| err("rgba must be C-contiguous".into()))?;
    let t: Vec<(&str, String)> = text.iter().flatten().map(|(k, v)| (k.as_str(), v.clone())).collect();
    py.detach(|| crate::quicklook::write_png(&path, sh[1], sh[0], data, &t)).map_err(err)
}

#[pymodule(gil_used = false)]
fn _fastsl2p(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("Fastsl2pError", py.get_type::<Fastsl2pError>())?;
    let vars = PyList::empty(py);
    for v in Variable::ALL {
        let d = PyDict::new(py);
        d.set_item("name", v.name())?;
        d.set_item("long_name", v.long_name())?;
        d.set_item("units", v.units())?;
        d.set_item("valid_range", v.range())?;
        d.set_item("display_range", crate::quicklook::display_range(v))?;
        d.set_item("colours", crate::quicklook::colour_scale(v).to_vec())?;
        vars.append(d)?;
    }
    m.add("VARIABLES", vars)?;
    m.add("BANDS_20M", Resolution::S2_20m.bands().to_vec())?;
    m.add("BANDS_10M", Resolution::S2_10m.bands().to_vec())?;
    m.add("DEFAULT_SCL_MASK", DEFAULT_SCL_MASK.iter().map(|&c| c as u32).collect::<Vec<u32>>())?;
    m.add("INPUT_FLAG_DESCRIPTION", pipeline::INPUT_FLAG_DESCRIPTION)?;
    m.add_function(wrap_pyfunction!(cli_main, m)?)?;
    m.add_function(wrap_pyfunction!(info, m)?)?;
    m.add_function(wrap_pyfunction!(run, m)?)?;
    m.add_function(wrap_pyfunction!(run_to_files, m)?)?;
    m.add_function(wrap_pyfunction!(compute, m)?)?;
    m.add_function(wrap_pyfunction!(write_geotiff, m)?)?;
    m.add_function(wrap_pyfunction!(utm_to_lonlat, m)?)?;
    m.add_function(wrap_pyfunction!(lonlat_to_utm, m)?)?;
    m.add_function(wrap_pyfunction!(colourize, m)?)?;
    m.add_function(wrap_pyfunction!(search, m)?)?;
    m.add_function(wrap_pyfunction!(parse_item, m)?)?;
    m.add("DEFAULT_STAC_API", stac::DEFAULT_API)?;
    m.add("DEFAULT_STAC_COLLECTION", stac::DEFAULT_COLLECTION)?;
    m.add_function(wrap_pyfunction!(write_png, m)?)?;
    Ok(())
}
