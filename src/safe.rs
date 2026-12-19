//! Sentinel-2 Level-2A product reader: `.SAFE` folders or the `.zip` files they are delivered in.
//!
//! Reads what SL2P needs, the way SL2P-PYTHON's `read_s2` does:
//! * the surface reflectance bands of one resolution folder (`IMG_DATA/R20m` or `R10m`),
//! * the 23 x 23 sun and view angle grids of `MTD_TL.xml` (view angles of band B8, the detector
//!   grids merged; a cell is taken when zenith and azimuth are both given, the last one wins),
//! * the georeferencing (EPSG code, upper-left corner, pixel size) of `MTD_TL.xml`.
//!
//! In addition it reads the BOA offsets and quantification value of `MTD_MSIL2A.xml`, which
//! SL2P-PYTHON hard-codes (-1000, 10000; right only for processing baseline >= 04.00), the scene
//! classification (SCL) for cloud masking, and can decode just a window of the bands.
//! JPEG2000 is decoded with `openjp2`, a pure Rust port of OpenJPEG, exactly (lossless 16 bit).

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use rayon::prelude::*;

use crate::angles::AngleGrids;
use crate::Resolution;

/// Spectral band ids of the L2A metadata (`band_id` attributes), in order.
const BAND_IDS: [&str; 13] = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12"];

/// Scene classification classes masked by default: no data (0), saturated or defective (1),
/// cloud shadow (3), cloud medium (8) and high (9) probability, thin cirrus (10), snow/ice (11).
pub const DEFAULT_SCL_MASK: [u8; 7] = [0, 1, 3, 8, 9, 10, 11];

/// Georeferencing of a grid (north-up, projected).
#[derive(Clone, Debug, PartialEq)]
pub struct GeoRef {
    /// EPSG code of the projection, e.g. 32634 (WGS 84 / UTM 34N).
    pub epsg: u32,
    /// Map coordinates of the upper-left corner of the upper-left pixel.
    pub ulx: f64,
    pub uly: f64,
    /// Pixel size; `ydim` is negative (north-up).
    pub xdim: f64,
    pub ydim: f64,
    pub width: usize,
    pub height: usize,
}

impl GeoRef {
    /// The georeferencing of a pixel window of this grid.
    pub fn window(&self, w: &Window) -> GeoRef {
        GeoRef {
            ulx: self.ulx + w.col0 as f64 * self.xdim,
            uly: self.uly + w.row0 as f64 * self.ydim,
            width: w.width(),
            height: w.height(),
            ..self.clone()
        }
    }

    /// Smallest pixel window holding the lon/lat box (degrees, WGS 84), clipped to the grid.
    /// The box edges are followed point by point, since they are curved in UTM.
    pub fn window_for_lonlat(&self, lon_min: f64, lat_min: f64, lon_max: f64, lat_max: f64) -> Result<Window, String> {
        if !(lon_min < lon_max && lat_min < lat_max) {
            return Err(format!("bbox {lon_min},{lat_min},{lon_max},{lat_max}: needs lon_min < lon_max and lat_min < lat_max"));
        }
        let (mut x0, mut x1, mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
        let k = 32;
        for i in 0..=k {
            let t = i as f64 / k as f64;
            let lo = lon_min + t * (lon_max - lon_min);
            let la = lat_min + t * (lat_max - lat_min);
            for (lon, lat) in [(lo, lat_min), (lo, lat_max), (lon_min, la), (lon_max, la)] {
                let (e, n) = crate::utm::lonlat_to_utm(self.epsg, lon, lat)?;
                x0 = x0.min(e);
                x1 = x1.max(e);
                y0 = y0.min(n);
                y1 = y1.max(n);
            }
        }
        self.window_for_map(x0, y0, x1, y1)
    }

    /// Smallest pixel window holding the map-coordinate box (metres), clipped to the grid.
    pub fn window_for_map(&self, x0: f64, y0: f64, x1: f64, y1: f64) -> Result<Window, String> {
        let c0 = ((x0 - self.ulx) / self.xdim).floor().max(0.0);
        let c1 = ((x1 - self.ulx) / self.xdim).ceil().min(self.width as f64);
        let r0 = ((y1 - self.uly) / self.ydim).floor().max(0.0);
        let r1 = ((y0 - self.uly) / self.ydim).ceil().min(self.height as f64);
        if c1 <= c0 || r1 <= r0 {
            return Err("the requested area does not overlap the tile".into());
        }
        Ok(Window { col0: c0 as usize, row0: r0 as usize, col1: c1 as usize, row1: r1 as usize })
    }
}

/// A pixel window: columns `col0..col1`, rows `row0..row1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub col0: usize,
    pub row0: usize,
    pub col1: usize,
    pub row1: usize,
}

impl Window {
    pub fn width(&self) -> usize {
        self.col1 - self.col0
    }
    pub fn height(&self) -> usize {
        self.row1 - self.row0
    }
    /// Checks the window lies within a `width` x `height` grid and is not empty.
    pub fn check(&self, width: usize, height: usize) -> Result<(), String> {
        if self.col0 < self.col1 && self.row0 < self.row1 && self.col1 <= width && self.row1 <= height {
            Ok(())
        } else {
            Err(format!("window cols {}..{} rows {}..{} is empty or outside the {width} x {height} grid", self.col0, self.col1, self.row0, self.row1))
        }
    }
}

/// Radiometric metadata of `MTD_MSIL2A.xml`.
#[derive(Clone, Debug)]
pub struct Radiometry {
    pub processing_baseline: Option<String>,
    /// BOA_QUANTIFICATION_VALUE (10000).
    pub quantification: f64,
    /// BOA_ADD_OFFSET per band (`BAND_IDS` order); all 0 when the product has none (< 04.00).
    pub offsets: [f64; 13],
    /// Whether the offsets were found in the metadata.
    pub has_offsets: bool,
}

impl Radiometry {
    /// Offset of one band (e.g. "B8A").
    pub fn offset(&self, band: &str) -> Option<f64> {
        BAND_IDS.iter().position(|b| *b == band).map(|i| self.offsets[i])
    }
}

/// General product information (from the metadata; missing items are `None`).
#[derive(Clone, Debug, Default)]
pub struct ProductInfo {
    /// e.g. "S2B_MSIL2A_20230823T095559_N0509_R122_T34UCF_20230823T124759"
    pub name: String,
    /// e.g. "T34UCF"
    pub tile: Option<String>,
    /// e.g. "Sentinel-2B"
    pub spacecraft: Option<String>,
    /// Sensing start, e.g. "2023-08-23T09:55:59.024Z"
    pub sensing_time: Option<String>,
    /// Cloud cover of the tile in percent (Cloud_Coverage_Assessment).
    pub cloud_cover: Option<f64>,
    /// Stem of the band file names, e.g. "T34UCF_20230823T095559".
    pub stem: String,
}

/// Where the product's files are: a folder or a zip file.
enum Source {
    Dir(PathBuf),
    Zip { path: PathBuf, archive: Mutex<zip::ZipArchive<fs::File>>, prefix: String },
}

impl Source {
    /// Every file of the product, as '/'-separated paths relative to its root.
    fn list(&self) -> Result<Vec<String>, String> {
        match self {
            Source::Dir(root) => {
                let mut out = Vec::new();
                let mut stack = vec![(root.clone(), String::new(), 0)];
                while let Some((dir, rel, depth)) = stack.pop() {
                    let rd = fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
                    for e in rd.flatten() {
                        let name = e.file_name().to_string_lossy().into_owned();
                        let r = if rel.is_empty() { name } else { format!("{rel}/{name}") };
                        let p = e.path();
                        if p.is_dir() {
                            if depth < 6 {
                                stack.push((p, r, depth + 1));
                            }
                        } else {
                            out.push(r);
                        }
                    }
                }
                out.sort();
                Ok(out)
            }
            Source::Zip { archive, prefix, .. } => {
                let a = archive.lock().unwrap_or_else(|p| p.into_inner());
                let mut out: Vec<String> = a.file_names().filter_map(|n| n.strip_prefix(prefix.as_str())).filter(|n| !n.is_empty() && !n.ends_with('/')).map(str::to_string).collect();
                out.sort();
                Ok(out)
            }
        }
    }

    fn read(&self, rel: &str) -> Result<Vec<u8>, String> {
        match self {
            Source::Dir(root) => {
                let p = root.join(rel);
                fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))
            }
            Source::Zip { path, archive, prefix } => {
                let mut a = archive.lock().unwrap_or_else(|p| p.into_inner());
                let name = format!("{prefix}{rel}");
                let mut f = a.by_name(&name).map_err(|e| format!("{}: {name}: {e}", path.display()))?;
                let mut buf = Vec::with_capacity(f.size() as usize);
                f.read_to_end(&mut buf).map_err(|e| format!("{}: {name}: {e}", path.display()))?;
                Ok(buf)
            }
        }
    }

    fn describe(&self, rel: &str) -> String {
        match self {
            Source::Dir(root) => root.join(rel).display().to_string(),
            Source::Zip { path, prefix, .. } => format!("{}:{prefix}{rel}", path.display()),
        }
    }
}

/// An opened L2A product: metadata read, bands not read yet.
pub struct Product {
    source: Source,
    files: Vec<String>,
    /// Granule folder relative to the product root ("" when a granule folder was opened).
    granule: String,
    /// `None` when the product has no MTD_MSIL2A.xml (only a granule was given).
    pub radiometry: Option<Radiometry>,
    pub info: ProductInfo,
    /// [SZA, SAA, VZA, VAA], 23 x 23 each, row-major, NaN where not given.
    pub angles_23: [Vec<f64>; 4],
    tile_xml: String,
}

/// Bands of one resolution, read and ready for [`crate::Scene`].
pub struct Bands {
    pub resolution: Resolution,
    /// Georeferencing of the full tile at this resolution.
    pub tile: GeoRef,
    /// The window that was read (the full tile if none was asked for).
    pub window: Window,
    /// Georeferencing of the window.
    pub georef: GeoRef,
    /// One array per band of `resolution.bands()`, row-major, `window` sized.
    pub data: Vec<Vec<u16>>,
    pub files: Vec<String>,
}

impl Bands {
    /// A [`crate::Scene`] over these bands, placed in the tile.
    pub fn scene<'a>(&'a self, angles: &'a AngleGrids) -> crate::Scene<'a> {
        crate::Scene::new(self.georef.width, self.georef.height, self.data.iter().map(|b| b.as_slice()).collect(), angles).in_tile(self.tile.width, self.tile.height, self.window.col0, self.window.row0)
    }
}

fn metres(res: Resolution) -> u32 {
    match res {
        Resolution::S2_20m => 20,
        Resolution::S2_10m => 10,
    }
}

impl Product {
    /// Opens a product: its `.SAFE` folder, the `.zip` it was delivered in, its `MTD_MSIL2A.xml`,
    /// a granule folder (`GRANULE/L2A_...`), or a folder holding exactly one `.SAFE` folder.
    pub fn open(path: impl AsRef<Path>) -> Result<Product, String> {
        let path = path.as_ref();
        let is_zip = path.is_file() && path.extension().is_some_and(|e| e.eq_ignore_ascii_case("zip"));
        let source = if is_zip {
            let f = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let archive = zip::ZipArchive::new(f).map_err(|e| format!("{}: not a readable zip file ({e})", path.display()))?;
            let mut tl: Vec<&str> = archive.file_names().filter(|n| n.ends_with("MTD_TL.xml") && n.contains("GRANULE/")).collect();
            tl.sort_by_key(|n| n.len());
            let first = tl.first().ok_or_else(|| format!("{}: no GRANULE/*/MTD_TL.xml inside (is it a Sentinel-2 L2A product?)", path.display()))?;
            let prefix = first[..first.find("GRANULE/").unwrap()].to_string();
            Source::Zip { path: path.to_path_buf(), archive: Mutex::new(archive), prefix }
        } else {
            let mut p = path.to_path_buf();
            if p.is_file() {
                p = p.parent().map(Path::to_path_buf).unwrap_or_default();
            }
            if !p.is_dir() {
                return Err(format!("{}: no such product folder or zip file", path.display()));
            }
            if !p.join("GRANULE").is_dir() && !p.join("MTD_TL.xml").is_file() {
                let safes: Vec<PathBuf> = fs::read_dir(&p).map_err(|e| e.to_string())?.flatten().map(|e| e.path()).filter(|d| d.is_dir() && d.join("GRANULE").is_dir()).collect();
                if safes.len() == 1 {
                    p = safes[0].clone();
                }
            }
            Source::Dir(p)
        };
        let files = source.list()?;
        let mut granules: Vec<String> = files
            .iter()
            .filter_map(|f| f.strip_suffix("MTD_TL.xml"))
            .filter(|g| g.is_empty() || (g.starts_with("GRANULE/") && g.matches('/').count() == 2))
            .map(str::to_string)
            .collect();
        granules.sort();
        let granule = match granules.len() {
            0 => return Err(format!("{}: no GRANULE/*/MTD_TL.xml (is this a Sentinel-2 L2A product?)", path.display())),
            1 => granules.remove(0),
            n => return Err(format!("{}: {n} granules; open the granule folder to use", path.display())),
        };
        let tile_xml = String::from_utf8(source.read(&format!("{granule}MTD_TL.xml"))?).map_err(|_| "MTD_TL.xml is not UTF-8".to_string())?;
        let angles_23 = parse_angles(&tile_xml)?;
        let l2a = files.iter().find(|f| f.as_str() == "MTD_MSIL2A.xml").cloned();
        let (radiometry, l2a_xml) = match l2a {
            Some(f) => {
                let x = String::from_utf8(source.read(&f)?).map_err(|_| "MTD_MSIL2A.xml is not UTF-8".to_string())?;
                (Some(parse_radiometry(&x)?), Some(x))
            }
            None => (None, None),
        };
        if !files.iter().any(|f| f.starts_with(&format!("{granule}IMG_DATA/R20m/")) || f.starts_with(&format!("{granule}IMG_DATA/R10m/"))) {
            return Err(format!("{}: no IMG_DATA/R20m or R10m bands (only L2A products are supported, not L1C)", path.display()));
        }
        let info = product_info(path, &source, &files, &granule, &tile_xml, l2a_xml.as_deref());
        Ok(Product { source, files, granule, radiometry, info, angles_23, tile_xml })
    }

    /// Sun and view angle grids, prepared like SL2P-PYTHON (23 x 23 resized to 22 x 22).
    pub fn angle_grids(&self) -> AngleGrids {
        let [a, b, c, d] = &self.angles_23;
        AngleGrids::from_mtd_23x23(a, b, c, d)
    }

    /// Georeferencing of the full 10, 20 or 60 m grid, from MTD_TL.xml.
    pub fn georef(&self, metres: u32) -> Result<GeoRef, String> {
        parse_georef(&self.tile_xml, metres)
    }

    /// Product-relative path of a band file, e.g. ("B8A", 20) -> `GRANULE/.../IMG_DATA/R20m/T34UCF_..._B8A_20m.jp2`.
    pub fn band_file(&self, band: &str, metres: u32) -> Result<String, String> {
        let dir = format!("{}IMG_DATA/R{metres}m/", self.granule);
        let suffix = format!("_{band}_{metres}m.jp2");
        self.files
            .iter()
            .rfind(|f| f.starts_with(&dir) && !f[dir.len()..].contains('/') && f.ends_with(&suffix))
            .cloned()
            .ok_or_else(|| format!("{}: no *{suffix}", self.source.describe(&dir)))
    }

    /// Reads one band file, decoding only `window` if given. Returns (width, height, values).
    pub fn read_band(&self, band: &str, metres: u32, window: Option<Window>) -> Result<(usize, usize, Vec<u16>), String> {
        let f = self.band_file(band, metres)?;
        let bytes = self.source.read(&f)?;
        decode_jp2_u16(&bytes, window).map_err(|e| format!("{}: {e}", self.source.describe(&f)))
    }

    /// Reads and decodes the SL2P bands of `resolution` (all bands in parallel), optionally only
    /// a window of the tile.
    pub fn read_bands(&self, resolution: Resolution, window: Option<Window>) -> Result<Bands, String> {
        let m = metres(resolution);
        let tile = self.georef(m)?;
        let window = window.unwrap_or(Window { col0: 0, row0: 0, col1: tile.width, row1: tile.height });
        window.check(tile.width, tile.height)?;
        let files = resolution.bands().iter().map(|b| self.band_file(b, m)).collect::<Result<Vec<_>, _>>()?;
        // reading the compressed bytes is sequential (one zip handle); decoding is parallel
        let data = files
            .par_iter()
            .map(|f| {
                let bytes = self.source.read(f)?;
                let (w, h, v) = decode_jp2_u16(&bytes, Some(window)).map_err(|e| format!("{}: {e}", self.source.describe(f)))?;
                if (w, h) != (window.width(), window.height()) {
                    return Err(format!("{}: decoded {w} x {h} pixels, expected {} x {} (does it match MTD_TL.xml?)", self.source.describe(f), window.width(), window.height()));
                }
                Ok(v)
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Bands { resolution, georef: tile.window(&window), tile, window, data, files })
    }

    /// The scene classification (SCL, 20 m) on the grid of `resolution`, for `window` of that grid.
    /// At 10 m every SCL pixel covers 2 x 2 pixels.
    pub fn read_scl(&self, resolution: Resolution, window: Option<Window>) -> Result<Vec<u8>, String> {
        let m = metres(resolution);
        let tile = self.georef(m)?;
        let w = window.unwrap_or(Window { col0: 0, row0: 0, col1: tile.width, row1: tile.height });
        w.check(tile.width, tile.height)?;
        let f = 20 / m as usize; // 1 at 20 m, 2 at 10 m
        let t20 = self.georef(20)?;
        let w20 = Window { col0: w.col0 / f, row0: w.row0 / f, col1: w.col1.div_ceil(f).min(t20.width), row1: w.row1.div_ceil(f).min(t20.height) };
        let (sw, _sh, v) = self.read_band("SCL", 20, Some(w20))?;
        let mut out = vec![0u8; w.width() * w.height()];
        for j in 0..w.height() {
            let sj = (w.row0 + j) / f - w20.row0;
            for i in 0..w.width() {
                let si = (w.col0 + i) / f - w20.col0;
                out[j * w.width() + i] = v[sj * sw + si].min(255) as u8;
            }
        }
        Ok(out)
    }
}

/// Decodes a single-component JPEG2000 image to u16 (exact for unsigned data of <= 16 bits),
/// optionally only a window.
pub fn decode_jp2_u16(bytes: &[u8], window: Option<Window>) -> Result<(usize, usize, Vec<u16>), String> {
    let mut params = openjp2::DecodeParameters::default();
    if let Some(w) = window {
        params.decode_area = Some(openjp2::DecodeArea { start_x: w.col0 as u32, start_y: w.row0 as u32, end_x: w.col1 as u32, end_y: w.row1 as u32 });
    }
    let img = openjp2::Image::from_bytes_with(bytes, params).map_err(|e| format!("JPEG2000 decoding failed: {e:?}"))?;
    let comps = img.components();
    let c = comps.first().ok_or("no image component")?;
    if c.is_signed() || c.precision() > 16 {
        return Err(format!("{} {}-bit data, expected unsigned 16-bit", if c.is_signed() { "signed" } else { "unsigned" }, c.precision()));
    }
    let (w, h) = (c.width() as usize, c.height() as usize);
    let d = c.data().ok_or("no pixel data")?;
    if d.len() != w * h {
        return Err(format!("{} values for {w} x {h} pixels", d.len()));
    }
    Ok((w, h, d.iter().map(|&v| v as u16).collect()))
}

// ---------------------------------------------------------------- XML

fn doc(xml: &str) -> Result<roxmltree::Document<'_>, String> {
    roxmltree::Document::parse_with_options(xml, roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() }).map_err(|e| format!("XML: {e}"))
}

fn child<'a, 'i>(n: roxmltree::Node<'a, 'i>, name: &str) -> Option<roxmltree::Node<'a, 'i>> {
    n.children().find(|c| c.is_element() && c.tag_name().name() == name)
}

fn find_text<'a>(d: &'a roxmltree::Document, name: &str) -> Option<&'a str> {
    d.descendants().find(|n| n.is_element() && n.tag_name().name() == name).and_then(|n| n.text()).map(str::trim)
}

fn text_f64(n: roxmltree::Node, name: &str) -> Result<f64, String> {
    let t = child(n, name).and_then(|c| c.text()).ok_or_else(|| format!("MTD_TL.xml: <{name}> missing"))?;
    t.trim().parse().map_err(|_| format!("MTD_TL.xml: <{name}> = {t:?} is not a number"))
}

/// 23 x 23 grid of a `Values_List`, as SL2P-PYTHON: cell set when zenith and azimuth are not "NaN".
fn fill_grid(zen: &mut [f64], azi: &mut [f64], node: roxmltree::Node) -> Result<(), String> {
    let list = |which: &str| -> Result<Vec<Vec<String>>, String> {
        let vl = child(node, which).and_then(|z| child(z, "Values_List")).ok_or_else(|| format!("MTD_TL.xml: {which}/Values_List missing"))?;
        Ok(vl.children().filter(|c| c.is_element()).map(|r| r.text().unwrap_or("").split(' ').map(str::to_string).collect()).collect())
    };
    let (zl, al) = (list("Zenith")?, list("Azimuth")?);
    if zl.len() > 23 || al.len() < zl.len() {
        return Err(format!("MTD_TL.xml: angle grid of {} rows, expected 23", zl.len()));
    }
    for (r, (zr, ar)) in zl.iter().zip(&al).enumerate() {
        for (c, (z, a)) in zr.iter().zip(ar).enumerate() {
            if c >= 23 {
                return Err("MTD_TL.xml: angle grid wider than 23 columns".into());
            }
            if z != "NaN" && a != "NaN" {
                let p = |s: &str| s.parse::<f64>().map_err(|_| format!("MTD_TL.xml: angle {s:?} is not a number"));
                zen[r * 23 + c] = p(z)?;
                azi[r * 23 + c] = p(a)?;
            }
        }
    }
    Ok(())
}

fn geometric_info<'a, 'i>(d: &'a roxmltree::Document<'i>) -> Result<roxmltree::Node<'a, 'i>, String> {
    d.root_element().children().find(|c| c.is_element() && c.tag_name().name().ends_with("Geometric_Info")).ok_or_else(|| "MTD_TL.xml: Geometric_Info missing".to_string())
}

/// [SZA, SAA, VZA, VAA], 23 x 23 each, row-major, NaN where not given.
pub(crate) fn parse_angles(xml: &str) -> Result<[Vec<f64>; 4], String> {
    let d = doc(xml)?;
    let ta = child(geometric_info(&d)?, "Tile_Angles").ok_or("MTD_TL.xml: Tile_Angles missing")?;
    let mut g: [Vec<f64>; 4] = std::array::from_fn(|_| vec![f64::NAN; 23 * 23]);
    let [sza, saa, vza, vaa] = &mut g;
    let sun = child(ta, "Sun_Angles_Grid").ok_or("MTD_TL.xml: Sun_Angles_Grid missing")?;
    fill_grid(sza, saa, sun)?;
    let mut any = false;
    for v in ta.children().filter(|c| c.is_element() && c.tag_name().name() == "Viewing_Incidence_Angles_Grids") {
        if v.attribute("bandId").and_then(|b| b.trim().parse::<u32>().ok()) == Some(7) {
            fill_grid(vza, vaa, v)?;
            any = true;
        }
    }
    if !any {
        return Err("MTD_TL.xml: no viewing angle grid for band B8 (bandId 7)".into());
    }
    Ok(g)
}

pub(crate) fn parse_georef(xml: &str, metres: u32) -> Result<GeoRef, String> {
    let d = doc(xml)?;
    let tg = child(geometric_info(&d)?, "Tile_Geocoding").ok_or("MTD_TL.xml: Tile_Geocoding missing")?;
    let code = child(tg, "HORIZONTAL_CS_CODE").and_then(|c| c.text()).ok_or("MTD_TL.xml: HORIZONTAL_CS_CODE missing")?;
    let epsg = code.trim().strip_prefix("EPSG:").and_then(|s| s.parse().ok()).ok_or_else(|| format!("MTD_TL.xml: HORIZONTAL_CS_CODE {code:?}"))?;
    let res = metres.to_string();
    let pick = |name: &str| tg.children().find(|c| c.is_element() && c.tag_name().name() == name && c.attribute("resolution") == Some(res.as_str()));
    let size = pick("Size").ok_or_else(|| format!("MTD_TL.xml: no Size for {metres} m"))?;
    let pos = pick("Geoposition").ok_or_else(|| format!("MTD_TL.xml: no Geoposition for {metres} m"))?;
    Ok(GeoRef {
        epsg,
        ulx: text_f64(pos, "ULX")?,
        uly: text_f64(pos, "ULY")?,
        xdim: text_f64(pos, "XDIM")?,
        ydim: text_f64(pos, "YDIM")?,
        width: text_f64(size, "NCOLS")? as usize,
        height: text_f64(size, "NROWS")? as usize,
    })
}

fn parse_radiometry(xml: &str) -> Result<Radiometry, String> {
    let d = doc(xml)?;
    let processing_baseline = find_text(&d, "PROCESSING_BASELINE").map(str::to_string);
    // BOA_QUANTIFICATION_VALUE (current), L2A_BOA_QUANTIFICATION_VALUE (old Sen2Cor products)
    let quantification = ["BOA_QUANTIFICATION_VALUE", "L2A_BOA_QUANTIFICATION_VALUE"].iter().find_map(|t| find_text(&d, t).and_then(|t| t.parse::<f64>().ok())).unwrap_or(10000.0);
    let mut offsets = [0.0; 13];
    let mut has_offsets = false;
    for n in d.descendants().filter(|n| n.is_element() && n.tag_name().name() == "BOA_ADD_OFFSET") {
        let id: usize = n.attribute("band_id").and_then(|b| b.trim().parse().ok()).ok_or("MTD_MSIL2A.xml: BOA_ADD_OFFSET without band_id")?;
        let v: f64 = n.text().and_then(|t| t.trim().parse().ok()).ok_or("MTD_MSIL2A.xml: BOA_ADD_OFFSET is not a number")?;
        if id < 13 {
            offsets[id] = v;
            has_offsets = true;
        }
    }
    Ok(Radiometry { processing_baseline, quantification, offsets, has_offsets })
}

fn product_info(path: &Path, source: &Source, files: &[String], granule: &str, tile_xml: &str, l2a_xml: Option<&str>) -> ProductInfo {
    let mut info = ProductInfo::default();
    let base = match source {
        Source::Dir(root) => root.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        Source::Zip { prefix, .. } => {
            let p = prefix.trim_end_matches('/');
            if p.is_empty() {
                path.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
            } else {
                p.rsplit('/').next().unwrap_or(p).to_string()
            }
        }
    };
    info.name = base.trim_end_matches(".zip").trim_end_matches(".SAFE").to_string();
    if let Ok(d) = doc(tile_xml) {
        info.sensing_time = find_text(&d, "SENSING_TIME").map(str::to_string);
    }
    if let Some(Ok(d)) = l2a_xml.map(doc) {
        info.spacecraft = find_text(&d, "SPACECRAFT_NAME").map(str::to_string);
        info.cloud_cover = find_text(&d, "Cloud_Coverage_Assessment").and_then(|t| t.parse().ok());
        if info.sensing_time.is_none() {
            info.sensing_time = find_text(&d, "PRODUCT_START_TIME").map(str::to_string);
        }
    }
    // band file stem: "T34UCF_20230823T095559" of "T34UCF_20230823T095559_B03_20m.jp2"
    let img = format!("{granule}IMG_DATA/");
    info.stem = files
        .iter()
        .filter(|f| f.starts_with(&img) && f.ends_with(".jp2"))
        .find_map(|f| f.rsplit('/').next().and_then(|n| n.rsplitn(3, '_').nth(2)).map(str::to_string))
        .unwrap_or_else(|| "sl2p".into());
    info.tile = info.stem.split('_').next().filter(|t| t.len() == 6 && t.starts_with('T')).map(str::to_string);
    info
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn radiometry_and_grid() {
        let l2a = r#"<?xml version="1.0"?><a:L2A xmlns:a="x"><General_Info><Product_Info><PROCESSING_BASELINE>05.09</PROCESSING_BASELINE></Product_Info>
            <Product_Image_Characteristics><QUANTIFICATION_VALUES_LIST><BOA_QUANTIFICATION_VALUE unit="none">10000</BOA_QUANTIFICATION_VALUE></QUANTIFICATION_VALUES_LIST>
            <BOA_ADD_OFFSET_VALUES_LIST><BOA_ADD_OFFSET band_id="0">-1000</BOA_ADD_OFFSET><BOA_ADD_OFFSET band_id="8">-1000</BOA_ADD_OFFSET></BOA_ADD_OFFSET_VALUES_LIST>
            </Product_Image_Characteristics></General_Info></a:L2A>"#;
        let r = parse_radiometry(l2a).unwrap();
        assert_eq!(r.processing_baseline.as_deref(), Some("05.09"));
        assert_eq!((r.quantification, r.offset("B8A"), r.offset("B02"), r.has_offsets), (10000.0, Some(-1000.0), Some(0.0), true));
        let r = parse_radiometry("<x><PROCESSING_BASELINE>02.14</PROCESSING_BASELINE></x>").unwrap();
        assert!(!r.has_offsets && r.offsets.iter().all(|&o| o == 0.0));
    }

    #[test]
    fn windows() {
        let g = GeoRef { epsg: 32634, ulx: 300000.0, uly: 6100020.0, xdim: 20.0, ydim: -20.0, width: 5490, height: 5490 };
        let w = g.window_for_map(300010.0, 6000000.0, 300100.0, 6100020.0).unwrap();
        assert_eq!(w, Window { col0: 0, row0: 0, col1: 5, row1: 5001 });
        let gw = g.window(&Window { col0: 10, row0: 20, col1: 30, row1: 25 });
        assert_eq!((gw.ulx, gw.uly, gw.width, gw.height), (300200.0, 6099620.0, 20, 5));
        assert!(g.window_for_map(0.0, 0.0, 10.0, 10.0).is_err());
        // a 0.1 x 0.05 degree box around the tile centre: ~6.4 x 5.6 km
        let (lon, lat) = crate::utm::utm_to_lonlat(32634, 354900.0, 6045120.0).unwrap();
        let w = g.window_for_lonlat(lon - 0.05, lat - 0.025, lon + 0.05, lat + 0.025).unwrap();
        assert!(w.width() > 300 && w.width() < 350 && w.height() > 270 && w.height() < 300, "{w:?}");
    }
}
