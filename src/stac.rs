//! Sentinel-2 L2A from a STAC catalogue (default: Element 84's Earth Search on AWS, free, no
//! account): search scenes, and read just the needed window of each band from its
//! cloud-optimized GeoTIFFs, with the angles from the scene's MTD_TL.xml.
//!
//! The bands are the same data as in the .SAFE products (converted losslessly to COG). One
//! difference: the catalogue has B02, B03, B04, B08 only at 10 m, so for the 20 m networks B03
//! and B04 are made by averaging 2 x 2 pixels of the 10 m bands (the .SAFE R20m files are made by
//! ESA's processor; values agree closely, not to the last digit). At 10 m the inputs are identical.

use serde_json::Value;

use crate::angles::AngleGrids;
use crate::cog::Cog;
use crate::http;
use crate::safe::{Bands, GeoRef, ProductInfo, Window};
use crate::Resolution;

pub const DEFAULT_API: &str = "https://earth-search.aws.element84.com/v1";
pub const DEFAULT_COLLECTION: &str = "sentinel-2-c1-l2a";

/// Asset keys of each band in Earth Search, plus common alternatives.
fn asset_keys(band: &str) -> &'static [&'static str] {
    match band {
        "B02" => &["blue", "B02", "b02"],
        "B03" => &["green", "B03", "b03"],
        "B04" => &["red", "B04", "b04"],
        "B05" => &["rededge1", "B05", "b05"],
        "B06" => &["rededge2", "B06", "b06"],
        "B07" => &["rededge3", "B07", "b07"],
        "B08" => &["nir", "B08", "b08"],
        "B8A" => &["nir08", "B8A", "b8a"],
        "B11" => &["swir16", "B11", "b11"],
        "B12" => &["swir22", "B12", "b12"],
        "SCL" => &["scl", "SCL"],
        _ => &[],
    }
}

/// One scene of the catalogue.
#[derive(Clone, Debug)]
pub struct StacItem {
    pub id: String,
    pub collection: Option<String>,
    /// ISO 8601 acquisition time.
    pub datetime: String,
    pub tile: Option<String>,
    pub platform: Option<String>,
    pub cloud_cover: Option<f64>,
    pub processing_baseline: Option<String>,
    pub epsg: Option<u32>,
    /// Footprint polygon(s) in lon/lat (outer rings).
    pub footprint: Vec<Vec<(f64, f64)>>,
    /// The item's own URL (or file), used to resolve relative asset hrefs.
    pub self_href: Option<String>,
    /// The item as JSON text.
    pub json: String,
    value: Value,
}

impl StacItem {
    pub fn from_json(text: &str, origin: Option<&str>) -> Result<StacItem, String> {
        let v: Value = serde_json::from_str(text).map_err(|e| format!("STAC item: {e}"))?;
        if v.get("type").and_then(Value::as_str) != Some("Feature") {
            return Err("not a STAC item (GeoJSON Feature)".into());
        }
        let p = &v["properties"];
        let s = |k: &str| p.get(k).and_then(Value::as_str).map(str::to_string);
        let id = v.get("id").and_then(Value::as_str).ok_or("STAC item without id")?.to_string();
        let tile = match (p.get("mgrs:utm_zone").and_then(Value::as_u64), s("mgrs:latitude_band"), s("mgrs:grid_square")) {
            (Some(z), Some(b), Some(g)) => Some(format!("T{z:02}{b}{g}")),
            _ => s("s2:tile_id").and_then(|t| t.split('_').find(|x| x.len() == 6 && x.starts_with('T')).map(str::to_string)).or_else(|| id.split('_').find(|x| x.len() == 6 && x.starts_with('T')).map(str::to_string)),
        };
        let epsg = p.get("proj:epsg").and_then(Value::as_u64).map(|e| e as u32).or_else(|| s("proj:code").and_then(|c| c.strip_prefix("EPSG:").and_then(|e| e.parse().ok())));
        let mut footprint = Vec::new();
        let ring = |r: &Value| -> Vec<(f64, f64)> { r.as_array().map(|a| a.iter().filter_map(|pt| Some((pt.get(0)?.as_f64()?, pt.get(1)?.as_f64()?))).collect()).unwrap_or_default() };
        match v["geometry"]["type"].as_str() {
            Some("Polygon") => footprint.push(ring(&v["geometry"]["coordinates"][0])),
            Some("MultiPolygon") => {
                for poly in v["geometry"]["coordinates"].as_array().into_iter().flatten() {
                    footprint.push(ring(&poly[0]));
                }
            }
            _ => {}
        }
        let self_href = v["links"].as_array().and_then(|ls| ls.iter().find(|l| l["rel"] == "self").and_then(|l| l["href"].as_str().map(str::to_string))).or_else(|| origin.map(str::to_string));
        Ok(StacItem {
            id,
            collection: v.get("collection").and_then(Value::as_str).map(str::to_string),
            datetime: s("datetime").unwrap_or_default(),
            tile,
            platform: s("platform"),
            cloud_cover: p.get("eo:cloud_cover").and_then(Value::as_f64),
            processing_baseline: s("s2:processing_baseline").or_else(|| s("processing:version")),
            epsg,
            footprint,
            self_href,
            json: text.to_string(),
            value: v,
        })
    }

    /// Loads an item from a URL or a local .json file.
    pub fn load(href: &str) -> Result<StacItem, String> {
        let b = http::get(href)?;
        StacItem::from_json(std::str::from_utf8(&b).map_err(|_| format!("{href}: not UTF-8"))?, Some(href))
    }

    /// Loads an item by id from a STAC API.
    pub fn by_id(api: &str, collection: &str, id: &str) -> Result<StacItem, String> {
        StacItem::load(&format!("{}/collections/{collection}/items/{id}", api.trim_end_matches('/')))
    }

    /// Fraction (0..1) of a lon/lat box inside the footprint (sampled on a 21 x 21 grid).
    pub fn coverage(&self, bbox: [f64; 4]) -> f64 {
        if self.footprint.is_empty() {
            return 1.0;
        }
        let n = 21;
        let mut inside = 0;
        for i in 0..n {
            for j in 0..n {
                let x = bbox[0] + (bbox[2] - bbox[0]) * i as f64 / (n - 1) as f64;
                let y = bbox[1] + (bbox[3] - bbox[1]) * j as f64 / (n - 1) as f64;
                if self.footprint.iter().any(|r| point_in_ring(x, y, r)) {
                    inside += 1;
                }
            }
        }
        inside as f64 / (n * n) as f64
    }

    fn asset(&self, keys: &[&str]) -> Option<&Value> {
        let a = self.value.get("assets")?;
        keys.iter().find_map(|k| a.get(*k).filter(|x| x["href"].is_string() && !x["type"].as_str().unwrap_or("").contains("jp2")))
    }

    fn href(&self, asset: &Value) -> Result<String, String> {
        let h = asset["href"].as_str().ok_or("asset without href")?;
        let h = if let Some(rest) = h.strip_prefix("s3://") {
            // public bucket: https form (requester-pays buckets need credentials and are not supported)
            let (bucket, key) = rest.split_once('/').unwrap_or((rest, ""));
            format!("https://{bucket}.s3.amazonaws.com/{key}")
        } else {
            h.to_string()
        };
        Ok(match &self.self_href {
            Some(base) => http::resolve(base, &h),
            None => h,
        })
    }

    /// Scale and offset of a band asset (reflectance = DN * scale + offset), if the item has them.
    fn scale_offset(asset: &Value) -> (Option<f64>, Option<f64>) {
        let b = asset.get("raster:bands").or_else(|| asset.get("bands")).and_then(|b| b.get(0));
        let pick = |names: &[&str]| -> Option<f64> {
            names.iter().find_map(|n| b.and_then(|b| b.get(*n)).and_then(Value::as_f64).or_else(|| asset.get(*n).and_then(Value::as_f64)))
        };
        (pick(&["scale", "raster:scale"]), pick(&["offset", "raster:offset"]))
    }
}

fn point_in_ring(x: f64, y: f64, r: &[(f64, f64)]) -> bool {
    let mut inside = false;
    let n = r.len();
    if n < 3 {
        return false;
    }
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = r[i];
        let (xj, yj) = r[j];
        if (yi > y) != (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// What to search for.
#[derive(Clone, Debug)]
pub struct Search {
    pub api: String,
    pub collection: String,
    /// lon_min, lat_min, lon_max, lat_max
    pub bbox: [f64; 4],
    /// "2024-05-01/2024-09-30", "2024-06-15", or open ranges like "2024-05-01/.."
    pub datetime: String,
    pub max_cloud: Option<f64>,
    /// Maximum number of items to fetch from the API.
    pub limit: usize,
}

impl Search {
    pub fn new(bbox: [f64; 4], datetime: &str) -> Search {
        Search { api: DEFAULT_API.into(), collection: DEFAULT_COLLECTION.into(), bbox, datetime: datetime.to_string(), max_cloud: None, limit: 500 }
    }
}

/// Normalises "2024-05-01/2024-09-30" into RFC 3339 (full days, UTC).
fn rfc3339_interval(dt: &str) -> String {
    let fix = |s: &str, end: bool| -> String {
        let s = s.trim();
        if s.is_empty() || s == ".." {
            "..".into()
        } else if s.len() == 10 {
            format!("{s}T{}Z", if end { "23:59:59" } else { "00:00:00" })
        } else {
            s.to_string()
        }
    };
    match dt.split_once('/') {
        Some((a, b)) => format!("{}/{}", fix(a, false), fix(b, true)),
        None if dt.trim().len() == 10 => format!("{}/{}", fix(dt, false), fix(dt, true)),
        None => dt.trim().to_string(),
    }
}

/// Searches the catalogue; results sorted by time. Pages through the API's `next` links.
pub fn search(q: &Search) -> Result<Vec<StacItem>, String> {
    let url = format!("{}/search", q.api.trim_end_matches('/'));
    let page = q.limit.clamp(1, 100);
    let mut body = serde_json::json!({
        "collections": [q.collection],
        "bbox": q.bbox,
        "datetime": rfc3339_interval(&q.datetime),
        "limit": page,
    });
    if let Some(c) = q.max_cloud {
        body["query"] = serde_json::json!({ "eo:cloud_cover": { "lte": c } });
    }
    let mut items = Vec::new();
    let mut req: Option<(String, Option<Value>)> = Some((url.clone(), Some(body)));
    let mut pages = 0;
    while let Some((u, b)) = req.take() {
        let resp = match &b {
            Some(b) => http::post_json(&u, &b.to_string())?,
            None => http::get(&u)?,
        };
        let v: Value = serde_json::from_slice(&resp).map_err(|e| format!("{u}: not a STAC response ({e})"))?;
        for f in v["features"].as_array().into_iter().flatten() {
            let mut it = StacItem::from_json(&f.to_string(), None)?;
            if it.self_href.is_none() {
                it.self_href = Some(format!("{}/collections/{}/items/{}", q.api.trim_end_matches('/'), q.collection, it.id));
            }
            if q.max_cloud.is_none_or(|c| it.cloud_cover.is_none_or(|cc| cc <= c)) {
                items.push(it);
            }
        }
        pages += 1;
        if items.len() >= q.limit || pages > 200 {
            break;
        }
        if let Some(next) = v["links"].as_array().and_then(|ls| ls.iter().find(|l| l["rel"] == "next")) {
            let href = next["href"].as_str().unwrap_or(&url).to_string();
            let method = next["method"].as_str().unwrap_or("GET");
            if method.eq_ignore_ascii_case("POST") {
                let mut nb = next.get("body").cloned().unwrap_or(Value::Null);
                if next.get("merge").and_then(Value::as_bool) == Some(true) || nb.is_null() {
                    // merge into the previous body
                    let mut prev = b.unwrap_or(Value::Null);
                    if let (Some(p), Some(n)) = (prev.as_object_mut(), nb.as_object()) {
                        for (k, val) in n {
                            p.insert(k.clone(), val.clone());
                        }
                    }
                    nb = prev;
                }
                req = Some((href, Some(nb)));
            } else {
                req = Some((href, None));
            }
        }
    }
    items.truncate(q.limit);
    items.sort_by(|a, b| a.datetime.cmp(&b.datetime).then(a.id.cmp(&b.id)));
    Ok(items)
}

/// For every acquisition day, the item covering the box best (ties: less cloud).
/// Neighbouring tiles overlap, so a box is often in two or three items of the same pass.
pub fn best_per_day(items: Vec<StacItem>, bbox: [f64; 4]) -> Vec<StacItem> {
    let mut out: Vec<(StacItem, f64)> = Vec::new();
    for it in items {
        let cov = it.coverage(bbox);
        if cov <= 0.0 {
            continue;
        }
        let day = it.datetime.get(..10).unwrap_or("").to_string();
        match out.iter_mut().find(|(o, _)| o.datetime.get(..10) == Some(day.as_str())) {
            Some((o, oc)) => {
                let better = cov > *oc + 1e-9 || ((cov - *oc).abs() <= 1e-9 && it.cloud_cover.unwrap_or(100.0) < o.cloud_cover.unwrap_or(100.0));
                if better {
                    *o = it;
                    *oc = cov;
                }
            }
            None => out.push((it, cov)),
        }
    }
    out.into_iter().map(|(i, _)| i).collect()
}

/// A scene opened from the catalogue: metadata read, bands not yet.
pub struct RemoteProduct {
    pub item: StacItem,
    pub info: ProductInfo,
    pub angles_23: [Vec<f64>; 4],
    tile_xml: String,
    /// reflectance = (DN + offsets[band]) * scale, per band id
    band_radiometry: Vec<(String, f64, f64)>,
    pub radiometry_note: String,
}

impl RemoteProduct {
    pub fn open(item: StacItem) -> Result<RemoteProduct, String> {
        let meta = item.asset(&["granule_metadata", "metadata", "MTD_TL"]).ok_or_else(|| format!("{}: no granule_metadata (MTD_TL.xml) asset", item.id))?;
        let href = item.href(meta)?;
        let tile_xml = String::from_utf8(http::get(&href)?).map_err(|_| format!("{href}: not UTF-8"))?;
        let angles_23 = crate::safe::parse_angles(&tile_xml)?;
        // file stem like the .SAFE band files: tile + datatake time, taken from the id
        // (S2B_T34UCF_20230823T095559_L2A -> T34UCF_20230823T095559); `datetime` can differ
        let stem = if looks_like_item_id(&item.id) {
            let p: Vec<&str> = item.id.split('_').collect();
            format!("{}_{}", p[1], p[2])
        } else {
            let t = item.tile.clone().unwrap_or_else(|| "T00XXX".into());
            let d: String = item.datetime.chars().filter(|c| c.is_ascii_digit() || *c == 'T').take(15).collect();
            format!("{t}_{d}")
        };
        let info = ProductInfo {
            name: item.id.clone(),
            tile: item.tile.clone(),
            spacecraft: item.platform.as_ref().map(|p| match p.to_ascii_lowercase().strip_prefix("sentinel-2") {
                Some(unit) => format!("Sentinel-2{}", unit.to_uppercase()),
                None => p.clone(),
            }),
            sensing_time: Some(item.datetime.clone()),
            cloud_cover: item.cloud_cover,
            stem,
        };
        // radiometry from the assets' raster:bands; otherwise the processing-baseline rule
        let pb_offset = match item.processing_baseline.as_deref().and_then(|p| p.split('.').next()?.parse::<u32>().ok()) {
            Some(major) if major < 4 => 0.0,
            _ => -1000.0,
        };
        let mut band_radiometry = Vec::new();
        let mut from_meta = true;
        for b in ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"] {
            if let Some(a) = item.asset(asset_keys(b)) {
                match StacItem::scale_offset(a) {
                    (Some(s), o) if s > 0.0 => {
                        // DN offset; -0.1 / 0.0001 is -1000 up to rounding: snap to whole DNs
                        let off = o.unwrap_or(0.0) / s;
                        let off = if (off - off.round()).abs() < 1e-6 { off.round() } else { off };
                        band_radiometry.push((b.to_string(), off, s))
                    }
                    _ => {
                        from_meta = false;
                        band_radiometry.push((b.to_string(), pb_offset, 1e-4));
                    }
                }
            }
        }
        let o = band_radiometry.iter().find(|(b, _, _)| b == "B8A" || b == "B08").map(|x| x.1).unwrap_or(pb_offset);
        let radiometry_note = if from_meta { format!("{o} (STAC raster:bands scale/offset)") } else { format!("{o} (processing baseline {})", item.processing_baseline.as_deref().unwrap_or("?")) };
        Ok(RemoteProduct { item, info, angles_23, tile_xml, band_radiometry, radiometry_note })
    }

    pub fn angle_grids(&self) -> AngleGrids {
        let [a, b, c, d] = &self.angles_23;
        AngleGrids::from_mtd_23x23(a, b, c, d)
    }

    pub fn georef(&self, metres: u32) -> Result<GeoRef, String> {
        crate::safe::parse_georef(&self.tile_xml, metres)
    }

    /// (offset in DN, scale) of a band.
    pub fn radiometry(&self, band: &str) -> (f64, f64) {
        self.band_radiometry.iter().find(|(b, _, _)| b == band).map(|x| (x.1, x.2)).unwrap_or((-1000.0, 1e-4))
    }

    fn cog(&self, band: &str) -> Result<Cog, String> {
        let a = self.item.asset(asset_keys(band)).ok_or_else(|| format!("{}: no asset for band {band}", self.item.id))?;
        Cog::open(&self.item.href(a)?)
    }

    /// Reads one band on the grid of `metres` (10 or 20) for `window` of that grid.
    /// 10 m bands asked for at 20 m are averaged over 2 x 2 pixels (0 = no data if any is 0).
    fn read_band(&self, band: &str, metres: u32, window: Window) -> Result<Vec<u16>, String> {
        let cog = self.cog(band)?;
        let tile = self.georef(metres)?;
        let f = (cog.width as f64 / tile.width as f64).round() as usize;
        if f <= 1 {
            if (cog.width, cog.height) != (tile.width, tile.height) {
                return Err(format!("{}: {} x {} pixels, the {metres} m grid has {} x {}", cog.href, cog.width, cog.height, tile.width, tile.height));
            }
            if let Some(g) = &cog.georef {
                if (g.ulx - tile.ulx).abs() > 0.5 || (g.uly - tile.uly).abs() > 0.5 {
                    return Err(format!("{}: grid origin {} {} differs from MTD_TL.xml {} {}", cog.href, g.ulx, g.uly, tile.ulx, tile.uly));
                }
            }
            return cog.read_window(window);
        }
        if f != 2 || cog.width != tile.width * 2 {
            return Err(format!("{}: {} pixels wide, cannot put it on the {metres} m grid ({} pixels)", cog.href, cog.width, tile.width));
        }
        let w2 = Window { col0: window.col0 * 2, row0: window.row0 * 2, col1: window.col1 * 2, row1: window.row1 * 2 };
        let fine = cog.read_window(w2)?;
        let (w, h, fw) = (window.width(), window.height(), w2.width());
        let mut out = vec![0u16; w * h];
        for j in 0..h {
            for i in 0..w {
                let p = |dy: usize, dx: usize| fine[(2 * j + dy) * fw + 2 * i + dx] as u32;
                let q = [p(0, 0), p(0, 1), p(1, 0), p(1, 1)];
                out[j * w + i] = if q.contains(&0) { 0 } else { ((q.iter().sum::<u32>() + 2) / 4) as u16 };
            }
        }
        Ok(out)
    }

    /// The SL2P bands of `resolution` for `window` (the full tile if None), read in parallel.
    pub fn read_bands(&self, resolution: Resolution, window: Option<Window>) -> Result<Bands, String> {
        use rayon::prelude::*;
        let m = if resolution == Resolution::S2_20m { 20 } else { 10 };
        let tile = self.georef(m)?;
        let window = window.unwrap_or(Window { col0: 0, row0: 0, col1: tile.width, row1: tile.height });
        window.check(tile.width, tile.height)?;
        let names = resolution.bands();
        let data = names.par_iter().map(|b| self.read_band(b, m, window)).collect::<Result<Vec<_>, _>>()?;
        let files = names.iter().map(|b| self.item.asset(asset_keys(b)).and_then(|a| self.item.href(a).ok()).unwrap_or_default()).collect();
        Ok(Bands { resolution, georef: tile.window(&window), tile, window, data, files })
    }

    /// Scene classification on the grid of `resolution` for `window` of that grid.
    pub fn read_scl(&self, resolution: Resolution, window: Option<Window>) -> Result<Vec<u8>, String> {
        let m = if resolution == Resolution::S2_20m { 20 } else { 10 };
        let tile = self.georef(m)?;
        let w = window.unwrap_or(Window { col0: 0, row0: 0, col1: tile.width, row1: tile.height });
        let cog = self.cog("SCL")?;
        let f = 20 / m as usize;
        let t20 = self.georef(20)?;
        let w20 = Window { col0: w.col0 / f, row0: w.row0 / f, col1: w.col1.div_ceil(f).min(t20.width), row1: w.row1.div_ceil(f).min(t20.height) };
        let v = cog.read_window(w20)?;
        let sw = w20.width();
        let mut out = vec![0u8; w.width() * w.height()];
        for j in 0..w.height() {
            let sj = (w.row0 + j) / f - w20.row0;
            for i in 0..w.width() {
                out[j * w.width() + i] = v[sj * sw + (w.col0 + i) / f - w20.col0].min(255) as u8;
            }
        }
        Ok(out)
    }
}

/// Whether a string looks like an Earth Search Sentinel-2 L2A item id, e.g. S2B_T34UCF_20230823T095559_L2A.
pub fn looks_like_item_id(s: &str) -> bool {
    let p: Vec<&str> = s.split('_').collect();
    p.len() >= 4 && p[0].len() == 3 && p[0].starts_with("S2") && p[1].len() == 6 && p[1].starts_with('T') && p[2].len() == 15 && p.last() == Some(&"L2A")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helpers() {
        assert_eq!(rfc3339_interval("2024-05-01/2024-09-30"), "2024-05-01T00:00:00Z/2024-09-30T23:59:59Z");
        assert_eq!(rfc3339_interval("2024-06-15"), "2024-06-15T00:00:00Z/2024-06-15T23:59:59Z");
        assert_eq!(rfc3339_interval("2024-05-01/.."), "2024-05-01T00:00:00Z/..");
        assert!(looks_like_item_id("S2B_T34UCF_20230823T095559_L2A"));
        assert!(!looks_like_item_id("S2B_MSIL2A_20230823T095559_N0509_R122_T34UCF_20230823T124759.zip"));
        let sq = vec![(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0)];
        assert!(point_in_ring(0.5, 0.5, &sq) && !point_in_ring(1.5, 0.5, &sq));
    }
}
