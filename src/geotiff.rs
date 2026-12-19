//! Minimal GeoTIFF writer: north-up projected grids (EPSG code), several bands of one type,
//! deflate compression (floating point predictor for f32/f64), strips compressed in
//! parallel. Band descriptions and the no-data value use GDAL's TIFF tags, so GDAL, rasterio,
//! QGIS etc. show them.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use flate2::write::ZlibEncoder;
use flate2::Compression;
use rayon::prelude::*;

use crate::safe::GeoRef;

/// Band data; all bands of a file have the same type.
#[derive(Clone, Copy)]
pub enum Band<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
    U8(&'a [u8]),
}

impl Band<'_> {
    fn len(&self) -> usize {
        match self {
            Band::F32(v) => v.len(),
            Band::F64(v) => v.len(),
            Band::U8(v) => v.len(),
        }
    }
    /// Bytes per value; 0 is never used.
    fn bytes(&self) -> usize {
        match self {
            Band::F32(_) => 4,
            Band::F64(_) => 8,
            Band::U8(_) => 1,
        }
    }
}

const ROWS_PER_STRIP: usize = 32;

/// Writes `bands` (each `georef.width * georef.height` values, row-major) to a GeoTIFF.
/// `descriptions` are the band names; `metadata` are dataset-level (name, value) items;
/// `nodata` is written as GDAL_NODATA (e.g. "nan").
pub fn write(path: &Path, georef: &GeoRef, bands: &[Band], descriptions: &[&str], metadata: &[(&str, String)], nodata: Option<&str>) -> Result<(), String> {
    let (w, h) = (georef.width, georef.height);
    if bands.is_empty() || bands.iter().any(|b| b.len() != w * h || b.bytes() != bands[0].bytes()) {
        return Err("GeoTIFF: bands must all have width x height values of one type".into());
    }
    let bytes_per = bands[0].bytes();
    let float = bytes_per > 1;
    let nstrips = h.div_ceil(ROWS_PER_STRIP);

    // compress all strips of all bands (planar layout: band 0 strips, then band 1, ...)
    let jobs: Vec<(usize, usize)> = (0..bands.len()).flat_map(|b| (0..nstrips).map(move |s| (b, s))).collect();
    let strips: Vec<Vec<u8>> = jobs
        .par_iter()
        .map(|&(b, s)| {
            let (r0, r1) = (s * ROWS_PER_STRIP, ((s + 1) * ROWS_PER_STRIP).min(h));
            let mut raw = Vec::with_capacity((r1 - r0) * w * bytes_per);
            match bands[b] {
                Band::F32(v) => {
                    for r in r0..r1 {
                        fp_predict(v[r * w..(r + 1) * w].iter().map(|x| x.to_bits().to_be_bytes()), w, &mut raw);
                    }
                }
                Band::F64(v) => {
                    for r in r0..r1 {
                        fp_predict(v[r * w..(r + 1) * w].iter().map(|x| x.to_bits().to_be_bytes()), w, &mut raw);
                    }
                }
                Band::U8(v) => {
                    for r in r0..r1 {
                        let mut row = v[r * w..(r + 1) * w].to_vec();
                        for i in (1..w).rev() {
                            row[i] = row[i].wrapping_sub(row[i - 1]);
                        }
                        raw.extend_from_slice(&row);
                    }
                }
            }
            let mut z = ZlibEncoder::new(Vec::with_capacity(raw.len() / 3), Compression::fast());
            z.write_all(&raw).expect("in-memory compression");
            z.finish().expect("in-memory compression")
        })
        .collect();

    let data_len: u64 = 8 + strips.iter().map(|s| s.len() as u64).sum::<u64>();
    if data_len > u32::MAX as u64 - 1_000_000 {
        return Err("GeoTIFF: output larger than 4 GB".into());
    }

    // --- tags
    let spp = bands.len() as u32;
    let mut offsets = Vec::with_capacity(strips.len());
    let mut pos = 8u32;
    for s in &strips {
        offsets.push(pos);
        pos += s.len() as u32;
    }
    let counts: Vec<u32> = strips.iter().map(|s| s.len() as u32).collect();
    let mut gdal_md = String::from("<GDALMetadata>\n");
    for (k, v) in metadata {
        gdal_md += &format!("  <Item name=\"{}\">{}</Item>\n", xml_escape(k), xml_escape(v));
    }
    for (i, d) in descriptions.iter().enumerate() {
        gdal_md += &format!("  <Item name=\"DESCRIPTION\" sample=\"{i}\" role=\"description\">{}</Item>\n", xml_escape(d));
    }
    gdal_md += "</GDALMetadata>\0";
    let geokeys: Vec<u16> = vec![
        1, 1, 0, 3, // version 1.1.0, 3 keys
        1024, 0, 1, 1, // GTModelType = projected
        1025, 0, 1, 1, // GTRasterType = PixelIsArea
        3072, 0, 1, georef.epsg as u16, // ProjectedCSType
    ];
    let mut tags: Vec<(u16, Value)> = vec![
        (256, Value::Long(vec![w as u32])),
        (257, Value::Long(vec![h as u32])),
        (258, Value::Short(vec![8 * bytes_per as u16; spp as usize])),
        (259, Value::Short(vec![8])), // deflate
        (262, Value::Short(vec![1])), // min-is-black
        (273, Value::Long(offsets)),
        (277, Value::Short(vec![spp as u16])),
        (278, Value::Long(vec![ROWS_PER_STRIP as u32])),
        (279, Value::Long(counts)),
        (284, Value::Short(vec![2])),                          // planar
        (317, Value::Short(vec![if float { 3 } else { 2 }])), // predictor
        (339, Value::Short(vec![if float { 3 } else { 1 }; spp as usize])),
        (33550, Value::Double(vec![georef.xdim, -georef.ydim, 0.0])),
        (33922, Value::Double(vec![0.0, 0.0, 0.0, georef.ulx, georef.uly, 0.0])),
        (34735, Value::Short(geokeys)),
        (42112, Value::Ascii(gdal_md.into_bytes())),
    ];
    if spp > 1 {
        tags.push((338, Value::Short(vec![0; spp as usize - 1]))); // extra samples: unspecified
    }
    if let Some(nd) = nodata {
        tags.push((42113, Value::Ascii(format!("{nd}\0").into_bytes())));
    }
    tags.sort_by_key(|t| t.0);

    // --- layout: header, strips, IFD, out-of-line values
    let ifd_pos = pos + (pos & 1);
    let ifd_len = 2 + 12 * tags.len() as u32 + 4;
    let mut extra: Vec<u8> = Vec::new();
    let mut ifd: Vec<u8> = Vec::with_capacity(ifd_len as usize);
    ifd.extend_from_slice(&(tags.len() as u16).to_le_bytes());
    for (tag, v) in &tags {
        let (typ, count, bytes) = v.encode();
        ifd.extend_from_slice(&tag.to_le_bytes());
        ifd.extend_from_slice(&typ.to_le_bytes());
        ifd.extend_from_slice(&count.to_le_bytes());
        if bytes.len() <= 4 {
            let mut b = bytes.clone();
            b.resize(4, 0);
            ifd.extend_from_slice(&b);
        } else {
            let off = ifd_pos + ifd_len + extra.len() as u32;
            ifd.extend_from_slice(&off.to_le_bytes());
            extra.extend_from_slice(&bytes);
            if extra.len() & 1 == 1 {
                extra.push(0);
            }
        }
    }
    ifd.extend_from_slice(&0u32.to_le_bytes());

    let f = File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = BufWriter::with_capacity(1 << 20, f);
    let io = |e: std::io::Error| format!("{}: {e}", path.display());
    out.write_all(b"II*\0").map_err(io)?;
    out.write_all(&ifd_pos.to_le_bytes()).map_err(io)?;
    for s in &strips {
        out.write_all(s).map_err(io)?;
    }
    if pos & 1 == 1 {
        out.write_all(&[0]).map_err(io)?;
    }
    out.write_all(&ifd).map_err(io)?;
    out.write_all(&extra).map_err(io)?;
    out.flush().map_err(io)
}

/// Floating point predictor (TIFF Technical Note 3) of one row: byte planes, most significant
/// first, then horizontal differencing of the bytes. Appends the row to `out`.
fn fp_predict<const N: usize>(values: impl Iterator<Item = [u8; N]>, w: usize, out: &mut Vec<u8>) {
    let mut row = vec![0u8; w * N];
    for (i, be) in values.enumerate() {
        for k in 0..N {
            row[k * w + i] = be[k];
        }
    }
    for i in (1..row.len()).rev() {
        row[i] = row[i].wrapping_sub(row[i - 1]);
    }
    out.extend_from_slice(&row);
}

enum Value {
    Short(Vec<u16>),
    Long(Vec<u32>),
    Double(Vec<f64>),
    Ascii(Vec<u8>),
}

impl Value {
    fn encode(&self) -> (u16, u32, Vec<u8>) {
        match self {
            Value::Short(v) => (3, v.len() as u32, v.iter().flat_map(|x| x.to_le_bytes()).collect()),
            Value::Long(v) => (4, v.len() as u32, v.iter().flat_map(|x| x.to_le_bytes()).collect()),
            Value::Double(v) => (12, v.len() as u32, v.iter().flat_map(|x| x.to_le_bytes()).collect()),
            Value::Ascii(v) => (2, v.len() as u32, v.clone()),
        }
    }
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}
