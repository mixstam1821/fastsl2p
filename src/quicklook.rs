//! Colour quicklooks (PNG) of the variables: a colour scale per variable, transparent where
//! there is no value.

use std::io::Write;
use std::path::Path;

use flate2::write::ZlibEncoder;
use flate2::Compression;
use rayon::prelude::*;

use crate::Variable;

const GREENS: &[[u8; 3]] = &[[247, 244, 233], [217, 240, 163], [120, 198, 121], [35, 132, 67], [0, 69, 41]];
const BLUES: &[[u8; 3]] = &[[247, 251, 255], [198, 219, 239], [107, 174, 214], [33, 113, 181], [8, 48, 107]];
const GREYS: &[[u8; 3]] = &[[0, 0, 0], [255, 255, 255]];

/// Value range mapped to the colour scale of a variable's quicklook (values outside are clipped).
pub fn display_range(v: Variable) -> (f64, f64) {
    match v {
        Variable::Lai => (0.0, 6.0),
        Variable::Fapar | Variable::Fcover => (0.0, 1.0),
        Variable::Ccc => (0.0, 300.0),
        Variable::Cwc => (0.0, 0.3),
        Variable::Albedo => (0.0, 0.2),
    }
}

/// Colour scale of a variable, as anchor colours from low to high.
pub fn colour_scale(v: Variable) -> &'static [[u8; 3]] {
    match v {
        Variable::Cwc => BLUES,
        Variable::Albedo => GREYS,
        _ => GREENS,
    }
}

/// 256-entry colour table of a scale.
fn lut(anchors: &[[u8; 3]]) -> Vec<[u8; 3]> {
    (0..256)
        .map(|i| {
            let t = i as f64 / 255.0 * (anchors.len() - 1) as f64;
            let k = (t.floor() as usize).min(anchors.len() - 2);
            let f = t - k as f64;
            std::array::from_fn(|c| (anchors[k][c] as f64 * (1.0 - f) + anchors[k + 1][c] as f64 * f).round() as u8)
        })
        .collect()
}

/// RGBA pixels of a variable's estimate (NaN = transparent).
pub fn colourize(v: Variable, data: &[f32]) -> Vec<u8> {
    let table = lut(colour_scale(v));
    let (lo, hi) = display_range(v);
    let mut out = vec![0u8; data.len() * 4];
    out.par_chunks_mut(4 * 4096).zip(data.par_chunks(4096)).for_each(|(o, d)| {
        for (px, &x) in o.chunks_exact_mut(4).zip(d) {
            if x.is_finite() {
                let k = (((x as f64 - lo) / (hi - lo)).clamp(0.0, 1.0) * 255.0).round() as usize;
                px[..3].copy_from_slice(&table[k]);
                px[3] = 255;
            }
        }
    });
    out
}

/// Writes an RGBA8 PNG with optional text entries.
pub fn write_png(path: &Path, width: usize, height: usize, rgba: &[u8], text: &[(&str, String)]) -> Result<(), String> {
    if rgba.len() != width * height * 4 {
        return Err("PNG: wrong pixel count".into());
    }
    // filter "Sub" on every row, rows compressed as one zlib stream
    let mut raw = Vec::with_capacity(height * (1 + width * 4));
    for row in rgba.chunks_exact(width * 4) {
        raw.push(1u8);
        raw.extend_from_slice(&row[..4.min(row.len())]);
        for i in 4..row.len() {
            raw.push(row[i].wrapping_sub(row[i - 4]));
        }
    }
    let mut z = ZlibEncoder::new(Vec::new(), Compression::fast());
    z.write_all(&raw).map_err(|e| e.to_string())?;
    let idat = z.finish().map_err(|e| e.to_string())?;

    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&(width as u32).to_be_bytes());
    ihdr.extend_from_slice(&(height as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]); // 8 bit, RGBA
    chunk(&mut png, b"IHDR", &ihdr);
    for (k, v) in text {
        let mut t = k.as_bytes().to_vec();
        t.push(0);
        t.extend_from_slice(v.as_bytes());
        chunk(&mut png, b"tEXt", &t);
    }
    chunk(&mut png, b"IDAT", &idat);
    chunk(&mut png, b"IEND", &[]);
    std::fs::write(path, png).map_err(|e| format!("{}: {e}", path.display()))
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (n, t) in table.iter_mut().enumerate() {
        let mut c = n as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
        *t = c;
    }
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c = table[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
    }
    c ^ 0xFFFF_FFFF
}

#[cfg(test)]
mod tests {
    #[test]
    fn crc() {
        assert_eq!(super::crc32(b"IEND"), 0xAE42_6082);
    }
}
