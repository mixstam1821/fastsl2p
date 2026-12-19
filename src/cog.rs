//! Cloud-Optimized GeoTIFF reader: reads a pixel window of a single-band 8/16-bit tiled
//! GeoTIFF with HTTP range requests (or from a local file), fetching only the tiles it needs.
//!
//! Supports classic TIFF and BigTIFF, little and big endian, compression none / LZW / deflate /
//! ZSTD, horizontal predictor. Only the full-resolution image (first IFD) is used.

use std::sync::OnceLock;

use rayon::prelude::*;

use crate::http;
use crate::safe::{GeoRef, Window};

/// One open COG: its header has been read, no pixel data yet.
#[derive(Debug, Clone)]
pub struct Cog {
    pub href: String,
    pub width: usize,
    pub height: usize,
    pub tile_width: usize,
    pub tile_height: usize,
    pub bits: u16,
    compression: u16,
    predictor: u16,
    offsets: Vec<u64>,
    counts: Vec<u64>,
    little: bool,
    /// Georeferencing from the GeoTIFF tags (None if missing).
    pub georef: Option<GeoRef>,
    pub nodata: Option<f64>,
}

struct Reader<'a> {
    b: &'a [u8],
    little: bool,
}

impl Reader<'_> {
    fn u16(&self, o: usize) -> Option<u16> {
        let s: [u8; 2] = self.b.get(o..o + 2)?.try_into().ok()?;
        Some(if self.little { u16::from_le_bytes(s) } else { u16::from_be_bytes(s) })
    }
    fn u32(&self, o: usize) -> Option<u32> {
        let s: [u8; 4] = self.b.get(o..o + 4)?.try_into().ok()?;
        Some(if self.little { u32::from_le_bytes(s) } else { u32::from_be_bytes(s) })
    }
    fn u64(&self, o: usize) -> Option<u64> {
        let s: [u8; 8] = self.b.get(o..o + 8)?.try_into().ok()?;
        Some(if self.little { u64::from_le_bytes(s) } else { u64::from_be_bytes(s) })
    }
    fn f64(&self, o: usize) -> Option<f64> {
        self.u64(o).map(f64::from_bits)
    }
}

/// A raw IFD entry: type, count, and where its values are (offset in the file).
#[derive(Clone, Copy)]
struct Entry {
    typ: u16,
    count: u64,
    pos: u64,
}

fn type_size(t: u16) -> u64 {
    match t {
        1 | 2 | 6 | 7 => 1,
        3 | 8 => 2,
        4 | 9 | 11 | 13 => 4,
        5 | 10 | 12 | 16 | 17 | 18 => 8,
        _ => 1,
    }
}

const HEADER_FETCH: u64 = 64 * 1024;

impl Cog {
    /// Reads the header of a COG (one range request in the usual case).
    pub fn open(href: &str) -> Result<Cog, String> {
        let mut head = http::get_range(href, 0, HEADER_FETCH)?;
        let err = |m: &str| format!("{href}: {m}");
        if head.len() < 16 {
            return Err(err("not a TIFF file (too short)"));
        }
        let little = match &head[..2] {
            b"II" => true,
            b"MM" => false,
            _ => return Err(err("not a TIFF file")),
        };
        let r = Reader { b: &head, little };
        let big = match r.u16(2) {
            Some(42) => false,
            Some(43) => true,
            _ => return Err(err("not a TIFF file")),
        };
        let ifd = if big { r.u64(8).unwrap() } else { r.u32(4).unwrap() as u64 };
        // make sure the IFD itself is in the buffer
        let need = ifd + if big { 8 + 20 * 64 } else { 2 + 12 * 64 };
        if need > head.len() as u64 {
            head = http::get_range(href, 0, need.max(HEADER_FETCH))?;
        }
        let r = Reader { b: &head, little };
        let (n, start, esize) = if big { (r.u64(ifd as usize).ok_or_else(|| err("bad IFD"))?, ifd + 8, 20u64) } else { (r.u16(ifd as usize).ok_or_else(|| err("bad IFD"))? as u64, ifd + 2, 12u64) };
        let mut entries = std::collections::HashMap::new();
        for i in 0..n {
            let e = (start + i * esize) as usize;
            let tag = r.u16(e).ok_or_else(|| err("truncated IFD"))?;
            let typ = r.u16(e + 2).ok_or_else(|| err("truncated IFD"))?;
            let count = if big { r.u64(e + 4) } else { r.u32(e + 4).map(|c| c as u64) }.ok_or_else(|| err("truncated IFD"))?;
            let inline = if big { 8 } else { 4 };
            let pos = if count * type_size(typ) <= inline { (e + 4 + inline as usize) as u64 } else if big { r.u64(e + 12).ok_or_else(|| err("truncated IFD"))? } else { r.u32(e + 8).ok_or_else(|| err("truncated IFD"))? as u64 };
            entries.insert(tag, Entry { typ, count, pos });
        }
        // values outside the fetched header (big offset arrays): fetch what is missing
        let mut extra: Vec<(u64, Vec<u8>)> = Vec::new();
        let values = |tag: u16, extra: &mut Vec<(u64, Vec<u8>)>| -> Result<Vec<u64>, String> {
            let Some(e) = entries.get(&tag).copied() else { return Ok(Vec::new()) };
            let sz = type_size(e.typ);
            let len = e.count * sz;
            let bytes: Vec<u8> = if e.pos + len <= head.len() as u64 {
                head[e.pos as usize..(e.pos + len) as usize].to_vec()
            } else {
                let b = http::get_range(href, e.pos, len)?;
                extra.push((e.pos, b.clone()));
                b
            };
            let rr = Reader { b: &bytes, little };
            (0..e.count as usize)
                .map(|i| {
                    let o = i * sz as usize;
                    match e.typ {
                        1 | 2 | 7 => Some(bytes[o] as u64),
                        3 => rr.u16(o).map(|v| v as u64),
                        4 | 13 => rr.u32(o).map(|v| v as u64),
                        16 | 18 => rr.u64(o),
                        12 => rr.f64(o).map(|v| v.to_bits()),
                        _ => None,
                    }
                    .ok_or_else(|| format!("{href}: unsupported value type {} of tag {tag}", e.typ))
                })
                .collect()
        };
        let one = |tag: u16, extra: &mut Vec<(u64, Vec<u8>)>| -> Result<Option<u64>, String> { Ok(values(tag, extra)?.first().copied()) };
        let width = one(256, &mut extra)?.ok_or_else(|| err("no ImageWidth"))? as usize;
        let height = one(257, &mut extra)?.ok_or_else(|| err("no ImageLength"))? as usize;
        let bits = one(258, &mut extra)?.unwrap_or(1) as u16;
        let compression = one(259, &mut extra)?.unwrap_or(1) as u16;
        let spp = one(277, &mut extra)?.unwrap_or(1);
        let predictor = one(317, &mut extra)?.unwrap_or(1) as u16;
        let sample_format = one(339, &mut extra)?.unwrap_or(1);
        let tile_width = one(322, &mut extra)?.ok_or_else(|| err("not tiled (no TileWidth): not a cloud-optimized GeoTIFF"))? as usize;
        let tile_height = one(323, &mut extra)?.ok_or_else(|| err("no TileLength"))? as usize;
        if spp != 1 || !(bits == 8 || bits == 16) || sample_format != 1 {
            return Err(err(&format!("{spp} samples of {bits}-bit format {sample_format}: only single-band unsigned 8/16-bit images are supported")));
        }
        let offsets = values(324, &mut extra)?;
        let counts = values(325, &mut extra)?;
        let ntiles = width.div_ceil(tile_width) * height.div_ceil(tile_height);
        if offsets.len() != ntiles || counts.len() != ntiles {
            return Err(err("tile offsets do not match the image size"));
        }
        // georeferencing
        let scale: Vec<f64> = values(33550, &mut extra)?.into_iter().map(f64::from_bits).collect();
        let tie: Vec<f64> = values(33922, &mut extra)?.into_iter().map(f64::from_bits).collect();
        let keys = values(34735, &mut extra)?;
        let mut epsg = None;
        for k in keys.chunks_exact(4).skip(1) {
            if (k[0] == 3072 || k[0] == 2048) && k[1] == 0 {
                epsg = Some(k[3] as u32);
                if k[0] == 3072 {
                    break;
                }
            }
        }
        let georef = match (scale.len() >= 2, tie.len() >= 6, epsg) {
            (true, true, Some(epsg)) => Some(GeoRef { epsg, ulx: tie[3] - tie[0] * scale[0], uly: tie[4] + tie[1] * scale[1], xdim: scale[0], ydim: -scale[1], width, height }),
            _ => None,
        };
        let nodata = entries.get(&42113).and_then(|e| {
            let b = head.get(e.pos as usize..(e.pos + e.count) as usize)?;
            std::str::from_utf8(b).ok()?.trim_matches(char::from(0)).trim().parse().ok()
        });
        if ![1, 5, 8, 32946, 50000].contains(&compression) {
            return Err(err(&format!("compression {compression} not supported (none, LZW, deflate, ZSTD are)")));
        }
        Ok(Cog { href: href.to_string(), width, height, tile_width, tile_height, bits, compression, predictor, offsets, counts, little, georef, nodata })
    }

    /// Reads a pixel window as u16 values (8-bit images are widened). Tiles are fetched in
    /// parallel (nearby tiles merged into one request) and decoded in parallel.
    pub fn read_window(&self, w: Window) -> Result<Vec<u16>, String> {
        w.check(self.width, self.height).map_err(|e| format!("{}: {e}", self.href))?;
        let (tw, th) = (self.tile_width, self.tile_height);
        let tiles_across = self.width.div_ceil(tw);
        let (tc0, tc1, tr0, tr1) = (w.col0 / tw, (w.col1 - 1) / tw, w.row0 / th, (w.row1 - 1) / th);
        let mut want: Vec<usize> = Vec::new();
        for tr in tr0..=tr1 {
            for tc in tc0..=tc1 {
                want.push(tr * tiles_across + tc);
            }
        }
        // group tiles into requests: sorted by offset, merged when the gap is small
        let mut order: Vec<usize> = want.iter().copied().filter(|&t| self.counts[t] > 0).collect();
        order.sort_by_key(|&t| self.offsets[t]);
        let mut groups: Vec<(u64, u64, Vec<usize>)> = Vec::new();
        for t in order {
            let (o, c) = (self.offsets[t], self.counts[t]);
            match groups.last_mut() {
                Some((go, gl, ts)) if o >= *go + *gl && o - (*go + *gl) < 128 * 1024 && *gl < 16 * 1024 * 1024 => {
                    *gl = o + c - *go;
                    ts.push(t);
                }
                _ => groups.push((o, c, vec![t])),
            }
        }
        let fetched: Vec<(u64, Vec<u8>, Vec<usize>)> = io_pool()
            .install(|| groups.into_par_iter().map(|(o, l, ts)| http::get_range(&self.href, o, l).map(|b| (o, b, ts))).collect::<Result<Vec<_>, _>>())?;
        let mut raw: Vec<(usize, &[u8])> = Vec::new();
        for (o, b, ts) in &fetched {
            for &t in ts {
                let s = (self.offsets[t] - o) as usize;
                let e = s + self.counts[t] as usize;
                raw.push((t, b.get(s..e).ok_or_else(|| format!("{}: short read", self.href))?));
            }
        }
        let decoded: Vec<(usize, Vec<u16>)> = raw.par_iter().map(|&(t, b)| self.decode_tile(b).map(|v| (t, v))).collect::<Result<_, _>>()?;
        // assemble the window (tiles with no data, count 0, stay 0)
        let mut out = vec![0u16; w.width() * w.height()];
        for (t, tile) in decoded {
            let (tr, tc) = (t / tiles_across, t % tiles_across);
            let (x0, y0) = (tc * tw, tr * th);
            let (cx0, cx1) = (w.col0.max(x0), w.col1.min(x0 + tw));
            let (cy0, cy1) = (w.row0.max(y0), w.row1.min(y0 + th));
            for y in cy0..cy1 {
                let src = &tile[(y - y0) * tw + (cx0 - x0)..(y - y0) * tw + (cx1 - x0)];
                let d = (y - w.row0) * w.width() + (cx0 - w.col0);
                out[d..d + src.len()].copy_from_slice(src);
            }
        }
        Ok(out)
    }

    /// The whole image.
    pub fn read_all(&self) -> Result<Vec<u16>, String> {
        self.read_window(Window { col0: 0, row0: 0, col1: self.width, row1: self.height })
    }

    fn decode_tile(&self, b: &[u8]) -> Result<Vec<u16>, String> {
        let n = self.tile_width * self.tile_height;
        let nbytes = n * (self.bits as usize / 8);
        let mut bytes = match self.compression {
            1 => b.to_vec(),
            5 => weezl::decode::Decoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8).decode(b).map_err(|e| format!("{}: LZW: {e}", self.href))?,
            8 | 32946 => {
                let mut d = flate2::read::ZlibDecoder::new(b);
                let mut v = Vec::with_capacity(nbytes);
                std::io::Read::read_to_end(&mut d, &mut v).map_err(|e| format!("{}: deflate: {e}", self.href))?;
                v
            }
            50000 => {
                let mut d = ruzstd::decoding::StreamingDecoder::new(b).map_err(|e| format!("{}: ZSTD: {e}", self.href))?;
                let mut v = Vec::with_capacity(nbytes);
                std::io::Read::read_to_end(&mut d, &mut v).map_err(|e| format!("{}: ZSTD: {e}", self.href))?;
                v
            }
            c => return Err(format!("{}: compression {c} not supported", self.href)),
        };
        if bytes.len() < nbytes {
            return Err(format!("{}: tile decoded to {} bytes, expected {nbytes}", self.href, bytes.len()));
        }
        bytes.truncate(nbytes);
        let mut v: Vec<u16> = if self.bits == 16 {
            bytes.chunks_exact(2).map(|c| if self.little { u16::from_le_bytes([c[0], c[1]]) } else { u16::from_be_bytes([c[0], c[1]]) }).collect()
        } else {
            bytes.iter().map(|&x| x as u16).collect()
        };
        if self.predictor == 2 {
            let m = if self.bits == 16 { u16::MAX } else { 0xFF };
            for row in v.chunks_exact_mut(self.tile_width) {
                for i in 1..row.len() {
                    row[i] = row[i].wrapping_add(row[i - 1]) & m;
                }
            }
        } else if self.predictor != 1 {
            return Err(format!("{}: predictor {} not supported for integer data", self.href, self.predictor));
        }
        Ok(v)
    }
}

/// A pool for network requests: many more threads than cores (they mostly wait).
fn io_pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| rayon::ThreadPoolBuilder::new().num_threads(16).thread_name(|i| format!("fastsl2p-io-{i}")).build().expect("I/O thread pool"))
}
