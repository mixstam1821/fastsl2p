//! fastsl2p: vegetation biophysical variables (LAI, fAPAR, fCOVER, CCC, CWC, albedo) from
//! Sentinel-2 L2A with the Simplified Level 2 Prototype Processor (SL2P, Weiss & Baret 2016),
//! as implemented by the Canada Centre for Remote Sensing in SL2P-PYTHON / LEAF-Toolbox.
//!
//! The arithmetic follows SL2P-PYTHON step by step, so the results are the same to floating-point
//! rounding (the tests compare every value). Differences in design, not in results:
//!
//! * One pass over the image computes any set of variables (SL2P-PYTHON runs once per variable).
//! * Bands are read as raw 16-bit L2A values; nothing is copied into full-size float arrays, so the
//!   memory need is the input bands plus the outputs (SL2P-PYTHON: ~400 bytes per pixel).
//! * Rows run in parallel on all cores.
//!
//! Modules: [`safe`] reads Sentinel-2 L2A products (.zip / .SAFE, JPEG2000), [`pipeline`] goes
//! from a product to maps and files, [`geotiff`] / [`quicklook`] write them, [`cli`] is the
//! command line, [`utm`] converts coordinates. The Python bindings are in `src/python.rs`.
//!
//! ```no_run
//! use fastsl2p::{safe::Product, Resolution, Sl2p, Variable};
//! let product = Product::open("S2B_MSIL2A_20230823T095559_N0509_R122_T34UCF_20230823T124759.zip")?;
//! let bands = product.read_bands(Resolution::S2_20m, None)?;
//! let angles = product.angle_grids();
//! let out = Sl2p::new(Resolution::S2_20m).run::<f32>(&bands.scene(&angles), &[Variable::Lai])?;
//! # Ok::<(), String>(())
//! ```
//!
//! Network weights: SL2P-PYTHON (MIT licence, Government of Canada), see NOTICE.

use rayon::prelude::*;

mod angles;
pub mod cli;
pub mod cog;
pub mod http;
pub mod geotiff;
mod nets_data;
pub mod pipeline;
pub mod quicklook;
pub mod safe;
pub mod stac;
pub mod utm;
#[cfg(feature = "python")]
mod python;

pub use angles::AngleGrids;

/// A one-hidden-layer network (tansig hidden layer, linear output), as in SL2P-PYTHON's
/// `toolsNets.applyNet`.
#[derive(Debug)]
pub(crate) struct Net {
    pub(crate) inp_slope: &'static [f64],
    pub(crate) inp_offset: &'static [f64],
    /// Row-major (hidden x inputs).
    pub(crate) h1_weights: &'static [f64],
    pub(crate) h1_bias: &'static [f64],
    pub(crate) h2_weights: &'static [f64],
    pub(crate) h2_bias: f64,
    pub(crate) out_slope: f64,
    pub(crate) out_bias: f64,
}

/// Most inputs any network takes (3 angle cosines + 8 bands).
const MAX_INPUTS: usize = 11;

impl Net {
    /// Same operations, in the same order, as `applyNet` for one pixel.
    #[inline(always)]
    fn apply(&self, x: &[f64]) -> f64 {
        let ni = self.inp_offset.len();
        let mut l1 = [0f64; MAX_INPUTS];
        for i in 0..ni {
            l1[i] = x[i] * self.inp_slope[i] + self.inp_offset[i];
        }
        let mut out = 0.0f64;
        for (h, (&b, &w2)) in self.h1_bias.iter().zip(self.h2_weights).enumerate() {
            let w = &self.h1_weights[h * ni..(h + 1) * ni];
            let mut s = 0.0f64;
            for i in 0..ni {
                s += w[i] * l1[i];
            }
            let n = s + b;
            let t = 2.0 / (1.0 + (-2.0 * n).exp()) - 1.0; // tansig
            out += t * w2;
        }
        (out + self.h2_bias - self.out_bias) / self.out_slope
    }
}

/// Which Sentinel-2 band set (and networks) to use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resolution {
    /// `S2_SR`: B03 B04 B05 B06 B07 B8A B11 B12 at 20 m; all six variables.
    S2_20m,
    /// `S2_SR_10m`: B02 B03 B04 B08 at 10 m.
    S2_10m,
}

/// The vegetation variables SL2P estimates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Variable {
    /// Leaf area index, m²/m², nominal range 0–8.
    Lai,
    /// Fraction of absorbed photosynthetically active radiation, 0–1.
    Fapar,
    /// Fraction of vegetation cover, 0–1.
    Fcover,
    /// Canopy chlorophyll content, g/m², 0–600.
    Ccc,
    /// Canopy water content, g/m², 0–0.55.
    Cwc,
    /// Black-sky shortwave albedo, 0–0.2.
    Albedo,
}

impl Variable {
    pub const ALL: [Variable; 6] = [Variable::Lai, Variable::Fapar, Variable::Fcover, Variable::Ccc, Variable::Cwc, Variable::Albedo];
    fn index(self) -> usize {
        self as usize
    }
    /// Name as used by SL2P-PYTHON.
    pub fn name(self) -> &'static str {
        ["LAI", "fAPAR", "fCOVER", "CCC", "CWC", "Albedo"][self.index()]
    }
    pub fn from_name(s: &str) -> Option<Variable> {
        let l = s.to_ascii_lowercase();
        Variable::ALL.into_iter().find(|v| v.name().to_ascii_lowercase() == l)
    }
    /// Units: LAI m²/m², CCC µg/cm², CWC g/cm², the others are fractions ("-").
    pub fn units(self) -> &'static str {
        match self {
            Variable::Lai => "m2/m2",
            Variable::Ccc => "ug/cm2",
            Variable::Cwc => "g/cm2",
            _ => "-",
        }
    }
    /// Long name.
    pub fn long_name(self) -> &'static str {
        match self {
            Variable::Lai => "leaf area index",
            Variable::Fapar => "fraction of absorbed photosynthetically active radiation",
            Variable::Fcover => "fraction of vegetation cover",
            Variable::Ccc => "canopy chlorophyll content",
            Variable::Cwc => "canopy water content",
            Variable::Albedo => "black-sky albedo",
        }
    }
    /// Nominal (min, max); estimates outside are flagged in the output flag.
    pub fn range(self) -> (f64, f64) {
        nets_data::OUTPUT_RANGE[self.index()]
    }
}

struct Tables {
    bands: &'static [&'static str],
    scaling: &'static [f64],
    offset: &'static [f64],
    est: &'static [Net; 6],
    err: &'static [Net; 6],
    domain: &'static [u32],
}

fn tables(r: Resolution) -> Tables {
    use nets_data::*;
    match r {
        Resolution::S2_20m => Tables {
            bands: S2_20M_BANDS,
            scaling: S2_20M_INPUT_SCALING,
            offset: S2_20M_INPUT_OFFSET,
            est: &S2_20M_EST,
            err: &S2_20M_ERR,
            domain: &S2_20M_DOMAIN,
        },
        Resolution::S2_10m => Tables {
            bands: S2_10M_BANDS,
            scaling: S2_10M_INPUT_SCALING,
            offset: S2_10M_INPUT_OFFSET,
            est: &S2_10M_EST,
            err: &S2_10M_ERR,
            domain: &S2_10M_DOMAIN,
        },
    }
}

impl Resolution {
    /// Reflectance bands this resolution needs, in the order `Scene::bands` must have them.
    pub fn bands(self) -> &'static [&'static str] {
        tables(self).bands
    }
    /// All network inputs in order: cosVZA, cosSZA, cosRAA, then the bands.
    pub fn inputs(self) -> &'static [&'static str] {
        match self {
            Resolution::S2_20m => nets_data::S2_20M_INPUTS,
            Resolution::S2_10m => nets_data::S2_10M_INPUTS,
        }
    }
}

/// A Sentinel-2 L2A scene (or any window of one) ready for SL2P.
pub struct Scene<'a> {
    pub width: usize,
    pub height: usize,
    /// Raw L2A values (digital numbers), one slice of `width * height` per band, in
    /// `Resolution::bands()` order.
    pub bands: Vec<&'a [u16]>,
    /// Sun/view angles; interpolated to every pixel.
    pub angles: &'a AngleGrids,
    /// Optional mask, `width * height` values: pixels where it is not 0 are skipped
    /// (NaN estimates and uncertainties, input flag 2, output flag 0).
    pub mask: Option<&'a [u8]>,
    /// Where this scene lies in the full tile, when it is a window of one. The angles are
    /// interpolated over the full tile, so a window gives exactly the values of the full tile.
    pub placement: Option<Placement>,
}

/// Position of a window in its full tile (pixels).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placement {
    pub tile_width: usize,
    pub tile_height: usize,
    pub col0: usize,
    pub row0: usize,
}

impl<'a> Scene<'a> {
    /// A whole tile (no mask).
    pub fn new(width: usize, height: usize, bands: Vec<&'a [u16]>, angles: &'a AngleGrids) -> Self {
        Scene { width, height, bands, angles, mask: None, placement: None }
    }
    /// Skip pixels where `mask` is not 0.
    pub fn with_mask(mut self, mask: &'a [u8]) -> Self {
        self.mask = Some(mask);
        self
    }
    /// This scene is the window starting at (`col0`, `row0`) of a `tile_width` x `tile_height` tile.
    pub fn in_tile(mut self, tile_width: usize, tile_height: usize, col0: usize, row0: usize) -> Self {
        self.placement = Some(Placement { tile_width, tile_height, col0, row0 });
        self
    }
}

/// Output value type: `f64` for exact comparison with SL2P-PYTHON, `f32` to halve memory.
pub trait OutValue: Copy + Send + Sync + Default + 'static {
    fn from_f64(v: f64) -> Self;
}
impl OutValue for f64 {
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v
    }
}
impl OutValue for f32 {
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v as f32
    }
}

/// Results for one variable.
pub struct VariableOutput<T> {
    pub variable: Variable,
    pub estimate: Vec<T>,
    pub uncertainty: Vec<T>,
    /// 1 where the estimate is outside the nominal range (SL2P-PYTHON `sl2p_outputFlag`).
    pub output_flag: Vec<u8>,
}

/// Results of one run.
pub struct Output<T> {
    pub width: usize,
    pub height: usize,
    /// 1 where the input reflectances are outside the calibration domain
    /// (SL2P-PYTHON `sl2p_inputFlag`; the same for every variable), 2 where the pixel was masked.
    pub input_flag: Vec<u8>,
    pub variables: Vec<VariableOutput<T>>,
}

/// SL2P processor for one resolution.
#[derive(Clone, Debug)]
pub struct Sl2p {
    resolution: Resolution,
    /// Added to each band's raw values before scaling, one per band. SL2P-PYTHON hard-codes
    /// -1000, the BOA_ADD_OFFSET of products with processing baseline >= 04.00 (from 25 January
    /// 2022). Older products have no offset (0). Read it from MTD_MSIL2A.xml for real products.
    band_offsets: Vec<f64>,
    /// Multiplier after the offset: 0.0001 (1 / BOA_QUANTIFICATION_VALUE of 10000), as SL2P-PYTHON.
    scale: f64,
    /// Treat pixels where any band is 0 (L2A no-data) as masked: NaN estimates, input flag 2.
    /// SL2P-PYTHON does not do this (it computes values for no-data pixels), so it is off by default.
    mask_nodata: bool,
    /// Bit table of the allowed domain codes.
    domain_bits: Vec<u64>,
}

impl Sl2p {
    pub fn new(resolution: Resolution) -> Self {
        let t = tables(resolution);
        let max = *t.domain.iter().max().unwrap() as usize;
        let mut domain_bits = vec![0u64; max / 64 + 1];
        for &c in t.domain {
            domain_bits[c as usize / 64] |= 1 << (c % 64);
        }
        Sl2p { resolution, band_offsets: t.offset[3..].to_vec(), scale: t.scaling[3], mask_nodata: false, domain_bits }
    }

    /// The same offset for every band (default -1000, as SL2P-PYTHON).
    pub fn with_band_offset(mut self, offset: f64) -> Self {
        self.band_offsets.iter_mut().for_each(|o| *o = offset);
        self
    }

    /// One offset per band, in `Resolution::bands()` order.
    pub fn with_band_offsets(mut self, offsets: &[f64]) -> Result<Self, String> {
        if offsets.len() != self.band_offsets.len() {
            return Err(format!("{} band offsets given, {} needed", offsets.len(), self.band_offsets.len()));
        }
        self.band_offsets = offsets.to_vec();
        Ok(self)
    }

    /// Reflectance = (DN + offset) * scale. Default 0.0001 (quantification value 10000).
    pub fn with_scale(mut self, scale: f64) -> Self {
        self.scale = scale;
        self
    }

    /// Mask L2A no-data pixels (any band = 0): NaN estimates, input flag 2. Off by default, as SL2P-PYTHON.
    pub fn with_nodata_mask(mut self, on: bool) -> Self {
        self.mask_nodata = on;
        self
    }

    pub fn resolution(&self) -> Resolution {
        self.resolution
    }
    pub fn band_offsets(&self) -> &[f64] {
        &self.band_offsets
    }

    #[inline(always)]
    fn in_domain(&self, code: u64) -> bool {
        let i = (code / 64) as usize;
        i < self.domain_bits.len() && (self.domain_bits[i] >> (code % 64)) & 1 == 1
    }

    /// Runs SL2P for `variables` over the whole scene.
    pub fn run<T: OutValue>(&self, scene: &Scene, variables: &[Variable]) -> Result<Output<T>, String> {
        self.run_rows(scene, 0..scene.height, variables)
    }

    /// Runs SL2P for rows `rows` of the scene only (the output has `rows.len()` rows). Angles are
    /// interpolated for the whole scene, so a scene processed strip by strip gives exactly the
    /// same values as in one go.
    pub fn run_rows<T: OutValue>(&self, scene: &Scene, rows: std::ops::Range<usize>, variables: &[Variable]) -> Result<Output<T>, String> {
        let t = tables(self.resolution);
        let (w, h_all) = (scene.width, scene.height);
        let n_all = w.checked_mul(h_all).ok_or("scene too large")?;
        if rows.start > rows.end || rows.end > h_all {
            return Err(format!("rows {rows:?} outside the scene's {h_all} rows"));
        }
        let (row0, h) = (rows.start, rows.len());
        let n = w * h;
        if scene.bands.len() != t.bands.len() {
            return Err(format!("{:?} needs {} bands ({}), got {}", self.resolution, t.bands.len(), t.bands.join(" "), scene.bands.len()));
        }
        if let Some(b) = scene.bands.iter().position(|b| b.len() != n_all) {
            return Err(format!("band {} has {} values, expected {w} x {h_all} = {n_all}", t.bands[b], scene.bands[b].len()));
        }
        if let Some(m) = scene.mask {
            if m.len() != n_all {
                return Err(format!("mask has {} values, expected {n_all}", m.len()));
            }
        }
        let pl = scene.placement.unwrap_or(Placement { tile_width: w, tile_height: h_all, col0: 0, row0: 0 });
        if pl.col0 + w > pl.tile_width || pl.row0 + h_all > pl.tile_height {
            return Err(format!("window {}x{} at ({}, {}) outside the {}x{} tile", w, h_all, pl.col0, pl.row0, pl.tile_width, pl.tile_height));
        }
        let interp = scene.angles.interpolator(pl.tile_width, pl.tile_height)?;
        let mut vars: Vec<Variable> = Vec::new();
        for v in variables {
            if !vars.contains(v) {
                vars.push(*v);
            }
        }

        let mut input_flag = vec![0u8; n];
        let mut outs: Vec<VariableOutput<T>> = vars
            .iter()
            .map(|&v| VariableOutput { variable: v, estimate: vec![T::default(); n], uncertainty: vec![T::default(); n], output_flag: vec![0u8; n] })
            .collect();

        // Rows are independent: hand each worker its own row of every output.
        struct RowOut<'a, T> {
            est: Vec<&'a mut [T]>,
            unc: Vec<&'a mut [T]>,
            flag: Vec<&'a mut [u8]>,
        }
        let mut rows: Vec<(usize, &mut [u8], RowOut<T>)> = Vec::with_capacity(h);
        {
            let mut est_rows: Vec<std::slice::ChunksMut<T>> = Vec::new();
            let mut unc_rows: Vec<std::slice::ChunksMut<T>> = Vec::new();
            let mut flag_rows: Vec<std::slice::ChunksMut<u8>> = Vec::new();
            for o in outs.iter_mut() {
                est_rows.push(o.estimate.chunks_mut(w));
                unc_rows.push(o.uncertainty.chunks_mut(w));
                flag_rows.push(o.output_flag.chunks_mut(w));
            }
            for (j, inrow) in input_flag.chunks_mut(w).enumerate() {
                let ro = RowOut {
                    est: est_rows.iter_mut().map(|it| it.next().unwrap()).collect(),
                    unc: unc_rows.iter_mut().map(|it| it.next().unwrap()).collect(),
                    flag: flag_rows.iter_mut().map(|it| it.next().unwrap()).collect(),
                };
                rows.push((j, inrow, ro));
            }
        }

        let nb = t.bands.len();
        let ranges: Vec<(f64, f64)> = vars.iter().map(|v| v.range()).collect();
        let scale = self.scale;
        let offs = &self.band_offsets;
        rows.into_par_iter().for_each(|(jo, inrow, mut ro)| {
            let j = row0 + jo; // row in the scene
            let mut x = [0f64; MAX_INPUTS];
            let mut cos = vec![[0f64; 3]; w];
            interp.row_cosines(pl.row0 + j, pl.col0, &mut cos);
            for i in 0..w {
                let p = j * w + i;
                if scene.mask.is_some_and(|m| m[p] != 0) || (self.mask_nodata && (0..nb).any(|b| scene.bands[b][p] == 0)) {
                    inrow[i] = 2;
                    for k in 0..vars.len() {
                        ro.est[k][i] = T::from_f64(f64::NAN);
                        ro.unc[k][i] = T::from_f64(f64::NAN);
                        ro.flag[k][i] = 0;
                    }
                    continue;
                }
                x[0] = cos[i][0]; // cosVZA
                x[1] = cos[i][1]; // cosSZA
                x[2] = cos[i][2]; // cosRAA
                let mut code: u64 = 0;
                let mut pow: u64 = 1;
                for b in 0..nb {
                    // (DN + offset) * 0.0001, as prepare_sl2p_inp
                    let v = (scene.bands[b][p] as f64 + offs[b]) * scale;
                    x[3 + b] = v;
                    // invalidInput: digit = uint8(ceil(v * 10)) % 10 (x86 NumPy cast: wraps, NaN/inf -> 0)
                    let y = (v * 10.0).ceil();
                    let d = if y.is_finite() { (y as i64) as u8 } else { 0 };
                    code += (d % 10) as u64 * pow;
                    pow *= 10;
                }
                inrow[i] = !self.in_domain(code) as u8;
                for (k, v) in vars.iter().enumerate() {
                    let e = t.est[v.index()].apply(&x[..3 + nb]);
                    let u = t.err[v.index()].apply(&x[..3 + nb]);
                    ro.est[k][i] = T::from_f64(e);
                    ro.unc[k][i] = T::from_f64(u);
                    let (lo, hi) = ranges[k];
                    ro.flag[k][i] = (e < lo || e > hi) as u8;
                }
            }
        });
        Ok(Output { width: w, height: h, input_flag, variables: outs })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_are_consistent() {
        for r in [Resolution::S2_20m, Resolution::S2_10m] {
            let t = tables(r);
            for net in t.est.iter().chain(t.err.iter()) {
                let ni = net.inp_offset.len();
                assert_eq!(ni, 3 + t.bands.len());
                assert_eq!(net.inp_slope.len(), ni);
                assert_eq!(net.h1_weights.len(), net.h1_bias.len() * ni);
                assert_eq!(net.h2_weights.len(), net.h1_bias.len());
            }
            assert!(t.domain.windows(2).all(|w| w[0] < w[1]));
        }
        assert_eq!(Variable::from_name("fapar"), Some(Variable::Fapar));
        assert_eq!(Variable::Lai.range(), (0.0, 8.0));
    }

    #[test]
    fn wrong_inputs_are_errors() {
        let g = AngleGrids::from_22x22([[30.0; 22]; 22], [[150.0; 22]; 22], [[5.0; 22]; 22], [[100.0; 22]; 22]);
        let b = [1000u16; 4];
        let s = Scene::new(2, 2, vec![&b[..]; 4], &g);
        assert!(Sl2p::new(Resolution::S2_20m).run::<f32>(&s, &[Variable::Lai]).is_err()); // 8 bands needed
        let s = Scene::new(3, 2, vec![&b[..]; 4], &g);
        assert!(Sl2p::new(Resolution::S2_10m).run::<f32>(&s, &[Variable::Lai]).is_err()); // wrong length
    }
}
