//! Sun and view angles per pixel, computed exactly as SL2P-PYTHON does:
//!
//! 1. The 23 x 23 angle grids of MTD_TL.xml are resized to 22 x 22 with
//!    `skimage.transform.resize` (bilinear, pixel-edge aligned, mirror edges; the anti-aliasing
//!    filter is a no-op at this size) and clipped to the input's range.
//! 2. The 22 x 22 grids are stretched to the image with `scipy.ndimage.zoom(order=1)`
//!    (corner aligned, zeros outside).
//! 3. RAA = |SAA - VAA|; the networks take cos(VZA), cos(SZA), cos(RAA).
//!
//! The interpolation weights and the order of the sums copy SciPy's C code
//! (`w1 = 1 - (1 - t)`, neighbours summed row by row), which makes the angles bit-identical
//! (checked against SciPy, missing (NaN) cells included).

const N22: usize = 22;
const N23: usize = 23;

/// The four angle grids (degrees) on SL2P-PYTHON's 22 x 22 grid covering the tile.
#[derive(Clone, Debug)]
pub struct AngleGrids {
    sza: [[f64; N22]; N22],
    saa: [[f64; N22]; N22],
    vza: [[f64; N22]; N22],
    vaa: [[f64; N22]; N22],
}

/// Interpolation coefficients (start index, weight of start, weight of start + 1).
type Coef = (usize, f64, f64);

#[inline(always)]
fn coef(cc: f64) -> Coef {
    let f = cc.floor();
    let x = cc - f;
    let w0 = 1.0 - x;
    let w1 = 1.0 - w0; // as SciPy: weights[order] = 1 - sum(other weights)
    (f as usize, w0, w1)
}

/// skimage.transform.resize(grid23, (22, 22)) for one grid.
fn resize_23_to_22(g: &[f64]) -> [[f64; N22]; N22] {
    assert_eq!(g.len(), N23 * N23, "angle grids from MTD_TL.xml are 23 x 23");
    let zoom = N23 as f64 / N22 as f64; // numpy.divide(input.shape, output_shape)
    let cs: Vec<Coef> = (0..N22).map(|k| coef(((k as f64 + 0.5) * zoom) - 0.5)).collect();
    let at = |r: usize, c: usize| g[r.min(N23 - 1) * N23 + c.min(N23 - 1)]; // indices stay < 23 here
    // _clip_warp_output: clip to [nanmin, nanmax] of the input (NaN if all NaN)
    let finite: Vec<f64> = g.iter().copied().filter(|v| !v.is_nan()).collect();
    let (lo, hi) = if finite.is_empty() {
        (f64::NAN, f64::NAN)
    } else {
        (finite.iter().copied().fold(f64::INFINITY, f64::min), finite.iter().copied().fold(f64::NEG_INFINITY, f64::max))
    };
    let mut out = [[0f64; N22]; N22];
    for (r, &(r0, a0, a1)) in cs.iter().enumerate() {
        for (c, &(c0, b0, b1)) in cs.iter().enumerate() {
            let mut t = 0.0f64;
            t += (at(r0, c0) * a0) * b0;
            t += (at(r0, c0 + 1) * a0) * b1;
            t += (at(r0 + 1, c0) * a1) * b0;
            t += (at(r0 + 1, c0 + 1) * a1) * b1;
            // np.clip(t, lo, hi) = minimum(maximum(t, lo), hi), NaN-propagating
            out[r][c] = if t.is_nan() || lo.is_nan() { f64::NAN } else { t.max(lo).min(hi) };
        }
    }
    out
}

impl AngleGrids {
    /// From the 23 x 23 grids of MTD_TL.xml (row-major, NaN where the file says NaN): sun zenith,
    /// sun azimuth, view zenith and view azimuth. SL2P-PYTHON takes the view angles of band B8
    /// (bandId 7), with the detector grids merged (the last non-NaN value wins).
    pub fn from_mtd_23x23(sza: &[f64], saa: &[f64], vza: &[f64], vaa: &[f64]) -> Self {
        AngleGrids { sza: resize_23_to_22(sza), saa: resize_23_to_22(saa), vza: resize_23_to_22(vza), vaa: resize_23_to_22(vaa) }
    }

    /// From grids already on SL2P-PYTHON's 22 x 22 grid.
    pub fn from_22x22(sza: [[f64; N22]; N22], saa: [[f64; N22]; N22], vza: [[f64; N22]; N22], vaa: [[f64; N22]; N22]) -> Self {
        AngleGrids { sza, saa, vza, vaa }
    }

    /// The 22 x 22 grids (sza, saa, vza, vaa).
    pub fn grids(&self) -> [&[[f64; N22]; N22]; 4] {
        [&self.sza, &self.saa, &self.vza, &self.vaa]
    }

    /// Interpolation to a `width` x `height` image. SL2P-PYTHON zooms both axes by
    /// height / 22, so it only works for square images; here the columns use width / 22,
    /// which gives the same result for square images and extends it to rectangular ones.
    pub(crate) fn interpolator(&self, width: usize, height: usize) -> Result<Interp<'_>, String> {
        if width == 0 || height == 0 {
            return Err("empty scene".into());
        }
        let axis = |n_out: usize| -> Vec<Coef> {
            // scipy.ndimage.zoom, grid_mode=False: zoom = (in - 1) / (out - 1), 1 if out == 1
            let zoom = if n_out > 1 { (N22 - 1) as f64 / (n_out - 1) as f64 } else { 1.0 };
            (0..n_out).map(|k| coef(k as f64 * zoom)).collect()
        };
        Ok(Interp { g: self, rows: axis(height), cols: axis(width) })
    }
}

pub(crate) struct Interp<'a> {
    g: &'a AngleGrids,
    rows: Vec<Coef>,
    cols: Vec<Coef>,
}

impl Interp<'_> {
    #[inline(always)]
    fn sample(grid: &[[f64; N22]; N22], r: Coef, c: Coef) -> f64 {
        // zoom's constant mode: the corner-aligned last sample touches index 22 with weight 0
        let at = |i: usize, j: usize| if i < N22 && j < N22 { grid[i][j] } else { 0.0 };
        let (r0, a0, a1) = r;
        let (c0, b0, b1) = c;
        let mut t = 0.0f64;
        t += (at(r0, c0) * a0) * b0;
        t += (at(r0, c0 + 1) * a0) * b1;
        t += (at(r0 + 1, c0) * a1) * b0;
        t += (at(r0 + 1, c0 + 1) * a1) * b1;
        t
    }

    /// cos(VZA), cos(SZA), cos(RAA) for the pixels of tile row `j` from tile column `col0` on.
    pub(crate) fn row_cosines(&self, j: usize, col0: usize, out: &mut [[f64; 3]]) {
        let r = self.rows[j];
        let d2r = std::f64::consts::PI / 180.0; // numpy.deg2rad
        for (i, o) in out.iter_mut().enumerate() {
            let c = self.cols[col0 + i];
            let sza = Self::sample(&self.g.sza, r, c);
            let saa = Self::sample(&self.g.saa, r, c);
            let vza = Self::sample(&self.g.vza, r, c);
            let vaa = Self::sample(&self.g.vaa, r, c);
            let raa = (saa - vaa).abs();
            *o = [(vza * d2r).cos(), (sza * d2r).cos(), (raa * d2r).cos()];
        }
    }
}
