//! WGS 84 / UTM conversions (EPSG 326zz north, 327zz south) with the Krüger series to 4th
//! order in n: millimetre accuracy within a zone, far more than needed to locate pixels.

const A: f64 = 6378137.0;
const F: f64 = 1.0 / 298.257223563;
const K0: f64 = 0.9996;
const E0: f64 = 500000.0;

struct Series {
    a_rect: f64,
    alpha: [f64; 4],
    beta: [f64; 4],
    delta: [f64; 4],
    c: f64, // 2 sqrt(n) / (1 + n)
}

fn series() -> Series {
    let n = F / (2.0 - F);
    let (n2, n3, n4) = (n * n, n * n * n, n * n * n * n);
    Series {
        a_rect: A / (1.0 + n) * (1.0 + n2 / 4.0 + n4 / 64.0),
        alpha: [
            n / 2.0 - 2.0 * n2 / 3.0 + 5.0 * n3 / 16.0 + 41.0 * n4 / 180.0,
            13.0 * n2 / 48.0 - 3.0 * n3 / 5.0 + 557.0 * n4 / 1440.0,
            61.0 * n3 / 240.0 - 103.0 * n4 / 140.0,
            49561.0 * n4 / 161280.0,
        ],
        beta: [
            n / 2.0 - 2.0 * n2 / 3.0 + 37.0 * n3 / 96.0 - n4 / 360.0,
            n2 / 48.0 + n3 / 15.0 - 437.0 * n4 / 1440.0,
            17.0 * n3 / 480.0 - 37.0 * n4 / 840.0,
            4397.0 * n4 / 161280.0,
        ],
        delta: [
            2.0 * n - 2.0 * n2 / 3.0 - 2.0 * n3 + 116.0 * n4 / 45.0,
            7.0 * n2 / 3.0 - 8.0 * n3 / 5.0 - 227.0 * n4 / 45.0,
            56.0 * n3 / 15.0 - 136.0 * n4 / 35.0,
            4279.0 * n4 / 630.0,
        ],
        c: 2.0 * n.sqrt() / (1.0 + n),
    }
}

/// Zone and hemisphere of a UTM EPSG code; `None` for other codes.
pub fn utm_zone(epsg: u32) -> Option<(u32, bool)> {
    match epsg {
        32601..=32660 => Some((epsg - 32600, true)),
        32701..=32760 => Some((epsg - 32700, false)),
        _ => None,
    }
}

fn central_meridian(zone: u32) -> f64 {
    (zone as f64 * 6.0 - 183.0).to_radians()
}

/// Longitude/latitude (degrees, WGS 84) to UTM easting/northing (metres) of `epsg`.
pub fn lonlat_to_utm(epsg: u32, lon: f64, lat: f64) -> Result<(f64, f64), String> {
    let (zone, north) = utm_zone(epsg).ok_or_else(|| format!("EPSG:{epsg} is not a WGS 84 / UTM zone"))?;
    let s = series();
    let phi = lat.to_radians();
    let lam = lon.to_radians() - central_meridian(zone);
    let t = (phi.sin().atanh() - s.c * (s.c * phi.sin()).atanh()).sinh();
    let xi = (t / lam.cos()).atan();
    let eta = (lam.sin() / (1.0 + t * t).sqrt()).atanh();
    let (mut x, mut y) = (eta, xi);
    for (j, a) in s.alpha.iter().enumerate() {
        let k = 2.0 * (j + 1) as f64;
        x += a * (k * xi).cos() * (k * eta).sinh();
        y += a * (k * xi).sin() * (k * eta).cosh();
    }
    Ok((E0 + K0 * s.a_rect * x, if north { 0.0 } else { 10_000_000.0 } + K0 * s.a_rect * y))
}

/// UTM easting/northing (metres) of `epsg` to longitude/latitude (degrees, WGS 84).
pub fn utm_to_lonlat(epsg: u32, e: f64, n: f64) -> Result<(f64, f64), String> {
    let (zone, north) = utm_zone(epsg).ok_or_else(|| format!("EPSG:{epsg} is not a WGS 84 / UTM zone"))?;
    let s = series();
    let xi = (n - if north { 0.0 } else { 10_000_000.0 }) / (K0 * s.a_rect);
    let eta = (e - E0) / (K0 * s.a_rect);
    let (mut xp, mut ep) = (xi, eta);
    for (j, b) in s.beta.iter().enumerate() {
        let k = 2.0 * (j + 1) as f64;
        xp -= b * (k * xi).sin() * (k * eta).cosh();
        ep -= b * (k * xi).cos() * (k * eta).sinh();
    }
    let chi = (xp.sin() / ep.cosh()).asin();
    let mut phi = chi;
    for (j, d) in s.delta.iter().enumerate() {
        phi += d * (2.0 * (j + 1) as f64 * chi).sin();
    }
    let lam = central_meridian(zone) + (ep.sinh() / xp.cos()).atan();
    Ok((lam.to_degrees(), phi.to_degrees()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_points_and_round_trip() {
        // Athens (EPSG:32634), reference values from PROJ
        let (e, n) = lonlat_to_utm(32634, 23.7275, 37.9838).unwrap();
        assert!((e - 739_542.029).abs() < 0.01 && (n - 4_207_528.059).abs() < 0.01, "{e} {n}");
        // southern hemisphere, Sydney (EPSG:32756)
        let (e, n) = lonlat_to_utm(32756, 151.2093, -33.8688).unwrap();
        assert!((e - 334_368.634).abs() < 0.01 && (n - 6_250_948.345).abs() < 0.01, "{e} {n}");
        for &(epsg, lon, lat) in &[(32634, 19.5, 55.0), (32634, 24.0, 37.0), (32756, 150.0, -40.0), (32601, -180.0, 10.0)] {
            let (e, n) = lonlat_to_utm(epsg, lon, lat).unwrap();
            let (lo, la) = utm_to_lonlat(epsg, e, n).unwrap();
            assert!((lo - lon).abs() < 1e-9 && (la - lat).abs() < 1e-9);
        }
        assert!(lonlat_to_utm(3857, 0.0, 0.0).is_err());
    }
}
