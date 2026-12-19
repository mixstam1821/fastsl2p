//! cargo run --release --example bench -- <size> <LAI|all> [20|10]
//! Synthetic but realistic L2A input of size x size pixels; reports time and peak memory.
use fastsl2p::{AngleGrids, Resolution, Scene, Sl2p, Variable};
use std::time::Instant;

fn peak_rss_gb() -> f64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    s.lines().find(|l| l.starts_with("VmHWM:")).and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0) / 1048576.0
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: usize = a[1].parse().unwrap();
    let vars: Vec<Variable> = if a[2] == "all" { Variable::ALL.to_vec() } else { vec![Variable::from_name(&a[2]).unwrap()] };
    let res = if a.get(3).map(|s| s.as_str()) == Some("10") { Resolution::S2_10m } else { Resolution::S2_20m };
    let refl: &[f64] = if res == Resolution::S2_20m { &[0.06, 0.05, 0.10, 0.25, 0.30, 0.33, 0.20, 0.11] } else { &[0.03, 0.06, 0.05, 0.33] };
    // deterministic pseudo-random texture (xorshift), like the Python benchmark's vegetation scene
    let mut s = 0x9E3779B97F4A7C15u64;
    let mut rnd = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; (s >> 11) as f64 / (1u64 << 53) as f64 };
    let base: Vec<f64> = (0..n * n).map(|_| 0.6 + 0.8 * rnd()).collect();
    let bands: Vec<Vec<u16>> = refl.iter().map(|&r| base.iter().map(|&b| (1000.0 + 10000.0 * (r * b * (0.9 + 0.2 * rnd())).clamp(0.0, 1.0)) as u16).collect()).collect();
    let g = |a: f64, b: f64, c: f64| { let mut o = [[0.0; 22]; 22]; for (i, r) in o.iter_mut().enumerate() { for (j, v) in r.iter_mut().enumerate() { *v = a + b * i as f64 / 21.0 + c * j as f64 / 21.0; } } o };
    let ang = AngleGrids::from_22x22(g(35.0, 5.0, 5.0), g(150.0, 10.0, 0.0), g(2.0, 0.0, 8.0), g(100.0, 0.0, 0.0));
    let scene = Scene::new(n, n, bands.iter().map(|b| &b[..]).collect(), &ang);
    let p = Sl2p::new(res);
    let t = Instant::now();
    let out = p.run::<f32>(&scene, &vars).unwrap();
    let dt = t.elapsed().as_secs_f64();
    let lai = &out.variables[0].estimate;
    let mean = lai.iter().map(|&v| v as f64).sum::<f64>() / lai.len() as f64;
    println!("RESULT {:?} {n}x{n} ({:.1} Mpx) vars={} threads={}: {dt:.2}s  ({:.0} ns/px/variable)  peak RAM {:.2} GB  {} mean {mean:.3}",
        res, (n * n) as f64 / 1e6, vars.len(), rayon::current_num_threads(), dt * 1e9 / (n * n * vars.len()) as f64, peak_rss_gb(), out.variables[0].variable.name());
}
