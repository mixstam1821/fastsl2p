//! Compares fastsl2p with SL2P-PYTHON on the reference cases in tests/data
//! (made by tools/make_reference.py): every estimate, uncertainty and flag of all six variables.
use fastsl2p::{AngleGrids, Resolution, Scene, Sl2p, Variable};
use std::{fs, path::Path};

fn read_f64(p: &Path) -> Vec<f64> {
    fs::read(p).unwrap().chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
}
fn read_u16(p: &Path) -> Vec<u16> {
    fs::read(p).unwrap().chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

/// Largest difference relative to max(1, |reference|); NaN must match NaN.
fn compare(got: &[f64], want: &[f64], what: &str) -> f64 {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let mut worst = 0f64;
    for (k, (&g, &w)) in got.iter().zip(want).enumerate() {
        if w.is_nan() || g.is_nan() {
            assert!(w.is_nan() && g.is_nan(), "{what}: pixel {k}: got {g}, SL2P-PYTHON {w}");
            continue;
        }
        worst = worst.max((g - w).abs() / w.abs().max(1.0));
    }
    worst
}

#[test]
fn matches_sl2p_python() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let mut cases: Vec<_> = fs::read_dir(&root).unwrap().map(|e| e.unwrap().path()).filter(|p| p.join("meta.txt").exists()).collect();
    cases.sort();
    assert!(cases.len() >= 4, "reference data missing: run tools/make_reference.py");
    let mut overall = 0f64;
    for d in &cases {
        let meta = fs::read_to_string(d.join("meta.txt")).unwrap();
        let get = |k: &str| meta.lines().find_map(|l| l.strip_prefix(&format!("{k}="))).unwrap().to_string();
        let res = match get("collection").as_str() {
            "S2_SR" => Resolution::S2_20m,
            "S2_SR_10m" => Resolution::S2_10m,
            c => panic!("unknown collection {c}"),
        };
        let n: usize = get("size").parse().unwrap();
        assert_eq!(get("bands").split(' ').collect::<Vec<_>>(), res.bands());

        let raw = read_u16(&d.join("bands.u16"));
        let bands: Vec<&[u16]> = raw.chunks_exact(n * n).collect();
        let a = read_f64(&d.join("angles23.f64"));
        let g = AngleGrids::from_mtd_23x23(&a[0..529], &a[529..1058], &a[1058..1587], &a[1587..2116]);
        let scene = Scene::new(n, n, bands, &g);

        let vars: Vec<Variable> = get("variables").split(' ').map(|v| Variable::from_name(v).unwrap()).collect();
        let out = Sl2p::new(res).run::<f64>(&scene, &vars).unwrap();

        let inflag = fs::read(d.join("inflag.u8")).unwrap();
        let bad_in = out.input_flag.iter().zip(&inflag).filter(|(a, b)| a != b).count();
        assert_eq!(bad_in, 0, "{}: input flag differs at {bad_in} pixels", d.display());

        let name = d.file_name().unwrap().to_string_lossy().to_string();
        let mut line = format!("{name:22}");
        for vo in &out.variables {
            let r = read_f64(&d.join(format!("{}.f64", vo.variable.name())));
            let e = compare(&vo.estimate, &r[..n * n], &format!("{name} {} estimate", vo.variable.name()));
            let u = compare(&vo.uncertainty, &r[n * n..], &format!("{name} {} uncertainty", vo.variable.name()));
            let of = fs::read(d.join(format!("{}_outflag.u8", vo.variable.name()))).unwrap();
            let bad = vo.output_flag.iter().zip(&of).filter(|(a, b)| a != b).count();
            assert_eq!(bad, 0, "{name} {}: output flag differs at {bad} pixels", vo.variable.name());
            line += &format!(" {}:{:.0e}", vo.variable.name(), e.max(u));
            overall = overall.max(e).max(u);
        }
        println!("{line}  (largest relative difference per variable; all flags identical)");
    }
    println!("overall largest relative difference: {overall:.2e}");
    assert!(overall < 1e-12, "difference {overall:e} is more than floating-point rounding");
}
