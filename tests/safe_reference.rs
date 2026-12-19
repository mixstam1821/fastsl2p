//! Whole-product test: reads tests/data/safe (real Sentinel-2 metadata of tile T34UCF, generated
//! JPEG2000 bands, see tools/make_test_safe.py) with fastsl2p's reader and compares all six
//! variables at 20 m and 10 m with SL2P-PYTHON run on the same product with its own reader
//! (tools/make_safe_reference.py).

use std::path::PathBuf;

use fastsl2p::safe::Product;
use fastsl2p::{Resolution, Sl2p, Variable};

fn data() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/safe")
}

fn product() -> Product {
    let safe = std::fs::read_dir(data()).unwrap().map(|e| e.unwrap().path()).find(|p| p.extension().is_some_and(|e| e == "SAFE")).unwrap();
    Product::open(safe).unwrap()
}

fn f64s(p: PathBuf) -> Vec<f64> {
    std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display())).chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
}

#[test]
fn metadata() {
    let p = product();
    let r = p.radiometry.as_ref().unwrap();
    assert_eq!(r.processing_baseline.as_deref(), Some("05.09"));
    assert_eq!(r.quantification, 10000.0);
    assert!(r.has_offsets && r.offsets.iter().all(|&o| o == -1000.0));
    let g = p.georef(20).unwrap();
    assert_eq!((g.epsg, g.ulx, g.uly, g.width, g.height), (32634, 300000.0, 6100020.0, 110, 110));
    let g10 = p.georef(10).unwrap();
    assert_eq!((g10.width, g10.height), (220, 220));
    // sun angles: complete grid; view angles of B8 merged from detectors 5..11
    assert!(p.angles_23[0].iter().all(|v| v.is_finite()));
    assert!(p.angles_23[2].iter().filter(|v| v.is_finite()).count() > 400);
}

#[test]
fn identical_to_sl2p_python() {
    let p = product();
    let r = p.radiometry.as_ref().unwrap();
    let angles = p.angle_grids();
    let mut worst = 0f64;
    for (res, dir) in [(Resolution::S2_20m, "20m"), (Resolution::S2_10m, "10m")] {
        let bands = p.read_bands(res, None).unwrap();
        let offs: Vec<f64> = res.bands().iter().map(|b| r.offset(b).unwrap()).collect();
        let sl2p = Sl2p::new(res).with_band_offsets(&offs).unwrap().with_scale(1.0 / r.quantification);
        let scene = bands.scene(&angles);
        let out = sl2p.run::<f64>(&scene, &Variable::ALL).unwrap();
        let n = scene.width * scene.height;
        let rd = data().join("reference").join(dir);
        assert_eq!(out.input_flag, std::fs::read(rd.join("inflag.u8")).unwrap(), "{dir} input flag");
        for vo in &out.variables {
            let name = vo.variable.name();
            let want = f64s(rd.join(format!("{name}.f64")));
            assert_eq!(want.len(), 2 * n);
            for (got, w) in vo.estimate.iter().chain(&vo.uncertainty).zip(&want) {
                if w.is_nan() {
                    assert!(got.is_nan(), "{dir} {name}: NaN expected");
                } else {
                    worst = worst.max((got - w).abs() / w.abs().max(1.0));
                }
            }
            assert_eq!(vo.output_flag, std::fs::read(rd.join(format!("{name}_outflag.u8"))).unwrap(), "{dir} {name} output flag");
        }
    }
    eprintln!("largest relative difference to SL2P-PYTHON: {worst:.2e}");
    assert!(worst < 1e-12, "{worst}");
}

#[test]
fn strips_equal_whole() {
    let p = product();
    let angles = p.angle_grids();
    let bands = p.read_bands(Resolution::S2_20m, None).unwrap();
    let scene = bands.scene(&angles);
    let s = Sl2p::new(Resolution::S2_20m);
    let whole = s.run::<f64>(&scene, &[Variable::Lai]).unwrap();
    let mut est = Vec::new();
    for r0 in (0..110).step_by(37) {
        let part = s.run_rows::<f64>(&scene, r0..(r0 + 37).min(110), &[Variable::Lai]).unwrap();
        est.extend_from_slice(&part.variables[0].estimate);
    }
    assert!(est.iter().zip(&whole.variables[0].estimate).all(|(a, b)| a.to_bits() == b.to_bits()));
}

#[test]
fn nodata_mask() {
    let p = product();
    let angles = p.angle_grids();
    let bands = p.read_bands(Resolution::S2_20m, None).unwrap();
    let scene = bands.scene(&angles);
    let o = Sl2p::new(Resolution::S2_20m).with_nodata_mask(true).run::<f32>(&scene, &[Variable::Lai]).unwrap();
    let mut masked = 0;
    for i in 0..110 * 110 {
        let nodata = bands.data.iter().any(|b| b[i] == 0);
        assert_eq!(o.variables[0].estimate[i].is_nan(), nodata);
        if nodata {
            masked += 1;
            assert_eq!((o.input_flag[i], o.variables[0].output_flag[i]), (2, 0));
        }
    }
    assert!(masked > 100, "the test product has a no-data corner");
}

/// A window gives exactly the values of the full tile in that window.
#[test]
fn window_equals_crop_of_full_tile() {
    use fastsl2p::safe::Window;
    let p = product();
    let angles = p.angle_grids();
    for res in [Resolution::S2_20m, Resolution::S2_10m] {
        let full = p.read_bands(res, None).unwrap();
        let fo = Sl2p::new(res).run::<f64>(&full.scene(&angles), &[Variable::Lai, Variable::Ccc]).unwrap();
        let fw = full.georef.width;
        let w = Window { col0: 13, row0: 27, col1: 71, row1: 90 };
        let part = p.read_bands(res, Some(w)).unwrap();
        assert_eq!((part.georef.width, part.georef.height), (58, 63));
        assert_eq!(part.georef.ulx, full.georef.ulx + 13.0 * full.georef.xdim);
        let po = Sl2p::new(res).run::<f64>(&part.scene(&angles), &[Variable::Lai, Variable::Ccc]).unwrap();
        for j in 0..63 {
            for i in 0..58 {
                let (a, b) = (j * 58 + i, (27 + j) * fw + 13 + i);
                assert_eq!(part.data[0][a], full.data[0][b]);
                assert_eq!(po.input_flag[a], fo.input_flag[b]);
                for k in 0..2 {
                    assert_eq!(po.variables[k].estimate[a].to_bits(), fo.variables[k].estimate[b].to_bits());
                    assert_eq!(po.variables[k].uncertainty[a].to_bits(), fo.variables[k].uncertainty[b].to_bits());
                }
            }
        }
    }
}

/// The product read from a zip file (as downloaded) is the same as the unpacked folder.
#[test]
fn zip_equals_folder() {
    use std::io::Write;
    let p = product();
    let dir = std::env::temp_dir().join(format!("fastsl2p-zip-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let zpath = dir.join(format!("{}.zip", p.info.name));
    {
        let safe = std::fs::read_dir(data()).unwrap().map(|e| e.unwrap().path()).find(|p| p.extension().is_some_and(|e| e == "SAFE")).unwrap();
        let root = safe.parent().unwrap().to_path_buf();
        let mut zw = zip::ZipWriter::new(std::fs::File::create(&zpath).unwrap());
        let mut stack = vec![safe];
        while let Some(d) = stack.pop() {
            for e in std::fs::read_dir(&d).unwrap() {
                let path = e.unwrap().path();
                let name = path.strip_prefix(&root).unwrap().to_string_lossy().replace('\\', "/");
                if path.is_dir() {
                    zw.add_directory(format!("{name}/"), zip::write::SimpleFileOptions::default()).unwrap();
                    stack.push(path);
                } else {
                    let method = if name.ends_with(".xml") { zip::CompressionMethod::Deflated } else { zip::CompressionMethod::Stored };
                    zw.start_file(name, zip::write::SimpleFileOptions::default().compression_method(method)).unwrap();
                    zw.write_all(&std::fs::read(&path).unwrap()).unwrap();
                }
            }
        }
        zw.finish().unwrap();
    }
    let z = Product::open(&zpath).unwrap();
    assert_eq!(z.info.name, p.info.name);
    assert_eq!(z.info.stem, "T34UCF_20230823T095559");
    assert_eq!(z.info.tile.as_deref(), Some("T34UCF"));
    assert_eq!(z.radiometry.as_ref().unwrap().offsets, p.radiometry.as_ref().unwrap().offsets);
    for res in [Resolution::S2_20m, Resolution::S2_10m] {
        assert!(z.read_bands(res, None).unwrap().data == p.read_bands(res, None).unwrap().data);
        assert_eq!(z.read_scl(res, None).unwrap(), p.read_scl(res, None).unwrap());
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// SCL at 10 m repeats each 20 m class over 2 x 2 pixels, also for odd windows.
#[test]
fn scl_on_both_grids() {
    use fastsl2p::safe::Window;
    let p = product();
    let s20 = p.read_scl(Resolution::S2_20m, None).unwrap();
    let s10 = p.read_scl(Resolution::S2_10m, None).unwrap();
    assert_eq!((s20.len(), s10.len()), (110 * 110, 220 * 220));
    for j in 0..220 {
        for i in 0..220 {
            assert_eq!(s10[j * 220 + i], s20[(j / 2) * 110 + i / 2]);
        }
    }
    let w = Window { col0: 5, row0: 7, col1: 40, row1: 33 };
    let sw = p.read_scl(Resolution::S2_10m, Some(w)).unwrap();
    for j in 0..26 {
        for i in 0..35 {
            assert_eq!(sw[j * 35 + i], s10[(7 + j) * 220 + 5 + i]);
        }
    }
    // the test product has clouds (9), water (6), vegetation (4), soil (5) and no data (0)
    for c in [0u8, 4, 5, 6, 9] {
        assert!(s20.contains(&c), "class {c}");
    }
}

/// The same scene from the cloud layout (STAC item + COGs: deflate, LZW, ZSTD, uncompressed,
/// tiled; tests/data/stac, made by tools/make_test_stac.py) gives the same bands and maps.
#[test]
fn stac_cogs_equal_safe() {
    use fastsl2p::safe::Window;
    use fastsl2p::stac::{RemoteProduct, StacItem};
    let p = product();
    let item = StacItem::load(data().parent().unwrap().join("stac/item.json").to_str().unwrap()).unwrap();
    assert_eq!(item.tile.as_deref(), Some("T34UCF"));
    assert_eq!(item.epsg, Some(32634));
    let r = RemoteProduct::open(item).unwrap();
    assert_eq!(r.info.stem, p.info.stem);
    assert_eq!(r.info.spacecraft.as_deref(), Some("Sentinel-2B"));
    assert_eq!(r.radiometry("B8A"), (-1000.0, 1e-4));
    assert_eq!(r.angles_23, p.angles_23);
    for res in [Resolution::S2_20m, Resolution::S2_10m] {
        for w in [None, Some(Window { col0: 3, row0: 31, col1: 70, row1: 77 })] {
            let a = r.read_bands(res, w).unwrap();
            let b = p.read_bands(res, w).unwrap();
            assert_eq!(a.georef, b.georef);
            assert!(a.data == b.data, "{res:?} {w:?}");
            assert_eq!(r.read_scl(res, w).unwrap(), p.read_scl(res, w).unwrap());
        }
    }
}

#[test]
fn cog_reader_windows() {
    use fastsl2p::cog::Cog;
    use fastsl2p::safe::Window;
    let p = product();
    let dir = data().parent().unwrap().join("stac/cogs");
    // B05: LZW, 32 px tiles; B06: ZSTD; B07: uncompressed; B8A: deflate + predictor, 128 px COG
    for band in ["B05", "B06", "B07", "B8A"] {
        let cog = Cog::open(dir.join(format!("{band}.tif")).to_str().unwrap()).unwrap();
        assert_eq!((cog.width, cog.height, cog.bits), (110, 110, 16));
        let g = cog.georef.clone().unwrap();
        assert_eq!((g.epsg, g.ulx, g.uly), (32634, 300000.0, 6100020.0));
        let (_, _, want) = p.read_band(band, 20, None).unwrap();
        assert_eq!(cog.read_all().unwrap(), want, "{band}");
        let w = Window { col0: 31, row0: 1, col1: 97, row1: 33 };
        let part = cog.read_window(w).unwrap();
        for j in 0..w.height() {
            assert_eq!(&part[j * 66..(j + 1) * 66], &want[(1 + j) * 110 + 31..(1 + j) * 110 + 97]);
        }
    }
    assert!(Cog::open(data().join("reference/20m/LAI.f64").to_str().unwrap()).is_err());
}
