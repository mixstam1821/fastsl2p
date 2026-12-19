"""Streaming from a STAC catalogue: search, and maps computed from cloud-optimized GeoTIFFs read
with HTTP range requests. Runs against a local mock of Earth Search (tests/stac_server.py) that
serves the test scene (tests/data/stac, made by tools/make_test_stac.py)."""

import os
from pathlib import Path

import numpy as np
import pytest

# local test server: never through a proxy (set before fastsl2p makes its first request)
os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost"

fastsl2p = pytest.importorskip("fastsl2p")
import stac_server  # noqa: E402  (tests/ is on sys.path, see pytest.ini)

DATA = Path(__file__).parent / "data"
SAFE = next((DATA / "safe").glob("*.SAFE"))
ITEM = DATA / "stac" / "item.json"
BBOX = (18.45, 54.40, 18.60, 54.48)


@pytest.fixture(scope="module")
def api():
    srv, url = stac_server.start()
    yield f"{url}/v1"
    srv.shutdown()


@pytest.mark.parametrize("res", [20, 10])
def test_local_item_equals_safe(res):
    a = fastsl2p.run(ITEM, resolution=res, mask_clouds=True, dtype="float64")
    b = fastsl2p.run(SAFE, resolution=res, mask_clouds=True, dtype="float64")
    assert a.grid == b.grid
    assert np.array_equal(a.input_flag, b.input_flag)
    for v in a:
        assert np.array_equal(a[v].estimate, b[v].estimate, equal_nan=True)
        assert np.array_equal(a[v].uncertainty, b[v].uncertainty, equal_nan=True)
    assert "STAC" in a.offset and a.info.name == "S2B_T34UCF_20230823T095559_L2A"


def test_search(api):
    scenes = fastsl2p.search(BBOX, "2023-08-01/2023-08-31", api=api)
    # three pages: the 2nd via a POST next link with a body, the 3rd via a GET next link
    assert [s.id for s in scenes] == ["S2B_T34UCF_20230823T095559_L2A", "S2B_T34UCF_20230824T095559_L2A", "S2B_T34UCF_20230825T095559_L2A"]
    s = scenes[0]
    assert s.datetime.startswith("2023-08-23T10:05")  # the item time, later than the id's
    assert (s.date, s.tile, s.cloud_cover, s.coverage, s.processing_baseline) == ("2023-08-23", "T34UCF", 6.86, 1.0, "05.09")
    assert s.href.endswith("/items/S2B_T34UCF_20230823T095559_L2A")
    assert [x.id for x in fastsl2p.search(BBOX, "2023-08-01/2023-08-31", max_cloud=20, api=api)] == [s.id, scenes[2].id]
    assert len(fastsl2p.search(BBOX, "2023-08-01/2023-08-31", limit=2, api=api)) == 2
    assert fastsl2p.Scene.from_json(s.json) == s.__class__(**{**s.__dict__, "coverage": None})
    assert fastsl2p.search((0, 0, 1, 1), "2023-08-01/2023-08-31", api=api) == []  # box outside the footprint


def test_stream_a_scene_equals_local(api):
    stac_server.Handler.requests.clear()
    scene = fastsl2p.search(BBOX, "2023-08-23", api=api)[0]
    m = fastsl2p.run(scene, ["LAI", "CCC"], bbox=BBOX, resolution=10, mask_clouds=True, dtype="float64")
    local = fastsl2p.run(SAFE, ["LAI", "CCC"], bbox=BBOX, resolution=10, mask_clouds=True, dtype="float64")
    assert m.window == local.window and m.grid == local.grid
    for v in ("LAI", "CCC"):
        assert np.array_equal(m[v].estimate, local[v].estimate, equal_nan=True)
    # only parts of the image files were read: every .tif request was a range request
    tif = [r for r in stac_server.Handler.requests if r[1].endswith(".tif")]
    assert tif and all(r[2] and r[2].startswith("bytes=") for r in tif)
    # by id, and by item URL
    by_id = fastsl2p.run("S2B_T34UCF_20230823T095559_L2A", "LAI", bbox=BBOX, resolution=10, mask_clouds=True, dtype="float64", api=api)
    by_url = fastsl2p.run(scene.href, "LAI", bbox=BBOX, resolution=10, mask_clouds=True, dtype="float64")
    assert np.array_equal(by_id["LAI"].estimate, m["LAI"].estimate, equal_nan=True)
    assert np.array_equal(by_url["LAI"].estimate, m["LAI"].estimate, equal_nan=True)
    i = fastsl2p.info(scene)
    assert i.tile == "T34UCF" and i.grids[10].shape == (220, 220) and "streamed" in str(i)


def test_files_and_command_line(api, tmp_path):
    scene = fastsl2p.search(BBOX, "2023-08-23", api=api)[0]
    paths = fastsl2p.run_to_files(scene, tmp_path / "py", "fCOVER", bbox=BBOX, png=True)
    assert [p.name for p in paths] == ["T34UCF_20230823T095559_20m_fCOVER.tif", "T34UCF_20230823T095559_20m_fCOVER.png", "T34UCF_20230823T095559_20m_flags.tif"]
    out = tmp_path / "cli"
    code = fastsl2p.main(["search", "--api", api, "--bbox", ",".join(map(str, BBOX)), "--dates", "2023-08-01/2023-08-31", "--run", "-v", "LAI", "-q", "-o", str(out)])
    assert code == 0
    assert sorted(p.name for p in out.iterdir()) == [
        "T34UCF_20230823T095559_20m_LAI.tif", "T34UCF_20230823T095559_20m_flags.tif",
        "T34UCF_20230824T095559_20m_LAI.tif", "T34UCF_20230824T095559_20m_flags.tif",
        "T34UCF_20230825T095559_20m_LAI.tif", "T34UCF_20230825T095559_20m_flags.tif",
    ]
    assert fastsl2p.main(["search", "--bbox", "1,2,3,4"]) == 2  # --dates missing


def test_errors(api):
    with pytest.raises(fastsl2p.Fastsl2pError, match="404"):
        fastsl2p.run("S2B_T34UCF_20990101T000000_L2A", "LAI", api=api)
    with pytest.raises(fastsl2p.Fastsl2pError):
        fastsl2p.search(BBOX, "2023-08-01/2023-08-31", api=api + "/nothing")
