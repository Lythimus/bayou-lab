"""Tests for the TEMPO granule fetch: catalogue paging, resume, validation, password handling."""
import datetime as dt
import os

import pytest

import sno2

NAMES = ["TEMPO_NO2_L3_V04_20230802T151249Z_S001", "TEMPO_NO2_L3_V04_20230803T010000Z_S012",
         "TEMPO_NO2_L3_V04_20230803T151249Z_S001"]


def granule(path, lat0=28.61, lon0=-98.89, nlat=240):
    import netCDF4
    import numpy as np
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("time", 1)
        ds.createDimension("latitude", nlat)
        ds.createDimension("longitude", 504)
        ds.createVariable("latitude", "f4", ("latitude",))[:] = lat0 + 0.02 * np.arange(nlat)
        ds.createVariable("longitude", "f4", ("longitude",))[:] = lon0 + 0.02 * np.arange(504)
        dims = ("time", "latitude", "longitude")
        for v in sno2.TEMPO_VARS:
            ds.createVariable(v, "f4", dims)[:] = np.zeros((1, nlat, 504))


@pytest.fixture
def served(tmp_path, monkeypatch):
    good = tmp_path / "good.nc4"
    granule(good)
    state = {"bytes": good.read_bytes(), "asked": []}
    monkeypatch.setattr(sno2, "tempo_catalogue", lambda start, end: list(NAMES))
    monkeypatch.setattr(sno2, "earthdata_session", lambda: None)

    def get(session, name):
        state["asked"].append(name)
        return state["bytes"]

    monkeypatch.setattr(sno2, "tempo_download", get)
    return state


D1, D2 = dt.date(2023, 8, 2), dt.date(2023, 8, 3)


def test_fetches_what_is_missing_and_resumes(served, tmp_path):
    out = tmp_path / "tempo"
    out.mkdir()
    granule(out / f"{NAMES[0]}.nc4")
    sno2.fetch_tempo(out, D1, D2, workers=1, yes=True)
    assert sorted(served["asked"]) == NAMES[1:]
    assert sorted(p.name for p in out.iterdir()) == [f"{n}.nc4" for n in NAMES]
    served["asked"].clear()
    sno2.fetch_tempo(out, D1, D2, workers=1, yes=True)
    assert not served["asked"]


def test_login_page_is_not_saved(served, tmp_path):
    served["bytes"] = b"<html>Earthdata Login</html>"
    with pytest.raises(SystemExit, match="3 granules failed"):
        sno2.fetch_tempo(tmp_path / "t", D1, D2, workers=1, yes=True)
    assert not list((tmp_path / "t").glob("*"))


def test_wrong_box_is_refused(tmp_path):
    p = tmp_path / "g.nc4"
    granule(p, lat0=30.0)
    with pytest.raises(ValueError, match="box"):
        sno2.check_granule(p)
    granule(p, nlat=100)
    with pytest.raises(ValueError, match="box"):
        sno2.check_granule(p)


def test_damaged_scan_is_refused(tmp_path, monkeypatch):
    """A file that opens and shows the right shapes, but whose values no longer decompress."""
    import netCDF4
    import numpy as np
    p = tmp_path / "g.nc4"
    granule(p)
    with netCDF4.Dataset(p, "a") as ds:
        v = ds.createVariable("noise", "f4", ("time", "latitude", "longitude"), zlib=True)
        v[:] = np.random.default_rng(0).random((1, 240, 504))
    monkeypatch.setattr(sno2, "TEMPO_VARS", [*sno2.TEMPO_VARS, "noise"])
    sno2.check_granule(p)
    raw = bytearray(p.read_bytes())
    raw[-200_000:-150_000] = bytes(50_000)      # inside the compressed noise
    p.write_bytes(raw)
    with netCDF4.Dataset(p) as ds:
        assert ds["noise"].shape == (1, 240, 504)
    with pytest.raises(RuntimeError):
        sno2.check_granule(p)


def test_gate_needs_yes(served, tmp_path, monkeypatch):
    monkeypatch.setattr(sno2, "GATE_BYTES", 1e6)
    with pytest.raises(SystemExit, match="--yes"):
        sno2.fetch_tempo(tmp_path / "t", D1, D2, workers=1, yes=False)
    assert not served["asked"]


def test_catalogue_pages_and_keeps_local_days(monkeypatch):
    class R:
        def __init__(self, names, after):
            self.headers = {"CMR-Search-After": after} if after else {}
            self.names = names

        def raise_for_status(self):
            pass

        def json(self):
            return {"items": [{"umm": {"GranuleUR": n + ".nc"}} for n in self.names]}

    pages = [R(NAMES[:2], "x"), R(NAMES[2:], "y"), R([], None)]
    import requests
    monkeypatch.setattr(requests, "get", lambda *a, **k: pages.pop(0))
    # 2023-08-03T01:00Z is the evening of August 2 in local time.
    assert sno2.tempo_catalogue(D1, D1) == NAMES[:2]


def test_password_only_to_the_login_host(monkeypatch):
    import requests
    monkeypatch.setattr(sno2, "earthdata_login", lambda: ("user", "secret"))
    s = sno2.earthdata_session()

    def redirected(url):
        req = requests.Request("GET", url, headers={"Authorization": "Basic stale"}).prepare()
        s.rebuild_auth(req, None)
        return req.headers.get("Authorization")

    assert redirected("https://urs.earthdata.nasa.gov/oauth/authorize?x=1").startswith("Basic ")
    assert redirected("https://opendap.earthdata.nasa.gov/x") is None
    assert redirected("https://urs.earthdata.nasa.gov.example.com/x") is None
    assert redirected("http://urs.earthdata.nasa.gov/x") is None
    first = s.prepare_request(requests.Request("GET", "https://opendap.earthdata.nasa.gov/x"))
    assert "Authorization" not in first.headers


@pytest.mark.net
def test_live_granule_matches_row1(tmp_path):
    """One real granule, about 1.4 MB; needs the Earthdata login and SNO2_TEMPO."""
    import netCDF4
    import numpy as np
    ref = os.environ.get("SNO2_TEMPO")
    if not ref:
        pytest.skip("SNO2_TEMPO not set")
    p = tmp_path / "g.nc4"
    p.write_bytes(sno2.tempo_download(sno2.earthdata_session(), NAMES[0]))
    sno2.check_granule(p)
    with netCDF4.Dataset(p) as a, netCDF4.Dataset(f"{ref}/{NAMES[0]}.nc4") as b:
        for v in sno2.TEMPO_VARS:
            assert np.ma.allequal(a[v][:], b[v][:])
