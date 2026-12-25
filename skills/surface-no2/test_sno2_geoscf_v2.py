"""Tests for the GEOS-CF v2 hindcast fetch: synthetic files served through a fake range reader."""
import datetime as dt

import pytest

import sno2

h5py = pytest.importorskip("h5py")

UNITS = {"PM25_RH35": "ug m-3", "ZPBL": "m"}


def hour_value(feat, stamp):
    """A distinct value per variable and hour, small enough for float32 to hold."""
    return (sno2.GCF2_FEATS.index(feat) + 1) * 100 + stamp.day * 24 + stamp.hour


@pytest.fixture
def server(tmp_path, monkeypatch):
    """Hindcast files on a grid that is NOT the global one, so index-based cropping would fail."""
    import numpy as np
    files, requests_made = {}, []
    lat, lon = np.arange(27.0, 35.01, 0.25), np.arange(-101.0, -86.99, 0.25)

    def add(coll, stamp, units=None, begin_time=None, fill_at=None):
        p = tmp_path / f"{coll}_{stamp:%Y%m%d_%H}.nc4"
        with h5py.File(p, "w") as f:
            f["lat"], f["lon"] = lat, lon
            f["time"] = np.zeros(1, "f4")
            f["time"].attrs["begin_date"] = np.array([int(f"{stamp:%Y%m%d}")], "i4")
            f["time"].attrs["begin_time"] = np.array(
                [begin_time if begin_time is not None else int(f"{stamp:%H%M}00")], "i4")
            for feat, (c, var, _, unit) in sno2.GCF2_VARS.items():
                if c != coll:
                    continue
                a = np.full((len(lat), len(lon)), hour_value(feat, stamp), "f4")
                a += np.where(np.isclose(lat, 30.0), 0.5, 0.0)[:, None]      # a row marker
                if fill_at == stamp.hour:
                    a[:] = 1e15
                a = a[None, None] if c != "met" else a[None]
                d = f.create_dataset(var, data=a, chunks=a.shape, compression="gzip", shuffle=True)
                d.attrs["units"] = np.bytes_((units or {}).get(var, unit))
        files[sno2.gcf2_url(coll, stamp)] = p.read_bytes()

    def day(d, **kw):
        for stamp in sno2.gcf2_stamps(d):
            for coll in ("aqc", "chm", "met"):
                add(coll, stamp, **kw)

    def fake_get(url, a, b):
        requests_made.append((url, a, b))
        if url not in files:
            raise FileNotFoundError(url)
        raw = files[url]
        return raw[a:b], len(raw)

    monkeypatch.setattr(sno2, "range_get", fake_get)
    return type("Server", (), {"files": files, "day": staticmethod(day), "requests": requests_made})


D1, D2 = dt.date(2023, 8, 2), dt.date(2023, 8, 3)


def test_stamps_cover_one_local_day():
    s = sno2.gcf2_stamps(D1)
    assert len(s) == 24
    assert s[0] == dt.datetime(2023, 8, 2, 6, 30) and s[-1] == dt.datetime(2023, 8, 3, 5, 30)


def test_url_matches_the_archive():
    assert sno2.gcf2_url("aqc", dt.datetime(2023, 8, 2, 0, 30)) == (
        "https://portal.nccs.nasa.gov/datashare/gmao/geos-cf/v2_hindcast/ana/Y2023/M08/D02/"
        "CF2_hindcast.aqc_tavg_1hr_glo_L1440x721_slv.20230802_0030z.R0.nc4")


def test_features_and_scales_match_v1():
    assert list(sno2.GCF2_VARS) == list(sno2.GCF_VARS)
    for f in sno2.GCF_VARS:
        assert sno2.GCF2_VARS[f][2] == sno2.GCF_VARS[f][2]


def test_fetch_writes_daily_npz_like_v1(server, tmp_path):
    import numpy as np
    server.day(D1)
    server.day(D2)
    sno2.fetch_geoscf_v2(tmp_path, D1, D2, workers=1, yes=True)
    z = np.load(tmp_path / "geoscf" / "daily.npz")
    (la0, la1), (lo0, lo1) = sno2.GCF_LAT, sno2.GCF_LON
    assert np.allclose(z["lat"], -90 + 0.25 * np.arange(la0, la1 + 1))     # v1's axes exactly
    assert np.allclose(z["lon"], -180 + 0.25 * np.arange(lo0, lo1 + 1))
    assert list(z["dates"]) == ["2023-08-02", "2023-08-03"]
    for f in sno2.GEOS_FEATS:
        assert z[f].shape == (2, 21, 43) and z[f].dtype == np.float32
        for k, d in enumerate((D1, D2)):
            want = np.mean([hour_value(f, s) for s in sno2.gcf2_stamps(d)]) * sno2.GCF2_VARS[f][2]
            assert np.allclose(z[f][k, 0], want, rtol=1e-6)
            row30 = int(np.flatnonzero(z["lat"] == 30.0)[0])
            assert np.allclose(z[f][k, row30], want + 0.5 * sno2.GCF2_VARS[f][2], rtol=1e-6)


def test_missing_hour_fails_and_writes_no_daily(server, tmp_path):
    server.day(D1)
    del server.files[sno2.gcf2_url("met", dt.datetime(2023, 8, 2, 12, 30))]
    with pytest.raises(SystemExit, match="2023-08-02"):
        sno2.fetch_geoscf_v2(tmp_path, D1, D1, workers=1, yes=True)
    assert not (tmp_path / "geoscf" / "daily.npz").exists()
    assert not list((tmp_path / "geoscf").rglob("2023-08-02*"))


def test_resume_skips_finished_days(server, tmp_path):
    server.day(D1)
    sno2.fetch_geoscf_v2(tmp_path, D1, D1, workers=1, yes=True)
    server.day(D2)
    server.requests.clear()
    sno2.fetch_geoscf_v2(tmp_path, D1, D2, workers=1, yes=True)
    want = {sno2.gcf2_url(c, s) for c in ("aqc", "chm", "met") for s in sno2.gcf2_stamps(D2)}
    assert {u for u, _, _ in server.requests} == want


def test_wrong_units_or_time_refused(server, tmp_path):
    server.day(D1, units={"NO2": "kg kg-1"})
    with pytest.raises(SystemExit):
        sno2.fetch_geoscf_v2(tmp_path, D1, D1, workers=1, yes=True)
    server.day(D1, begin_time=3000)
    with pytest.raises(SystemExit):
        sno2.fetch_geoscf_v2(tmp_path, D1, D1, workers=1, yes=True)


def test_fill_hour_makes_the_day_missing(server, tmp_path):
    import numpy as np
    server.day(D1, fill_at=12)
    sno2.fetch_geoscf_v2(tmp_path, D1, D1, workers=1, yes=True)
    assert np.isnan(np.load(tmp_path / "geoscf" / "daily.npz")["geos_no2"]).all()


def test_refuses_to_replace_v1(server, tmp_path):
    import numpy as np
    (tmp_path / "geoscf").mkdir()
    np.savez(tmp_path / "geoscf" / "daily.npz", dates=np.array(["2023-08-02"]))
    with pytest.raises(SystemExit, match="v1"):
        sno2.fetch_geoscf_v2(tmp_path, D1, D1, workers=1, yes=True)
    assert not server.requests


def test_size_stated_and_gated(server, tmp_path, capsys):
    with pytest.raises(SystemExit, match="--yes"):
        sno2.fetch_geoscf_v2(tmp_path, D1, D2, workers=1, yes=False)
    assert not server.requests


T0, T1 = dt.datetime(2025, 8, 4, 9, 30), dt.datetime(2026, 1, 11, 5, 30)


@pytest.fixture
def analysis(monkeypatch):
    """The running analysis: same values per hour as the hindcast fixture would give."""
    import numpy as np
    asked = []

    def hours(stamps):
        asked.extend(stamps)
        return {f: np.stack([np.full((21, 43), hour_value(f, t), "f4") for t in stamps])
                for f in sno2.GCF2_FEATS}

    monkeypatch.setattr(sno2, "gcf2_ana_hours", hours)
    monkeypatch.setattr(sno2, "gcf2_ana_span", lambda coll="aqc": (T0, T1))
    return asked


def test_join_day_uses_each_hour_once(server, analysis):
    d = dt.date(2025, 8, 4)
    server.day(d)
    got = sno2.gcf2_day(d)
    stamps = sno2.gcf2_stamps(d)
    assert analysis == stamps[3:] and analysis[0] == T0
    assert {u for u, _, _ in server.requests} == {sno2.gcf2_url(c, t) for t in stamps[:3]
                                                  for c in ("aqc", "chm", "met")}
    assert [float(x) for x in got["ZPBL"][:, 0, 0]] == [hour_value("ZPBL", t) for t in stamps]


def test_days_either_side_use_one_source(server, analysis):
    server.day(dt.date(2025, 8, 3))
    sno2.gcf2_day(dt.date(2025, 8, 3))
    assert not analysis
    server.requests.clear()
    sno2.gcf2_day(dt.date(2025, 8, 5))
    assert len(analysis) == 24 and not server.requests


def test_day_past_the_analysis_refused(server, analysis, tmp_path):
    with pytest.raises(SystemExit, match="2026-01-11"):
        sno2.fetch_geoscf_v2(tmp_path, dt.date(2026, 1, 1), dt.date(2026, 1, 11), workers=1, yes=True)


def test_end_date_guard_depends_on_the_source(tmp_path):
    import numpy as np
    from types import SimpleNamespace
    (tmp_path / "geoscf").mkdir()
    a = SimpleNamespace(data=str(tmp_path), start=None, end="2026-03-01")
    np.savez(tmp_path / "geoscf" / "daily.npz", dates=np.array(["2025-12-31"]))
    with pytest.raises(SystemExit, match="v1 ends"):
        sno2._period(a)
    np.savez(tmp_path / "geoscf" / "daily.npz", dates=np.array(["2026-03-01"]), source=np.array("v2"))
    assert sno2._period(a)[1] == dt.date(2026, 3, 1)


def test_analysis_span_reads_the_time_axis(monkeypatch):
    """lon and lat blocks carry their own grads_size, minimum and maximum."""
    import requests
    block = '    %s {\n        String grads_size "%s";\n        String minimum "%s";\n        String maximum "%s";\n    }\n'
    text = "Attributes {\n" + block % ("lon", 1440, -180, 179.75) + block % (
        "time", 25, "09:30z04aug2025", "09:30z05aug2025") + "}"
    monkeypatch.setattr(requests, "get", lambda *a, **k: type(
        "R", (), {"text": text, "raise_for_status": lambda self: None})())
    assert sno2.gcf2_ana_span() == (T0, T0 + dt.timedelta(hours=24))


@pytest.mark.net
def test_live_join_reads_the_right_hour():
    """The analysis starts the hour after the hindcast ends, and the server's box equals the same
    box cut from NASA's own file. The two runs' values do differ there (SKILL.md, Limits), so
    agreement across the join is deliberately not asserted."""
    import numpy as np
    t = sno2.GCF2_HINDCAST_END + dt.timedelta(hours=1)
    assert sno2.gcf2_ana_span()[0] == t
    got = sno2.gcf2_ana_hours([t])
    url = ("https://portal.nccs.nasa.gov/datashare/gmao/geos-cf/v2/ana/Y2025/M08/D04/GEOS.cf.ana."
           "%s_tavg_1hr_glo_L1440x721_slv.20250804_0930z.nc4")
    lat, lon = sno2.gcf_axes()
    for coll, var, feat in (("aqc", "NO2", "geos_no2"), ("met", "ZPBL", "ZPBL")):
        with h5py.File(sno2.RangeFile(url % coll), "r") as f:
            a = f[var][...]
            box = a.reshape(a.shape[-2:])[sno2._axis_slice(f["lat"][:], lat, "lat"),
                                          sno2._axis_slice(f["lon"][:], lon, "lon")]
        assert np.allclose(got[feat][0], box, rtol=1e-5)


@pytest.mark.net
def test_live_hour_reads():
    """One real hour, about 9 MB."""
    a = sno2.gcf2_hour(dt.datetime(2023, 8, 2, 12, 30))
    assert set(a) == set(sno2.GEOS_FEATS)
    assert all(v.shape == (21, 43) for v in a.values())
    assert 1e-12 < a["geos_no2"].mean() < 1e-7 and 50 < a["ZPBL"].mean() < 5000


def test_grid_tier_by_source_and_end():
    passed_day, analysis_day = dt.date(2025, 8, 3), dt.date(2025, 8, 4)
    # The last hindcast hour is 08:30Z on 2025-08-04, inside that local day.
    assert sno2.gcf2_stamps(passed_day)[-1] <= sno2.GCF2_HINDCAST_END < sno2.gcf2_stamps(analysis_day)[-1]
    assert sno2.grid_tier(True, "v2", passed_day) == ("published method", None)
    tier, msg = sno2.grid_tier(True, "v2", analysis_day)
    assert tier == "exploratory" and msg.startswith("UNVALIDATED")
    assert sno2.grid_tier(True, "v1", dt.date(2025, 12, 31)) == ("published method", None)
    tier, msg = sno2.grid_tier(False, "v2", passed_day)
    assert tier == "exploratory" and msg.startswith("UNVALIDATED")
    assert set(sno2.PASS_RULE_DATE) == {"v1", "v2"}
