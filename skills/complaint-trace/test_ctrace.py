"""Tests for complaint-trace. Offline by default; `-m net` calls public services, `-m hysplit` runs HYSPLIT."""
import os
import types

import numpy as np
import pandas as pd
import pytest

import ctrace
import ctrace_core as core


def _utc(s):
    return pd.Timestamp(s, tz="UTC")


def _hourly(rows):
    return pd.DataFrame(
        [
            {"hour_utc": _utc(h), "ws": ws, "wd": wd, "n_obs": 4,
             "calm": ws < 0.5, "variable": wd is None or np.isnan(wd)}
            for h, ws, wd in rows
        ]
    )


# --- time ----------------------------------------------------------------------------------

def test_to_utc_cdt_cst():
    assert core.to_utc("2024-07-01 14:00")["utc"] == _utc("2024-07-01 19:00")
    assert core.to_utc("2024-12-01 14:00")["utc"] == _utc("2024-12-01 20:00")


def test_to_utc_ambiguous_flagged():
    r = core.to_utc("2024-11-03 01:30")
    assert r["ambiguous"] is True
    assert r["utc"] == _utc("2024-11-03 06:30")
    assert r["alt_utc"] == _utc("2024-11-03 07:30")


def test_to_utc_unambiguous_has_no_alt():
    r = core.to_utc("2024-07-01 14:00")
    assert r["ambiguous"] is False and r["alt_utc"] is None
    assert r["local"].endswith("-05:00")


def test_to_utc_explicit_offset_taken_as_given():
    assert core.to_utc("2024-07-01T14:00Z")["utc"] == _utc("2024-07-01 14:00")
    assert core.to_utc("2024-07-01T14:00-05:00")["utc"] == _utc("2024-07-01 19:00")


def test_to_utc_nonexistent_raises():
    with pytest.raises(ValueError):
        core.to_utc("2024-03-10 02:30")


def test_wind_hours_cross_utc_midnight():
    assert core.wind_hours(_utc("2024-05-02 00:20")) == [_utc("2024-05-01 23:00"), _utc("2024-05-02 00:00")]


# --- wind sample ---------------------------------------------------------------------------

T = _utc("2024-05-02 10:20")


def test_wind_sample_answer():
    s = core.wind_sample(_hourly([("2024-05-02 09:00", 3.0, 180.0), ("2024-05-02 10:00", 3.0, 200.0)]), T)
    assert s["answer"] and s["reason"] is None
    assert abs(s["wd"] - 190) < 0.5
    assert s["ws"] == pytest.approx(3.0)
    assert len(s["per_hour"]) == 2 and s["per_hour"][0]["wd"] == 180.0


def test_wind_sample_wraps():
    s = core.wind_sample(_hourly([("2024-05-02 09:00", 3.0, 350.0), ("2024-05-02 10:00", 3.0, 10.0)]), T)
    assert s["answer"]
    assert min(s["wd"] % 360, 360 - s["wd"] % 360) < 0.5


def test_wind_sample_shifting():
    s = core.wind_sample(_hourly([("2024-05-02 09:00", 3.0, 30.0), ("2024-05-02 10:00", 3.0, 100.0)]), T)
    assert not s["answer"] and s["reason"] == "shifting"


def test_wind_sample_exactly_60_is_not_shifting():
    s = core.wind_sample(_hourly([("2024-05-02 09:00", 3.0, 30.0), ("2024-05-02 10:00", 3.0, 90.0)]), T)
    assert s["answer"]


def test_wind_sample_calm_hour():
    s = core.wind_sample(_hourly([("2024-05-02 09:00", 3.0, 180.0), ("2024-05-02 10:00", 0.4, np.nan)]), T)
    assert not s["answer"] and s["reason"] == "calm"


def test_wind_sample_variable_hour():
    s = core.wind_sample(_hourly([("2024-05-02 09:00", 3.0, 180.0), ("2024-05-02 10:00", 2.0, np.nan)]), T)
    assert not s["answer"] and s["reason"] == "variable"


def test_wind_sample_calm_majority_obs():
    h = _hourly([("2024-05-02 09:00", 1.0, 180.0), ("2024-05-02 10:00", 1.0, 185.0)])
    times = pd.to_datetime(["2024-05-02 09:00", "2024-05-02 09:15", "2024-05-02 09:30", "2024-05-02 09:45",
                            "2024-05-02 10:00", "2024-05-02 10:15", "2024-05-02 10:30", "2024-05-02 10:45"], utc=True)
    # three 0 kt readings plus two VRB readings that carry a speed: 5 of 8
    obs = pd.DataFrame({"time_utc": times,
                        "ws_ms": [0, 0, 0, 3, 3, 3, 3, 3],
                        "variable": [False, False, False, False, True, True, False, False]})
    s = core.wind_sample(h, T, obs)
    assert not s["answer"] and s["reason"] == "calm"


def test_wind_sample_obs_minority_does_not_trigger():
    h = _hourly([("2024-05-02 09:00", 2.0, 180.0), ("2024-05-02 10:00", 2.0, 185.0)])
    times = pd.to_datetime(["2024-05-02 09:00", "2024-05-02 09:30", "2024-05-02 10:00", "2024-05-02 10:30"], utc=True)
    obs = pd.DataFrame({"time_utc": times, "ws_ms": [0, 2, 2, 2], "variable": [False] * 4})
    assert core.wind_sample(h, T, obs)["answer"]


def test_wind_sample_obs_outside_window_ignored():
    h = _hourly([("2024-05-02 09:00", 2.0, 180.0), ("2024-05-02 10:00", 2.0, 185.0)])
    times = pd.to_datetime(["2024-05-02 09:00", "2024-05-02 10:00"] + ["2024-05-02 12:00"] * 6, utc=True)
    obs = pd.DataFrame({"time_utc": times, "ws_ms": [2, 2] + [0] * 6, "variable": [False] * 8})
    assert core.wind_sample(h, T, obs)["answer"]


def test_wind_sample_missing_hour():
    s = core.wind_sample(_hourly([("2024-05-02 10:00", 3.0, 180.0)]), T)
    assert not s["answer"] and s["reason"] == "missing wind"


# --- cone ----------------------------------------------------------------------------------

def test_cone_reach_clip():
    assert core.cone_reach_km(0.3) == 3.0
    assert core.cone_reach_km(1.0) == pytest.approx(7.2)
    assert core.cone_reach_km(5.0) == 25.0


def test_angle_diff_range():
    assert core.angle_diff(350, 10) == pytest.approx(-20)
    assert core.angle_diff(10, 350) == pytest.approx(20)
    assert core.angle_diff(0, 180) == pytest.approx(180)


def _pts(rows):
    return pd.DataFrame(rows, columns=["ai", "ai_name", "rp_id", "source", "lat", "lon"])


def _at(lat, lon, km, bearing):
    """A point km from (lat, lon) along a bearing, flat-earth is close enough at these ranges."""
    b = np.deg2rad(bearing)
    return lat + km * np.cos(b) / 111.195, lon + km * np.sin(b) / (111.195 * np.cos(np.deg2rad(lat)))


def _one(km, bearing, axis, reach=7.2):
    lat, lon = 30.0, -90.0
    p = _at(lat, lon, km, bearing)
    out = core.classify_points(_pts([[1, "A", "r1", "x", *p]]), lat, lon, axis, reach)
    return out.iloc[0]


def test_classify_wrap_north():
    r = _one(2, 15, 350)
    assert r["status"] == "inside"
    assert r["offset"] == pytest.approx(25, abs=0.2)


def test_classify_near_and_outside():
    assert _one(2, 40, 0)["status"] == "near"
    assert _one(8, 10, 0)["status"] == "near"
    assert _one(10, 10, 0)["status"] == "outside"
    assert _one(2, 60, 0)["status"] == "outside"


def test_classify_at_point():
    assert _one(0.2, 120, 0)["status"] == "at point"
    assert _one(0.2, 120, None, reach=None)["status"] == "at point"


def test_classify_no_answer_without_axis():
    assert _one(2, 10, None, reach=None)["status"] == "no answer"


def test_classify_drops_beyond_radius():
    lat, lon = 30.0, -90.0
    rows = [[1, "A", "r1", "x", *_at(lat, lon, 2, 0)], [2, "B", "r2", "x", *_at(lat, lon, 30, 0)]]
    out = core.classify_points(_pts(rows), lat, lon, 0.0, 7.2)
    assert out["ai"].tolist() == [1]


# --- facility table and clustering ---------------------------------------------------------

def test_facility_table_any_inside():
    lat, lon = 30.0, -90.0
    rows = [[1, "A", "in", "x", *_at(lat, lon, 3, 5)]] + [
        [1, "A", f"out{i}", "x", *_at(lat, lon, 4, 120 + i)] for i in range(3)
    ]
    ft = core.facility_table(core.classify_points(_pts(rows), lat, lon, 0.0, 7.2))
    assert len(ft) == 1
    r = ft.iloc[0]
    assert r["status"] == "inside" and r["n_rp"] == 4 and r["rp_id"] == "in" and not r["far"]


def test_facility_table_far_flag_and_ranking():
    lat, lon = 30.0, -90.0
    rows = [[1, "A", "r1", "x", *_at(lat, lon, 12, 0)], [2, "B", "r2", "x", *_at(lat, lon, 0.1, 90)]]
    ft = core.facility_table(core.classify_points(_pts(rows), lat, lon, 0.0, 25.0))
    assert dict(zip(ft["ai"], ft["status"])) == {1: "inside", 2: "at point"}
    assert dict(zip(ft["ai"], ft["far"])) == {1: True, 2: False}


def test_cluster_3h():
    df = pd.DataFrame({
        "named_ai": [7, 7, 7, 8],
        "hour_utc": pd.to_datetime(["2024-05-02 10:00", "2024-05-02 12:00", "2024-05-02 14:00",
                                    "2024-05-02 11:00"], utc=True),
    })
    assert core.cluster(df).tolist() == [True, False, True, True]


def test_cluster_unsorted_input_keeps_index():
    df = pd.DataFrame({
        "named_ai": [7, 7],
        "hour_utc": pd.to_datetime(["2024-05-02 12:00", "2024-05-02 10:00"], utc=True),
    }, index=[5, 9])
    k = core.cluster(df)
    assert k.loc[9] and not k.loc[5]


# --- wind_at -------------------------------------------------------------------------------

WT = _utc("2024-05-02 15:30")
LAT, LON = 30.0, -91.0


def _obs(rows):
    """ASOS-style observations: (time, speed m/s, direction or None)."""
    d = pd.DataFrame({"time_utc": [_utc(t) for t, _, _ in rows],
                      "ws_ms": [float(w) for _, w, _ in rows],
                      "wd_deg": [np.nan if x is None else float(x) for _, _, x in rows]})
    d["variable"] = d["wd_deg"].isna() & (d["ws_ms"] > 0)
    return d


STEADY = _obs([("2024-05-02 14:10", 4, 90), ("2024-05-02 14:50", 4, 90),
               ("2024-05-02 15:10", 4, 90), ("2024-05-02 15:50", 4, 90)])


def _aqs_csv(tmp_path, hours, site="22-033-0009", poc="1"):
    """Reference-schema wind rows for the given UTC hours (speed 3 m/s, from 100 degrees)."""
    rows = []
    for h in hours:
        for code, v, unit in (("61101", 3.0, "Meters/sec"), ("61102", 100.0, "Degrees Compass")):
            rows.append({"site_id": site, "poc": poc, "parameter_code": code,
                         "sample_start_utc": h, "value": v, "unit": unit,
                         "latitude": "30.05", "longitude": "-91.0"})
    p = tmp_path / f"{site}_{poc}.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return str(p)


def _no_net(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network call")
    monkeypatch.setattr(ctrace.mwind, "_get", boom)


def _asos(monkeypatch, km, obs=STEADY, sid="BTR", calls=None):
    monkeypatch.setattr(ctrace.mwind, "nearest_asos",
                        lambda lat, lon, network="LA_ASOS": [{"id": sid, "name": "Baton Rouge", "lat": 0, "lon": 0, "km": km}])

    def fetch(station, start, end):
        if calls is not None:
            calls.append((station, start, end))
        return obs
    monkeypatch.setattr(ctrace.mwind, "fetch_asos", fetch)


def test_wind_at_prefers_aqs_with_both_hours(monkeypatch, tmp_path):
    _no_net(monkeypatch)
    path = _aqs_csv(tmp_path, ["2024-05-02T14:00:00Z", "2024-05-02T15:00:00Z"])
    site = {"site_id": "22-033-0009", "poc": "1", "lat": 30.05, "lon": -91.0, "km": 6.0, "rows_path": path}
    monkeypatch.setattr(ctrace, "aqs_wind_sites", lambda lat, lon, year, km=10.0: [site])
    monkeypatch.setattr(ctrace.mwind, "fetch_asos", lambda *a: pytest.fail("ASOS used"))
    w, warns = ctrace.wind_at(WT, LAT, LON)
    assert w["source"]["kind"] == "aqs-site" and w["source"]["id"] == "22-033-0009"
    assert w["source"]["km"] == pytest.approx(6.0)
    assert w["answer"] is True and w["wd"] == pytest.approx(100.0)
    assert warns == []


def test_wind_at_aqs_missing_hour_falls_to_asos(monkeypatch, tmp_path):
    _no_net(monkeypatch)
    path = _aqs_csv(tmp_path, ["2024-05-02T15:00:00Z"])  # the earlier hour is absent
    site = {"site_id": "22-033-0009", "poc": "1", "lat": 30.05, "lon": -91.0, "km": 6.0, "rows_path": path}
    monkeypatch.setattr(ctrace, "aqs_wind_sites", lambda lat, lon, year, km=10.0: [site])
    _asos(monkeypatch, 8.0)
    w, warns = ctrace.wind_at(WT, LAT, LON)
    assert w["source"]["kind"] == "asos" and w["source"]["id"] == "BTR"
    assert w["answer"] is True
    assert any("22-033-0009" in x for x in warns)


def test_wind_at_uncached_aqs_warns_and_uses_asos(monkeypatch):
    _no_net(monkeypatch)
    monkeypatch.setattr(ctrace, "aqs_wind_sites", lambda lat, lon, year, km=10.0: [])
    _asos(monkeypatch, 8.0)
    w, warns = ctrace.wind_at(WT, LAT, LON)
    assert w["source"]["kind"] == "asos"
    assert any("AQS wind for 2024 not cached" in x for x in warns)


def test_wind_at_refuses_far_station(monkeypatch):
    monkeypatch.setattr(ctrace, "aqs_wind_sites", lambda lat, lon, year, km=10.0: [])
    _asos(monkeypatch, 31.4)
    with pytest.raises(ctrace.Stop) as e:
        ctrace.wind_at(WT, LAT, LON)
    assert e.value.code == 4 and "31" in str(e.value)


def test_wind_at_far_station_allowed_when_raised(monkeypatch):
    monkeypatch.setattr(ctrace, "aqs_wind_sites", lambda lat, lon, year, km=10.0: [])
    _asos(monkeypatch, 31.4)
    w, warns = ctrace.wind_at(WT, LAT, LON, max_station_km=40)
    assert w["source"]["km"] == pytest.approx(31.4)
    assert any("31.4" in x for x in warns)


def test_wind_at_warns_10_25(monkeypatch):
    monkeypatch.setattr(ctrace, "aqs_wind_sites", lambda lat, lon, year, km=10.0: [])
    _asos(monkeypatch, 15.4)
    w, warns = ctrace.wind_at(WT, LAT, LON)
    assert any("15.4" in x for x in warns)


def test_wind_at_asos_fetch_window_and_station_pin(monkeypatch):
    calls = []
    _asos(monkeypatch, 5.0, calls=calls, sid="BTR")
    monkeypatch.setattr(ctrace.mwind, "asos_station",
                        lambda st, network="LA_ASOS": {"id": "BTR", "name": "Baton Rouge", "lat": 30.0, "lon": -91.0})
    monkeypatch.setattr(ctrace, "aqs_wind_sites", lambda *a, **k: pytest.fail("AQS tried"))
    w, _ = ctrace.wind_at(WT, LAT, LON, station="KBTR")
    (st, start, end), = calls
    assert st == "BTR"
    assert start <= _utc("2024-05-01 00:00") and end >= _utc("2024-05-03 23:00")
    assert w["source"]["id"] == "BTR" and w["source"]["km"] == pytest.approx(0.0, abs=0.01)


def test_wind_at_variable_flag_has_no_nan(monkeypatch):
    # An ASOS frame whose variable column came back with NaN must not read as variable/calm.
    obs = STEADY.copy()
    obs["variable"] = obs["variable"].astype(object)
    obs.loc[0, "variable"] = np.nan
    monkeypatch.setattr(ctrace, "aqs_wind_sites", lambda lat, lon, year, km=10.0: [])
    _asos(monkeypatch, 5.0, obs=obs)
    w, _ = ctrace.wind_at(WT, LAT, LON)
    assert w["answer"] is True


def test_wind_at_wind_file_first(monkeypatch, tmp_path):
    h = pd.DataFrame({"hour_utc": ["2024-05-02T14:00:00Z", "2024-05-02T15:00:00Z"], "ws": [2.0, 2.0],
                      "wd": [180.0, 180.0], "n_obs": [4, 4], "calm": [False, False], "variable": [False, False]})
    p = tmp_path / "w.csv"
    ctrace.mwind.write_joined(h.assign(hour_utc=pd.to_datetime(h["hour_utc"], utc=True)), {"wind": {"kind": "asos", "id": "BTR"}}, str(p))
    monkeypatch.setattr(ctrace, "aqs_wind_sites", lambda *a, **k: pytest.fail("AQS tried"))
    w, _ = ctrace.wind_at(WT, LAT, LON, wind_file=str(p))
    assert w["source"]["kind"] == "file" and w["answer"] is True


@pytest.mark.net
def test_wind_at_live_btr():
    w, _ = ctrace.wind_at(_utc("2025-10-01 12:30"), 30.45, -91.19)
    assert w["source"]["kind"] == "asos" and w["source"]["id"] == "BTR"
    assert w["answer"] is False and w["reason"] == "calm"


# --- ERIC release points -------------------------------------------------------------------

class FakeEric:
    """Stands in for bayou's eric.py; `rows` maps a pollutant name to the actual-sheet rows."""

    def __init__(self, rows, years=("2025", "2024", "2023", "1900")):
        self.rows, self.years, self.calls = rows, list(years), []

    def available_years(self):
        return self.years

    def resolve_one(self, name):
        return {"xlsx_name": name}

    def code_for(self, t, year):
        return t["xlsx_name"]

    def radius_report(self, year, code, lat, lon, radius_m, permitted=False, refresh=False):
        self.calls.append((year, code, radius_m))
        return {"retrieved": "2026-12-17", "actual": {"rows": self.rows.get(code, [])}}


def _row(ai, rp, lat, lon, src="Flare 1", typ="Flare"):
    return {"AI Number": ai, "AI Name": "ACME", "Release Point ID": rp, "Source ID": "S" + str(rp),
            "Source Description": src, "Source Type": typ,
            "Release Point Latitude (dec. deg)": lat, "Release Point Longitude (dec. deg)": lon}


def test_points_union_dedup():
    r = _row(1, "RP1", 30.0, -90.0)
    eric = FakeEric({"VOC, Total - tons": [r], "Hydrogen sulfide - lb": [dict(r)]})
    df, meta = ctrace.release_points(30.0, -90.0, 2024, radius_km=3, eric=eric)
    assert len(df) == 1 and df.iloc[0]["pollutants"] == ["VOC, Total", "Hydrogen sulfide"]
    assert meta["year"] == 2024 and meta["pollutants"] == list(ctrace.POLLUTANTS)
    assert {c[2] for c in eric.calls} == {3000.0}


def test_points_falls_back_to_source_id():
    r = _row(1, "", 30.0, -90.0)
    df, _ = ctrace.release_points(30.0, -90.0, 2024, eric=FakeEric({"VOC, Total - tons": [r]}))
    assert df.iloc[0]["rp_id"] == "S"


def test_points_without_coords_skipped():
    rows = [_row(1, "A", "", -90.0), _row(1, "B", 0, 0), _row(1, "C", 30.1, -90.1)]
    df, meta = ctrace.release_points(30.0, -90.0, 2024, eric=FakeEric({"Nitrogen Oxides - tons": rows}))
    assert list(df["rp_id"]) == ["C"] and meta["skipped_no_coords"] == 2


def test_eric_year_caps():
    fake = FakeEric({}, years=("2025", "2024", "2023", "1900"))
    assert ctrace.eric_year(_utc("2027-03-01"), eric=fake) == 2025
    assert ctrace.eric_year(_utc("2024-06-01"), eric=fake) == 2024


def test_wind_at_no_asos_is_a_stop(monkeypatch):
    monkeypatch.setattr(ctrace, "_aqs_candidates", lambda *a: ([], []))
    monkeypatch.setattr(ctrace.mwind, "nearest_asos", lambda lat, lon: [])
    with pytest.raises(ctrace.Stop) as e:
        ctrace.wind_at(_utc("2024-05-02 10:20"), 30.0, -90.0)
    assert e.value.code == 3


@pytest.mark.net
def test_points_live_norco():
    df, meta = ctrace.release_points(30.0016, -90.4097, 2024, radius_km=3)
    assert {1406, 26336} <= set(df["ai"])
    assert df[df["ai"].isin([1406, 26336])].shape[0] >= 50
    assert df["source_type"].astype(str).str.contains("tank|storage|fugitive", case=False).any()
    print(len(df), meta["skipped_no_coords"], sorted(df["source_type"].dropna().unique())[:8])


# --- cone command ---------------------------------------------------------------------------

import json

CLAT, CLON = 30.0, -90.0


def _wind(answer=True, reason=None, wd=180.0, ws=4.0, km=5.0):
    hrs = core.wind_hours(_utc("2024-07-01 19:20"))
    per = [{"hour": h, "ws": ws if answer else np.nan, "wd": wd if answer else np.nan, "n_obs": 4,
            "calm": reason == "calm", "variable": False} for h in hrs]
    return {"hours": hrs, "per_hour": per, "ws": ws if answer else np.nan,
            "wd": wd if answer else np.nan, "answer": answer, "reason": reason,
            "source": {"kind": "asos", "id": "MSY", "name": "New Orleans", "km": km}}


def _cone_pts():
    # One facility due south (inside a cone from 180), one due north (outside), one 12 km south (far).
    rows = [("A1", "ACME", 1, CLAT - 0.05, CLON), ("B2", "BETA", 1, CLAT + 0.05, CLON),
            ("C3", "CHEM", 1, CLAT - 0.108, CLON)]
    return pd.DataFrame([{"ai": a, "ai_name": n, "rp_id": rp, "source": "x", "source_type": "Flare",
                          "lat": la, "lon": lo, "pollutants": ["VOC"]} for a, n, rp, la, lo in rows])


def _cone_env(monkeypatch, wind):
    monkeypatch.setattr(ctrace, "wind_at", lambda *a, **k: (wind, []))
    monkeypatch.setattr(ctrace, "eric_year", lambda t, eric=None: 2023)
    monkeypatch.setattr(ctrace, "release_points", lambda *a, **k: (_cone_pts(), {
        "year": 2023, "pollutants": [], "skipped_no_coords": 0, "retrieved": None}))


def _run_cone(tmp_path, *extra):
    return ctrace.main(["cone", "--time", "2024-07-01 14:20", "--lat", str(CLAT), "--lon", str(CLON),
                        "--out", str(tmp_path), *extra])


def test_cone_end_to_end(monkeypatch, tmp_path):
    _cone_env(monkeypatch, _wind())
    assert _run_cone(tmp_path) == 0
    md = (tmp_path / "cone.md").read_text()
    assert md.splitlines()[2].startswith("Tier: exploratory")
    assert "inside" in md and "2 facilities have a release point inside the cone" in md
    assert "far" in md
    assert md.rstrip().endswith(ctrace.LIMITS)
    assert md.index("| ACME") < md.index("| BETA")
    assert len(pd.read_csv(tmp_path / "cone.csv")) == 3
    assert json.loads((tmp_path / "cone.json").read_text())["command"] == "cone"


def test_cone_calm_no_answer(monkeypatch, tmp_path):
    _cone_env(monkeypatch, _wind(answer=False, reason="calm"))
    assert _run_cone(tmp_path) == 0
    md = (tmp_path / "cone.md").read_text()
    assert "no answer: calm" in md and "hysplit" in md
    rows = pd.read_csv(tmp_path / "cone.csv")
    assert not (rows["status"] == "inside").any()
    assert list(rows["km"]) == sorted(rows["km"])


def test_cone_unvalidated_when_failed(monkeypatch, tmp_path, capsys):
    _cone_env(monkeypatch, _wind())
    monkeypatch.setitem(ctrace.VALIDATION, "C", False)
    assert _run_cone(tmp_path) == 0
    assert "UNVALIDATED" in (tmp_path / "cone.md").read_text()
    assert "UNVALIDATED" in capsys.readouterr().out


def test_cone_tier_names_local_pass(monkeypatch):
    monkeypatch.setitem(ctrace.VALIDATION, "C", True)
    line, ok = ctrace.tier("cone")
    assert ok and line.startswith("Tier: exploratory") and "validation C" in line


def test_cone_sensor_input_adds_camra(monkeypatch, tmp_path):
    _cone_env(monkeypatch, _wind())
    _run_cone(tmp_path / "a")
    _run_cone(tmp_path / "b", "--sensor-input")
    assert "CAMRA" not in (tmp_path / "a" / "cone.md").read_text()
    md = (tmp_path / "b" / "cone.md").read_text()
    assert "CAMRA" in md and md.rstrip().endswith(ctrace.LIMITS)


def test_cone_ambiguous_prints_both_readings(monkeypatch, tmp_path):
    _cone_env(monkeypatch, _wind())
    assert ctrace.main(["cone", "--time", "2024-11-03 01:30", "--lat", "30", "--lon", "-90",
                        "--out", str(tmp_path)]) == 0
    md = (tmp_path / "cone.md").read_text()
    assert "AMBIGUOUS" in md and "2024-11-03 06:30Z" in md and "2024-11-03 07:30Z" in md
    assert "2024-11-03T01:30:00-05:00" in md and "2024-11-03T01:30:00-06:00" in md


def test_cone_unknown_wind_km_tolerated(monkeypatch, tmp_path):
    _cone_env(monkeypatch, _wind(km=None))
    assert _run_cone(tmp_path) == 0
    assert "unknown km" in (tmp_path / "cone.md").read_text()


def test_cone_nonexistent_time_exits_2(monkeypatch, tmp_path, capsys):
    _cone_env(monkeypatch, _wind())
    rc = ctrace.main(["cone", "--time", "2024-03-10 02:30", "--lat", "30", "--lon", "-90", "--out", str(tmp_path)])
    assert rc == 2 and "does not exist" in capsys.readouterr().err


def test_cone_needs_time_and_place(tmp_path):
    assert ctrace.main(["cone", "--out", str(tmp_path)]) == 2


def test_cone_no_points(monkeypatch, tmp_path):
    _cone_env(monkeypatch, _wind())
    monkeypatch.setattr(ctrace, "release_points", lambda *a, **k: (_cone_pts().iloc[0:0], {
        "year": 2023, "pollutants": [], "skipped_no_coords": 2, "retrieved": None}))
    assert _run_cone(tmp_path) == 0
    assert "0 facilities have a release point inside the cone" in (tmp_path / "cone.md").read_text()


def _incident(tmp_path, **loc):
    rec = {"id": "x", "type": "odor", "observed": {"start_local": "2024-07-01T14:20:00-05:00",
           "start_utc": "2024-07-01T19:20+00:00", "tz": "America/Chicago"},
           "location": {"lat": CLAT, "lon": CLON, **loc}, "description": "smell"}
    p = tmp_path / "inc.json"
    p.write_text(json.dumps(rec))
    return str(p)


def test_read_incident(tmp_path):
    r = ctrace.read_incident(_incident(tmp_path))
    assert core.to_utc(r["time_text"])["utc"] == core.to_utc("2024-07-01 14:20")["utc"]
    assert (r["lat"], r["lon"]) == (CLAT, CLON) and r["description"] == "smell"


def test_read_incident_without_coords_stops(tmp_path):
    p = _incident(tmp_path, lat=None)
    with pytest.raises(ctrace.Stop) as e:
        ctrace.read_incident(p)
    assert e.value.code == 2


def test_cone_from_incident(monkeypatch, tmp_path):
    _cone_env(monkeypatch, _wind())
    assert ctrace.main(["cone", "--incident", _incident(tmp_path), "--out", str(tmp_path / "o")]) == 0
    md = (tmp_path / "o" / "cone.md").read_text()
    assert "2024-07-01T14:20:00-05:00 local = 2024-07-01 19:20Z" in md


def test_cone_z_suffixed_time_shows_local(monkeypatch, tmp_path):
    _cone_env(monkeypatch, _wind())
    assert ctrace.main(["cone", "--time", "2024-07-01T19:20Z", "--lat", "30", "--lon", "-90",
                        "--out", str(tmp_path)]) == 0
    assert "2024-07-01T14:20:00-05:00 local = 2024-07-01 19:20Z" in (tmp_path / "cone.md").read_text()


# --- ARL weather fetch ----------------------------------------------------------------------

def _index_record(nx=614, ny=428, nz=27, nvars=None):
    """A synthetic 50-byte label plus an ARL index record laid out as NOAA writes it."""
    nvars = nvars or [29] + [7] * 26  # surface 29 plus 26 upper levels = 211
    assert len(nvars) == nz
    label = "2510 1 0 0 099INDX   0 0.0000000E+00 0.0000000E+00"
    rec = "NAM " + "  0" + " 0" + "".join(f"{0.0:7.1f}" for _ in range(12))
    rec += f"{nx:3d}{ny:3d}{nz:3d}" + " 2" + f"{min(2012, nx * ny):4d}"
    for i, n in enumerate(nvars):
        rec += f"{float(i):6.1f}" + f"{n:2d}" + "".join(f"V{j:03d}{j:4d}" for j in range(n))
    return (label + rec).encode().ljust(nx * ny + 50 + 50, b" ")


def test_arl_layout_nam12():
    lay = core.arl_layout(_index_record())
    assert (lay["nx"], lay["ny"], lay["nz"]) == (614, 428, 27)
    assert lay["reclen"] == 614 * 428 + 50
    assert lay["nrec"] == 212
    assert lay["period_bytes"] == 55_722_504


def test_arl_layout_rejects_non_index():
    with pytest.raises(ValueError):
        core.arl_layout(b"x" * 8192)


def test_met_periods_same_day():
    p = core.met_periods(_utc("2025-10-01 13:00"), 6)
    assert [i for _, i in p] == [2, 3, 4, 5]
    assert {str(d) for d, _ in p} == {"2025-10-01"}


def test_met_periods_cross_midnight():
    p = core.met_periods(_utc("2025-10-02 02:00"), 6)
    assert [(str(d), i) for d, i in p] == [("2025-10-01", 6), ("2025-10-01", 7),
                                           ("2025-10-02", 0), ("2025-10-02", 1)]


def test_fetch_met_gate(monkeypatch, tmp_path):
    head = _index_record()
    monkeypatch.setattr(ctrace, "_range_get", lambda url, a, b: head[a:b + 1])
    with pytest.raises(ctrace.Stop) as e:
        ctrace.fetch_met(_utc("2025-10-01 13:00"), 6, str(tmp_path), yes=False)
    assert e.value.code == 4 and "223" in str(e.value)
    assert list(tmp_path.iterdir()) == []


def _day_file(day, nx=20, ny=20, nvars=(2, 1)):
    """Eight synthetic periods whose index records carry the right date and hour."""
    reclen = nx * ny + 50
    out = b""
    for idx in range(8):
        rec = _index_record(nx=nx, ny=ny, nz=len(nvars), nvars=list(nvars))
        label = f"{day:%y%m%d}{idx * 3:2d} 0 0".ljust(14) + "INDX"
        first = (label.ljust(50).encode() + rec[50:reclen]).ljust(reclen)
        out += first + bytes([65 + idx]) * (reclen * sum(nvars))
    return out


def _server(monkeypatch, bad_hour=None):
    import datetime as dt
    calls = []

    def fake(url, a, b):
        calls.append((url, a, b))
        stamp = url.rsplit("/", 1)[1][:8]
        y, m, d = int(stamp[:4]), int(stamp[4:6]), int(stamp[6:])
        data = _day_file(dt.date(y, m, d))
        if bad_hour is not None and a > 0:
            data = data.replace(b"INDX", b"XXXX")
        return data[a:b + 1]

    monkeypatch.setattr(ctrace, "_range_get", fake)
    return calls


def test_fetch_met_cuts_per_day_and_reuses(monkeypatch, tmp_path):
    calls = _server(monkeypatch)
    pb = core.arl_layout(_day_file(__import__("datetime").date(2025, 10, 1)))["period_bytes"]
    out = ctrace.fetch_met(_utc("2025-10-02 02:00"), 6, str(tmp_path), yes=True)
    assert [p.rsplit("/", 1)[1] for p in out] == ["20251001_nam12_18-21.bin", "20251002_nam12_00-03.bin"]
    assert all((tmp_path / p.rsplit("/", 1)[1]).stat().st_size == 2 * pb for p in out)
    assert not list(tmp_path.glob("*.part"))
    n = len(calls)
    assert ctrace.fetch_met(_utc("2025-10-02 02:00"), 6, str(tmp_path), yes=False) == out
    assert len(calls) == n


def test_fetch_met_rejects_bad_period(monkeypatch, tmp_path):
    _server(monkeypatch, bad_hour=True)
    with pytest.raises(ctrace.Stop):
        ctrace.fetch_met(_utc("2025-10-01 13:00"), 6, str(tmp_path), yes=True)
    assert list(tmp_path.iterdir()) == []


def test_fetch_met_does_not_reuse_mislabelled_cut(monkeypatch, tmp_path):
    import datetime as dt
    calls = _server(monkeypatch)
    wrong = _day_file(dt.date(2025, 10, 2))
    pb = core.arl_layout(wrong)["period_bytes"]
    name = tmp_path / "20251001_nam12_06-15.bin"
    name.write_bytes(wrong[2 * pb:6 * pb])  # right size, labels say 2025-10-02
    ctrace.fetch_met(_utc("2025-10-01 13:00"), 6, str(tmp_path), yes=True)
    assert calls
    assert name.read_bytes() == _day_file(dt.date(2025, 10, 1))[2 * pb:6 * pb]


def test_fetch_met_reuses_correct_cut(monkeypatch, tmp_path):
    import datetime as dt
    calls = _server(monkeypatch)
    good = _day_file(dt.date(2025, 10, 1))
    pb = core.arl_layout(good)["period_bytes"]
    (tmp_path / "20251001_nam12_06-15.bin").write_bytes(good[2 * pb:6 * pb])
    ctrace.fetch_met(_utc("2025-10-01 13:00"), 6, str(tmp_path), yes=False)
    assert calls == []


LOCAL_MET = "/Volumes/IRIS/Petro/bayou-lab-data/row4-wind/met-test/20251001_nam12_09-12.bin"


def test_arl_layout_local_cut_file():
    import os
    if not os.path.exists(LOCAL_MET):
        pytest.skip("local NAM12 cut file absent")
    with open(LOCAL_MET, "rb") as f:
        head = f.read(8192)
    assert core.arl_layout(head)["period_bytes"] == 55_722_504


@pytest.mark.net
def test_arl_head_live():
    url = "https://www.ready.noaa.gov/data/archives/nam12/2025/10/20251001_nam12"
    head = ctrace._range_get(url, 0, 8191)
    assert core.arl_layout(head)["period_bytes"] == 55_722_504


# --- HYSPLIT: CONTROL, tdump, passed near ---------------------------------------------------

def test_control_text():
    t = core.control_text(_utc("2025-10-01 12:00"), 30.45, -91.19, 10, 3,
                          [("/m/met", "20251001_nam12_09-12.bin")], "/w", "tdump")
    assert t.splitlines() == ["25 10 01 12", "1", "30.45 -91.19 10.0", "-3", "0", "10000.0", "1",
                              "/m/met/", "20251001_nam12_09-12.bin", "/w/", "tdump"]


def test_control_text_two_met_files_and_slashes():
    t = core.control_text(_utc("2025-10-02 01:00"), 30.0, -90.0, 100.0, 6,
                          [("/m/", "a.bin"), ("/m", "b.bin")], "/w/", "tdump").splitlines()
    assert t[3] == "-6" and t[6] == "2"
    assert t[7:11] == ["/m/", "a.bin", "/m/", "b.bin"] and t[11:] == ["/w/", "tdump"]


def _tdump(n_members=2, n_rows=4, ngrids=1):
    lines = [f"{ngrids:6d}{2:6d}"] + [f"    NAM12{25:6d}{10:6d}{1:6d}{9:6d}{0:6d}"] * ngrids
    lines.append(f"{n_members:6d} BACKWARD OMEGA   ")
    lines += [f"{25:6d}{10:6d}{1:6d}{12:6d}{30.450:9.3f}{-91.190:9.3f} {10.0:9.2f}"] * n_members
    lines.append("     1 PRESSURE")
    for r in range(n_rows):
        for m in range(1, n_members + 1):
            lines.append(f"{m:6d}{1:6d}{25:6d}{10:6d}{1:6d}{12 - r:6d}{0:6d}{r * 3:6d}{-float(r):8.2f}"
                         f"{30.450 + 0.01 * r * m:9.3f}{-91.190 - 0.02 * r:9.3f} {10.0 + r:9.2f}{1000.0:9.1f}")
    return "\n".join(lines) + "\n"


def test_read_tdump():
    df = core.read_tdump(_tdump())
    assert list(df.columns) == ["member", "age_h", "time_utc", "lat", "lon", "height"]
    assert len(df) == 8
    assert sorted(df["member"].unique()) == [1, 2]
    assert sorted(df["age_h"].unique()) == [-3.0, -2.0, -1.0, 0.0]
    last = df[(df["member"] == 2) & (df["age_h"] == -3.0)].iloc[0]
    assert last["time_utc"] == _utc("2025-10-01 09:00")
    assert last["lat"] == pytest.approx(30.51) and last["lon"] == pytest.approx(-91.25)


def test_read_tdump_skips_every_met_grid_line():
    assert len(core.read_tdump(_tdump(n_members=27, n_rows=7, ngrids=2))) == 27 * 7


def test_read_tdump_year_pivot():
    assert core.read_tdump(_tdump())["time_utc"].dt.year.unique().tolist() == [2025]
    assert core.read_tdump(_tdump().replace("    25    10", "    95    10"))["time_utc"].dt.year.min() == 1995


def _path(ages, lats, lons, member=1, run_h=None):
    d = pd.DataFrame({"member": member, "age_h": ages, "lat": lats, "lon": lons})
    if run_h is not None:
        d["run_h"] = run_h
    return d


def _pt(lat, lon, ai="A1"):
    return pd.DataFrame([{"ai": ai, "rp_id": 1, "lat": lat, "lon": lon}])


KM_DEG = 6371.0 * np.pi / 180


def test_passed_near_segment():
    traj = _path([0.0, -1.0], [0.0, 0.0], [0.0, 0.1])
    r = core.passed_near(traj, _pt(0.0, 0.05 + 1.5 / KM_DEG))
    assert bool(r["hit"].iloc[0])
    assert r["min_km"].iloc[0] == pytest.approx(0.0, abs=0.1) or r["min_km"].iloc[0] < 2.0


def test_passed_near_distance_is_perpendicular_to_segment():
    traj = _path([0.0, -1.0], [0.0, 0.0], [0.0, 0.1])
    r = core.passed_near(traj, _pt(1.5 / KM_DEG, 0.05))
    assert r["min_km"].iloc[0] == pytest.approx(1.5, abs=0.02)


def test_passed_near_age_window():
    far = _path([-4.0, -5.0], [0.0, 0.0], [0.0, 0.1])
    r = core.passed_near(far, _pt(0.0, 0.05 + 1.5 / KM_DEG))
    assert not bool(r["hit"].iloc[0])


def test_passed_near_clips_a_segment_at_the_window_edge():
    # One 6 h leg: only its first half (ages 0 to -3) counts, so a point beside the far half misses.
    traj = _path([0.0, -6.0], [0.0, 0.0], [0.0, 0.6])
    assert not bool(core.passed_near(traj, _pt(0.0, 0.45))["hit"].iloc[0])
    assert bool(core.passed_near(traj, _pt(0.0, 0.25))["hit"].iloc[0])


def test_passed_near_threshold_and_any_member():
    a = _path([0.0, -1.0], [0.0, 0.0], [0.0, 0.1], member=1)
    b = _path([0.0, -1.0], [0.5, 0.5], [0.0, 0.1], member=2)
    p = _pt(0.5 + 2.5 / KM_DEG, 0.05)
    assert not bool(core.passed_near(pd.concat([a, b]), p)["hit"].iloc[0])
    assert bool(core.passed_near(pd.concat([a, b]), p, km=3.0)["hit"].iloc[0])
    q = _pt(0.5, 0.05)
    assert bool(core.passed_near(pd.concat([a, b]), q)["hit"].iloc[0])


def test_passed_near_reports_hit_heights():
    lo = _path([0.0, -1.0], [0.0, 0.0], [0.0, 0.1], run_h=10.0)
    hi = _path([0.0, -1.0], [0.5, 0.5], [0.0, 0.1], run_h=100.0)
    r = core.passed_near(pd.concat([lo, hi]), pd.concat([_pt(0.0, 0.05), _pt(0.5, 0.05, "B"), _pt(2.0, 2.0, "C")]))
    assert r["heights"].tolist() == ["10", "100", ""]
    assert r["hit"].tolist() == [True, True, False]


def test_passed_near_empty_inputs():
    assert core.passed_near(_path([0.0], [0.0], [0.0]), _pt(0, 0).iloc[0:0]).empty


# --- HYSPLIT: install and run ---------------------------------------------------------------

def _fake_hysplit(tmp_path, script="exit 0"):
    root = tmp_path / "hy"
    (root / "exec").mkdir(parents=True)
    (root / "bdyfiles").mkdir()
    (root / "bdyfiles" / "ASCDATA.CFG").write_text(
        "-90.0  -180.0  lat/lon of lower left\n1.0 1.0 spacing\n180 360 points\n2 land use\n"
        "0.2 roughness\n'../bdyfiles/' directory\n")
    exe = root / "exec" / "hyts_ens"
    exe.write_text(f"#!/bin/sh\n{script}\n")
    exe.chmod(0o755)
    return str(root)


def test_find_hysplit_env(monkeypatch, tmp_path):
    monkeypatch.setenv("HYSPLIT_DIR", _fake_hysplit(tmp_path))
    assert ctrace.find_hysplit() == str(tmp_path / "hy")


def test_find_hysplit_env_without_bdyfiles_is_not_an_install(monkeypatch, tmp_path):
    root = _fake_hysplit(tmp_path)
    import shutil
    shutil.rmtree(root + "/bdyfiles")
    monkeypatch.setenv("HYSPLIT_DIR", root)
    monkeypatch.setenv("PATH", "/nonexistent")
    assert ctrace.find_hysplit() is None


def test_find_hysplit_from_path(monkeypatch, tmp_path):
    root = _fake_hysplit(tmp_path)
    monkeypatch.delenv("HYSPLIT_DIR", raising=False)
    monkeypatch.setenv("PATH", root + "/exec")
    assert ctrace.find_hysplit() == root


def test_run_ens_writes_inputs_and_parses(monkeypatch, tmp_path):
    root = _fake_hysplit(tmp_path, f"cp \"{tmp_path}/canned\" tdump")
    (tmp_path / "canned").write_text(_tdump(n_members=27, n_rows=4))
    work = tmp_path / "work"
    work.mkdir()
    met = tmp_path / "metdir" / "m.bin"
    met.parent.mkdir()
    met.write_bytes(b"x")
    df = ctrace.run_ens(root, str(work), _utc("2025-10-01 12:00"), 30.45, -91.19, 10.0, 3, [str(met)])
    assert df["member"].nunique() == 27 and len(df) == 27 * 4
    control = (work / "CONTROL").read_text().splitlines()
    assert control[:4] == ["25 10 01 12", "1", "30.45 -91.19 10.0", "-3"]
    assert control[-1] == "tdump"
    asc = (work / "ASCDATA.CFG").read_text().splitlines()
    assert asc[-1].startswith(f"'{root}/bdyfiles/'")
    assert not (work / "SETUP.CFG").exists()


def test_run_ens_failure_is_exit_5_with_tail(tmp_path):
    root = _fake_hysplit(tmp_path, "i=0; while [ $i -lt 30 ]; do echo line$i; i=$((i+1)); done; exit 7")
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(ctrace.Stop) as e:
        ctrace.run_ens(root, str(work), _utc("2025-10-01 12:00"), 30.0, -90.0, 10.0, 3, [str(tmp_path / "m.bin")])
    assert e.value.code == 5
    msg = str(e.value)
    assert "line29" in msg and "line10" in msg and "line9\n" not in msg + "\n"


def test_run_ens_missing_tdump_is_exit_5(tmp_path):
    root = _fake_hysplit(tmp_path, "exit 0")
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(ctrace.Stop) as e:
        ctrace.run_ens(root, str(work), _utc("2025-10-01 12:00"), 30.0, -90.0, 10.0, 3, [str(tmp_path / "m.bin")])
    assert e.value.code == 5


def test_hysplit_missing_install(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("HYSPLIT_DIR", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(ctrace, "fetch_met", lambda *a, **k: pytest.fail("must not reach the weather"))
    rc = ctrace.main(["hysplit", "--time", "2024-07-01 14:20", "--lat", "30", "--lon", "-90",
                      "--out", str(tmp_path / "o")])
    assert rc == 3
    assert "install HYSPLIT" in capsys.readouterr().err


# --- hysplit command ------------------------------------------------------------------------

def _members(run_h, lat0, lon0, dlon, n=3):
    """A west-to-east leg ending at the complaint (age 0) and running upwind (negative ages)."""
    rows = []
    for m in range(1, n + 1):
        for k in range(7):
            rows.append({"member": m, "age_h": -float(k), "time_utc": _utc("2024-07-01 20:00") - pd.Timedelta(hours=k),
                         "lat": lat0 + 0.002 * m, "lon": lon0 + dlon * k, "height": run_h})
    return pd.DataFrame(rows)


def _hy_env(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(ctrace, "find_hysplit", lambda: "/fake/hysplit")
    monkeypatch.setattr(ctrace, "fetch_met", lambda start, hours, met_dir, yes: calls.append(
        ("met", start, hours, met_dir, yes)) or [str(tmp_path / "m.bin")])

    def fake_run(hdir, work, start, lat, lon, h, hours, met):
        calls.append(("run", start, h, hours))
        return _members(h, lat, lon, 0.02)

    monkeypatch.setattr(ctrace, "run_ens", fake_run)
    monkeypatch.setattr(ctrace, "eric_year", lambda t, eric=None: 2023)
    pts = _cone_pts()
    # One release point on the path 0.04 deg east (both heights reach it), one far north.
    pts = pd.DataFrame([
        {"ai": "A1", "ai_name": "ACME", "rp_id": 1, "source": "x", "source_type": "Flare",
         "lat": CLAT + 0.002, "lon": CLON + 0.04, "pollutants": ["VOC"]},
        {"ai": "B2", "ai_name": "BETA", "rp_id": 1, "source": "x", "source_type": "Flare",
         "lat": CLAT + 0.1, "lon": CLON, "pollutants": ["VOC"]},
        {"ai": "B2", "ai_name": "BETA", "rp_id": 2, "source": "x", "source_type": "Flare",
         "lat": CLAT + 0.11, "lon": CLON, "pollutants": ["VOC"]}])
    monkeypatch.setattr(ctrace, "release_points", lambda *a, **k: (pts, {
        "year": 2023, "pollutants": [], "skipped_no_coords": 0, "retrieved": None}))
    return calls


def _run_hy(tmp_path, *extra):
    return ctrace.main(["hysplit", "--time", "2024-07-01 14:20", "--lat", str(CLAT), "--lon", str(CLON),
                        "--out", str(tmp_path), *extra])


def test_hysplit_end_to_end(monkeypatch, tmp_path, capsys):
    calls = _hy_env(monkeypatch, tmp_path)
    assert _run_hy(tmp_path) == 0
    runs = [c for c in calls if c[0] == "run"]
    assert [c[2] for c in runs] == [10.0, 100.0]
    # 14:20 CDT = 19:20Z; the run starts at the end of that complaint hour.
    assert runs[0][1] == _utc("2024-07-01 20:00") and runs[0][3] == 6
    met = [c for c in calls if c[0] == "met"][0]
    assert met[1] == _utc("2024-07-01 20:00") and met[2] == 6 and met[4] is False
    md = (tmp_path / "hysplit.md").read_text()
    assert md.splitlines()[2].startswith("Tier: exploratory")
    assert md.rstrip().endswith(ctrace.LIMITS)
    assert "| ACME | A1 | passed near |" in md and "| BETA | B2 | not passed near |" in md
    assert md.index("| ACME") < md.index("| BETA")
    assert "10, 100" in md
    assert "1 facilities passed near" in md or "1 facility passed near" in md
    rows = pd.read_csv(tmp_path / "hysplit.csv")
    assert rows["status"].tolist() == ["passed near", "not passed near"]
    assert rows.loc[1, "n_rp"] == 2
    assert json.loads((tmp_path / "hysplit.json").read_text())["command"] == "hysplit"
    assert (tmp_path / "hysplit-members.png").stat().st_size > 1000
    assert "Tier:" in capsys.readouterr().out


def test_hysplit_png_is_named_for_the_stem(monkeypatch, tmp_path):
    _hy_env(monkeypatch, tmp_path)
    assert _run_hy(tmp_path) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "hysplit-members.png", "hysplit.csv", "hysplit.json", "hysplit.md"]


def test_hysplit_unvalidated_when_failed(monkeypatch, tmp_path, capsys):
    _hy_env(monkeypatch, tmp_path)
    monkeypatch.setitem(ctrace.VALIDATION, "H", False)
    assert _run_hy(tmp_path) == 0
    assert "UNVALIDATED" in capsys.readouterr().out
    assert "UNVALIDATED" in (tmp_path / "hysplit.md").read_text()


def test_hysplit_limits_name_trajectory(monkeypatch, tmp_path):
    _hy_env(monkeypatch, tmp_path)
    _run_hy(tmp_path)
    md = (tmp_path / "hysplit.md").read_text()
    assert "trajectory" in ctrace.LIMITS and "does not show the facility caused" in ctrace.LIMITS
    assert "ensemble" in md


def test_hysplit_yes_download_and_met_dir_pass_through(monkeypatch, tmp_path):
    calls = _hy_env(monkeypatch, tmp_path)
    _run_hy(tmp_path, "--yes-download", "--met-dir", str(tmp_path / "md"), "--hours", "4")
    met = [c for c in calls if c[0] == "met"][0]
    assert met[2] == 4 and met[3] == str(tmp_path / "md") and met[4] is True


def test_hysplit_default_met_dir_from_env(monkeypatch, tmp_path):
    calls = _hy_env(monkeypatch, tmp_path)
    monkeypatch.setenv("CTRACE_MET_DIR", str(tmp_path / "envmet"))
    _run_hy(tmp_path)
    assert [c for c in calls if c[0] == "met"][0][3] == str(tmp_path / "envmet")
    monkeypatch.delenv("CTRACE_MET_DIR")
    calls.clear()
    _run_hy(tmp_path)
    assert [c for c in calls if c[0] == "met"][0][3].endswith(".cache/bayou-lab/complaint-trace/met")


def test_hysplit_from_incident(monkeypatch, tmp_path):
    calls = _hy_env(monkeypatch, tmp_path)
    p = tmp_path / "inc.json"
    p.write_text(json.dumps({"observed": {"start_utc": "2024-07-01T19:20:00Z"},
                             "location": {"lat": CLAT, "lon": CLON}, "description": "odor", "type": "odor"}))
    assert ctrace.main(["hysplit", "--incident", str(p), "--out", str(tmp_path / "o")]) == 0
    assert [c for c in calls if c[0] == "run"][0][1] == _utc("2024-07-01 20:00")


def test_hysplit_needs_time_and_place(monkeypatch, tmp_path, capsys):
    _hy_env(monkeypatch, tmp_path)
    assert ctrace.main(["hysplit", "--out", str(tmp_path)]) == 2


def test_hysplit_nonexistent_time_exits_2(monkeypatch, tmp_path):
    _hy_env(monkeypatch, tmp_path)
    assert ctrace.main(["hysplit", "--time", "2024-03-10 02:30", "--lat", "30", "--lon", "-90",
                        "--out", str(tmp_path)]) == 2


def test_hysplit_no_points(monkeypatch, tmp_path):
    _hy_env(monkeypatch, tmp_path)
    monkeypatch.setattr(ctrace, "release_points", lambda *a, **k: (
        pd.DataFrame(columns=["ai", "ai_name", "rp_id", "source", "source_type", "lat", "lon", "pollutants"]),
        {"year": 2023, "pollutants": [], "skipped_no_coords": 0, "retrieved": None}))
    assert _run_hy(tmp_path) == 0
    assert "No release points within the radius" in (tmp_path / "hysplit.md").read_text()
    assert (tmp_path / "hysplit-members.png").exists()


def test_hysplit_ambiguous_time_prints_both_readings(monkeypatch, tmp_path):
    _hy_env(monkeypatch, tmp_path)
    assert ctrace.main(["hysplit", "--time", "2024-11-03 01:30", "--lat", str(CLAT), "--lon", str(CLON),
                        "--out", str(tmp_path)]) == 0
    assert "AMBIGUOUS TIME" in (tmp_path / "hysplit.md").read_text()


def test_hysplit_sensor_input_adds_camra(monkeypatch, tmp_path):
    _hy_env(monkeypatch, tmp_path)
    _run_hy(tmp_path, "--sensor-input")
    assert "CAMRA" in (tmp_path / "hysplit.md").read_text()


@pytest.mark.hysplit
def test_hysplit_on_met_test(tmp_path):
    import os
    hdir, met = os.environ.get("HYSPLIT_DIR"), os.environ.get("CTRACE_MET_TEST")
    if not hdir or not met:
        pytest.skip("set HYSPLIT_DIR and CTRACE_MET_TEST (a cut NAM12 file)")
    df = ctrace.run_ens(hdir, str(tmp_path), _utc("2025-10-01 12:00"), 30.45, -91.19, 10.0, 3, [met])
    assert df["member"].nunique() == 27
    m3 = df[df["age_h"] == -3.0]
    d = core.mw.haversine_km(30.568, -91.210, m3["lat"].to_numpy(), m3["lon"].to_numpy())
    # Member 1 is the unshifted start, so it reproduces the hyts_std path.
    assert d[m3["member"].to_numpy() == 1].min() < 3.0


# --- carried-over hysplit fixes -------------------------------------------------------------

def test_find_hysplit_from_path_resolves_symlinked_exe(monkeypatch, tmp_path):
    root = _fake_hysplit(tmp_path)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "hyts_ens").symlink_to(root + "/exec/hyts_ens")
    monkeypatch.delenv("HYSPLIT_DIR", raising=False)
    monkeypatch.setenv("PATH", str(bin_dir))
    assert ctrace.find_hysplit() == os.path.realpath(root)


def test_hysplit_invalid_dir_message_names_it(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("HYSPLIT_DIR", str(tmp_path / "nope"))
    rc = ctrace.main(["hysplit", "--time", "2024-07-01 14:20", "--lat", "30", "--lon", "-90",
                      "--out", str(tmp_path / "o")])
    assert rc == 3
    err = capsys.readouterr().err
    assert "HYSPLIT_DIR" in err and str(tmp_path / "nope") in err


def test_hysplit_report_cautions_about_low_starts(monkeypatch, tmp_path):
    _hy_env(monkeypatch, tmp_path)
    _run_hy(tmp_path)
    md = (tmp_path / "hysplit.md").read_text()
    assert "250 m" in md and "generous" in md


def test_hysplit_passed_near_computed_once(monkeypatch, tmp_path):
    _hy_env(monkeypatch, tmp_path)
    n = []
    real = core.passed_near
    monkeypatch.setattr(core, "passed_near", lambda *a, **k: n.append(1) or real(*a, **k))
    assert _run_hy(tmp_path) == 0
    assert len(n) == 1


# --- health ---------------------------------------------------------------------------------

def _health_env(monkeypatch, tmp_path, hysplit="/fake/hy", bayou="/fake/bayou", iem=True, arl=True):
    def get(url, params=None, timeout=120):
        if not iem:
            raise ctrace.Stop(5, "source down")
        return b"{}"

    monkeypatch.setattr(ctrace.mwind, "_get", get)

    def rng(url, a, b, timeout=300):
        if not arl:
            raise ctrace.Stop(5, "arl down")
        return b"x" * (b - a + 1)

    monkeypatch.setattr(ctrace, "_range_get", rng)
    monkeypatch.setattr(ctrace, "find_hysplit", lambda: hysplit)
    monkeypatch.setattr(ctrace, "bayou_root", lambda: bayou)
    monkeypatch.setattr(ctrace, "_hysplit_version", lambda hdir: "5.5.0")
    monkeypatch.setattr(ctrace, "_aqs_cached_years", lambda: [2023, 2024])
    eric = types.SimpleNamespace(available_years=lambda: ["1900", "2023", "2024"])
    monkeypatch.setattr(ctrace, "load_eric", lambda: eric)


def test_health_reports_missing_hysplit(monkeypatch, tmp_path, capsys):
    _health_env(monkeypatch, tmp_path, hysplit=None)
    assert ctrace.main(["health"]) == 0
    out = capsys.readouterr().out
    assert "absent" in out and "HYSPLIT" in out
    assert out.count("\n") == 5


def test_health_all_ok(monkeypatch, tmp_path, capsys):
    _health_env(monkeypatch, tmp_path)
    assert ctrace.main(["health", "--data-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "2023, 2024" in out and "2024" in out and "5.5.0" in out and "writable" in out
    assert "DOWN" not in out and "absent" not in out


def test_health_exit_5_when_iem_down(monkeypatch, tmp_path, capsys):
    _health_env(monkeypatch, tmp_path, iem=False)
    assert ctrace.main(["health"]) == 5
    assert "DOWN" in capsys.readouterr().out


def test_health_exit_5_when_bayou_missing(monkeypatch, tmp_path, capsys):
    _health_env(monkeypatch, tmp_path, bayou=None)
    monkeypatch.setattr(ctrace, "load_eric", lambda: (_ for _ in ()).throw(ctrace.Stop(3, "no eric")))
    assert ctrace.main(["health"]) == 5
    assert "bayou" in capsys.readouterr().out


def test_health_arl_down_is_not_fatal(monkeypatch, tmp_path, capsys):
    _health_env(monkeypatch, tmp_path, arl=False)
    assert ctrace.main(["health"]) == 0
    assert "DOWN" in capsys.readouterr().out


def test_health_data_dir_unwritable(monkeypatch, tmp_path, capsys):
    _health_env(monkeypatch, tmp_path)
    ro = tmp_path / "ro"
    ro.mkdir()
    ro.chmod(0o500)
    try:
        if os.access(ro, os.W_OK):
            pytest.skip("running as a user who can write anywhere")
        assert ctrace.main(["health", "--data-dir", str(ro)]) == 0
        assert "not writable" in capsys.readouterr().out
    finally:
        ro.chmod(0o700)


def test_hysplit_version_does_not_wait_on_stdin(tmp_path):
    root = _fake_hysplit(tmp_path, "cat >/dev/null; echo ' HYSPLIT version: hysplit.v5.5.0'")
    assert ctrace._hysplit_version(root) == "5.5.0"
    root2 = _fake_hysplit(tmp_path / "b", "exec sleep 30")
    assert ctrace._hysplit_version(root2, timeout=0.5) is None


# --- test set (task 8): every fixture below is synthetic ---------------------------------------

import json
import random

import ctrace_testset as ts


def _doc(i, desc, ais, date="2024-05-01T00:00:00Z", media=("Air Quality",)):
    return {"id": i, "description": desc, "aiNumbers": list(ais), "documentDate": date,
            "media": list(media), "function": "Incidents - Non-Emergency", "pages": 2}


@pytest.mark.parametrize("text", ["T217900;", "T-218717", "T 220756", "incident T221222"])
def test_t_number_forms(text):
    assert ts.T_RE.search(text)


def test_t_number_not_an_nrc_number():
    assert not ts.T_RE.search("NRC 1234567")


def test_pool_excludes_catchall():
    docs = [_doc(1, "T 300001; Odor", [83589]), _doc(2, "T 300002; Odor", [206086]),
            _doc(3, "T 300003; Odor", [83589, 4885])]
    p = ts.pool(docs)
    assert list(p["t_number"]) == ["T300003"]
    assert p.attrs["catchall_only"] == 2


def test_pool_groups_by_t():
    docs = [_doc(1, "T 300001; Dust", [4885], "2024-05-01T00:00:00Z"),
            _doc(2, "FIF; T-300001; Dust Complaint", [4885], "2024-05-03T00:00:00Z")]
    p = ts.pool(docs)
    assert len(p) == 1
    assert p.iloc[0]["doc_ids"] == "1;2"
    assert p.iloc[0]["first_date"] == "2024-05-01"
    assert p.iloc[0]["kind"] == "dust"


def test_pool_fif_covering_several_t_numbers():
    p = ts.pool([_doc(1, "FIF; T 300001, T 300002; odor", [4885])])
    assert sorted(p["t_number"]) == ["T300001", "T300002"]
    assert set(p["doc_ids"]) == {"1"}


def test_pool_drops_other_media_words_and_counts_no_t():
    docs = [_doc(1, "T 300001; Odor", [4885], media=("Water",)),
            _doc(2, "T 300002; permit renewal", [4885]),
            _doc(3, "Odor complaint no number", [4885]),
            _doc(4, "T 300004; Smoke", [4885])]
    p = ts.pool(docs)
    assert list(p["t_number"]) == ["T300004"]
    assert p.attrs["no_t_number"] == 1
    assert p.attrs["docs_kept"] == 2


def test_pool_kinds():
    docs = [_doc(1, "T 300001; Odor", [4885]), _doc(2, "T 300002; Dust Complaint", [4885]),
            _doc(3, "T 300003; smoke complaint", [4885]), _doc(4, "T 300004; Flaring Complaint", [4885]),
            _doc(5, "T 300005; citizen complaint", [4885])]
    p = ts.pool(docs).set_index("t_number")["kind"]
    assert p.to_dict() == {"T300001": "odor", "T300002": "dust", "T300003": "smoke",
                           "T300004": "flaring", "T300005": "other"}


def test_order_deterministic():
    ts_in = ["T5", "T3", "T1", "T4", "T2"]
    want = sorted(ts_in)
    random.Random(20261217).shuffle(want)
    assert ts.order(ts_in) == want
    assert ts.order(ts_in) == ts.order(list(reversed(ts_in)))


def _sheet(tmp_path, rows=3):
    df = pd.DataFrame({c: [""] * rows for c in ts.SHEET_COLS})
    df["seq"] = range(1, rows + 1)
    df["t_number"] = [f"T9{i:05d}" for i in range(rows)]
    path = tmp_path / "sheet.csv"
    df.to_csv(path, index=False)
    return str(path)


def test_freeze_detects_edit(tmp_path):
    path = _sheet(tmp_path)
    rec = ts.freeze(path, str(tmp_path))
    assert rec["rows"] == 3 and len(rec["sha256"]) == 64
    ts.check_frozen(path, str(tmp_path))
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.loc[0, "finding"] = "edited"
    df.to_csv(path, index=False)
    with pytest.raises(ctrace.Stop) as e:
        ts.check_frozen(path, str(tmp_path))
    assert e.value.code == 4


def test_check_frozen_missing_record(tmp_path):
    with pytest.raises(ctrace.Stop) as e:
        ts.check_frozen(_sheet(tmp_path), str(tmp_path))
    assert e.value.code == 4


def test_sheet_in_seeded_order_with_batches(tmp_path):
    docs = [_doc(100 + i, f"T 30000{i}; Odor", [4885]) for i in range(5)]
    ts.pool(docs).to_csv(tmp_path / "pool.csv", index=False)
    assert ctrace.main(["testset", "sheet", "--data-dir", str(tmp_path)]) == 0
    sh = pd.read_csv(tmp_path / "sheet.csv", dtype=str, keep_default_na=False)
    assert list(sh.columns) == ts.SHEET_COLS
    assert list(sh["t_number"]) == ts.order([f"T30000{i}" for i in range(5)])
    assert list(sh["seq"]) == ["1", "2", "3", "4", "5"]
    assert (sh["finding"] == "").all() and (sh["downloaded"] == "").all()
    lines = (tmp_path / "batches.txt").read_text().strip().splitlines()
    assert len(lines) == 1
    assert sorted(lines[0].split()) == sorted(str(100 + i) for i in range(5))


def test_batches_of_twenty():
    assert [len(b) for b in ts.batches([str(i) for i in range(45)])] == [20, 20, 5]


def test_sheet_refuses_to_overwrite_frozen_sheet(tmp_path):
    docs = [_doc(1, "T 300001; Odor", [4885])]
    ts.pool(docs).to_csv(tmp_path / "pool.csv", index=False)
    assert ctrace.main(["testset", "sheet", "--data-dir", str(tmp_path)]) == 0
    ts.freeze(str(tmp_path / "sheet.csv"), str(tmp_path))
    assert ctrace.main(["testset", "sheet", "--data-dir", str(tmp_path)]) == 4


def test_edms_fetch_pages_until_total():
    calls = []

    def post(body):
        calls.append(body["filter"]["skip"])
        skip = body["filter"]["skip"]
        return {"total": 7, "data": [{"id": i} for i in range(skip, min(skip + 3, 7))]}

    docs = ts.edms_fetch(post=post, page=3)
    assert [d["id"] for d in docs] == list(range(7))
    assert calls == [0, 3, 6]


def test_edms_body_is_statewide_air_quality_incident_functions():
    body = ts.edms_body(0, 500)
    assert body["filter"]["aiInformation"] == ""
    assert body["refinerFilter"]["medias"] == ["Air Quality"]
    assert body["refinerFilter"]["functions"] == ts.FUNCS
    assert body["filter"]["documentDateRange"]["start"].startswith("2024-01-01")
    assert body["filter"]["documentDateRange"]["end"].startswith("2025-12-31")


def test_geocode_caches_and_flags_nonexact(tmp_path):
    cache = str(tmp_path / "geocode-cache.json")
    n = []

    def fetch(addr):
        n.append(addr)
        if addr.startswith("1 "):
            return [{"matchedAddress": "1 EXAMPLE ST, TESTVILLE, LA", "coordinates": {"x": -90.5, "y": 30.0}}]
        return [{"matchedAddress": "EXAMPLE ST, TESTVILLE, LA", "coordinates": {"x": -90.6, "y": 30.1}}]

    a = ts.geocode("1 Example St, Testville, LA", cache, fetch=fetch)
    assert (a["lat"], a["lon"], a["match"]) == (30.0, -90.5, "Match")
    assert a["m"] == ts.GEOCODE_EXACT_M
    assert ts.geocode("1 Example St, Testville, LA", cache, fetch=fetch) == a
    assert len(n) == 1
    b = ts.geocode("9 Example St, Testville, LA", cache, fetch=fetch)
    assert b["match"] == "Non_Exact" and b["m"] == "unknown"
    c = ts.geocode("Nowhere Rd", cache, fetch=lambda addr: [])
    assert c["match"] == "No_Match" and c["lat"] is None
    assert json.load(open(cache))


def test_geocode_intersection_text():
    assert ts.geocode_text("Alpha St", "Beta Ave", "Testville") == "Alpha St & Beta Ave, Testville, LA"


def test_geocode_fill_sets_only_empty_rows(tmp_path):
    path = _sheet(tmp_path, 2)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.loc[0, "location_text"] = "1 Example St, Testville, LA"
    df.to_csv(path, index=False)
    ts.fill_geocode(str(tmp_path), fetch=lambda a: [
        {"matchedAddress": "1 EXAMPLE ST", "coordinates": {"x": -90.5, "y": 30.0}}])
    out = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert out.loc[0, "lat"] == "30.0" and out.loc[0, "geocode_match"] == "Match"
    assert out.loc[1, "lat"] == ""


def test_wind_check_no_direction(tmp_path, monkeypatch, capsys):
    path = _sheet(tmp_path, 2)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.loc[0, ["obs_time_local", "lat", "lon"]] = ["2024-05-01 14:30", "30.0", "-90.5"]
    df.to_csv(path, index=False)
    seen = []

    def fake(t_utc, lat, lon):
        seen.append(t_utc)
        return {"station": "KXXX", "km": 7.25, "n_obs": 3}

    monkeypatch.setattr(ts, "wind_availability", fake)
    assert ctrace.main(["testset", "wind-check", "--data-dir", str(tmp_path)]) == 0
    out = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert list(out.columns) == ts.SHEET_COLS
    assert not [c for c in out.columns if c in ("ws", "wd") or "speed" in c or "direction" in c]
    assert out.loc[0, "wind_station"] == "KXXX" and out.loc[0, "wind_obs_in_hour"] == "yes"
    assert out.loc[0, "wind_km"] == "7.2"
    assert out.loc[1, "wind_station"] == ""
    assert seen == [pd.Timestamp("2024-05-01 19:30", tz="UTC")]
    assert "KXXX" not in capsys.readouterr().out


def test_wind_availability_returns_no_speed_or_direction(monkeypatch):
    obs = pd.DataFrame({"time_utc": [_utc("2024-05-01 19:10"), _utc("2024-05-01 19:50"),
                                     _utc("2024-05-01 20:10")], "ws_ms": [3.0, 4.0, 5.0],
                        "wd_deg": [90.0, 100.0, 110.0], "variable": False})
    monkeypatch.setattr(ctrace, "aqs_wind_sites", lambda *a, **k: [])
    monkeypatch.setattr(ts.mwind, "nearest_asos", lambda lat, lon: [{"id": "XXX", "name": "x", "km": 12.0}])
    monkeypatch.setattr(ts.mwind, "fetch_asos", lambda *a, **k: obs)
    r = ts.wind_availability(_utc("2024-05-01 19:30"), 30.0, -90.0)
    assert r == {"station": "XXX", "km": 12.0, "n_obs": 2}


def test_sheet_refuses_to_wipe_annotations_unless_forced(tmp_path):
    ts.pool([_doc(1, "T 300001; Odor", [4885])]).to_csv(tmp_path / "pool.csv", index=False)
    assert ctrace.main(["testset", "sheet", "--data-dir", str(tmp_path)]) == 0
    # An untouched sheet is safe to rebuild.
    assert ctrace.main(["testset", "sheet", "--data-dir", str(tmp_path)]) == 0
    path = tmp_path / "sheet.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.loc[0, "finding"] = "annotated"
    df.to_csv(path, index=False)
    assert ctrace.main(["testset", "sheet", "--data-dir", str(tmp_path)]) == 4
    assert pd.read_csv(path, dtype=str, keep_default_na=False).loc[0, "finding"] == "annotated"
    assert ctrace.main(["testset", "sheet", "--data-dir", str(tmp_path), "--force"]) == 0
    assert pd.read_csv(path, dtype=str, keep_default_na=False).loc[0, "finding"] == ""


def test_geocode_street_without_number_is_not_exact(tmp_path):
    cache = str(tmp_path / "c.json")
    hit = lambda a: [{"matchedAddress": "EXAMPLE ST, TESTVILLE, LA", "coordinates": {"x": -90.5, "y": 30.0}}]
    a = ts.geocode("Example St, Testville, LA", cache, fetch=hit)
    assert a["match"] == "Non_Exact" and a["m"] == "unknown"
    for text in ("Alpha St & Beta Ave, Testville, LA", "Alpha St and Beta Ave, Testville, LA"):
        b = ts.geocode(text, cache, fetch=hit)
        assert b["match"] == "Match" and b["m"] == ts.GEOCODE_EXACT_M


def test_second_freeze_refused(tmp_path):
    path = _sheet(tmp_path)
    first = ts.freeze(path, str(tmp_path))
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.loc[0, "finding"] = "edited"
    df.to_csv(path, index=False)
    with pytest.raises(ctrace.Stop) as e:
        ts.freeze(path, str(tmp_path))
    assert e.value.code == 4
    assert json.load(open(tmp_path / "freeze.json"))["sha256"] == first["sha256"]


# --- Test C: verdict, shift baseline, named position --------------------------------------------

@pytest.mark.parametrize("n,hits,p,want", [(14, 14, 0.001, "INCOMPLETE"), (20, 14, 0.01, "PASS"),
                                           (20, 13, 0.01, "FAIL"), (20, 15, 0.06, "FAIL")])
def test_verdict_rules(n, hits, p, want):
    assert core.verdict(n, hits, p) == want


def _south_wind_hourly(days_ok, base="2024-05-10", wd=180.0):
    rows = []
    for d in days_ok:
        day = pd.Timestamp(base) + pd.Timedelta(days=d)
        for h in (14, 15):
            rows.append((f"{day:%Y-%m-%d} {h}:00", 4.0, wd))
    return _hourly(rows)


def test_shift_table_hits_misses_and_none():
    t = _utc("2024-05-10 15:30")
    hourly = pd.concat([_south_wind_hourly([0, 8]), _south_wind_hourly([7], wd=0.0)], ignore_index=True)
    named = (30.0 - 5.0 / 111.19, -90.0, "eric-rp")
    tab = core.shift_table(hourly, None, t, (30.0, -90.0), named)
    assert set(tab) == set(range(-60, -6)) | set(range(7, 61))
    assert len(tab) == 108
    assert tab[8] is True
    assert tab[7] is False
    assert tab[-7] is None


def test_shift_baseline_signal():
    tables = [{**{s: False for s in list(range(7, 61)) + list(range(-60, -6))}, 0: True} for _ in range(20)]
    p, rates = core.shift_baseline(tables, n=999)
    assert len(rates) == 999
    assert p <= 0.001


def test_shift_baseline_redraw_none():
    dead = {s: None for s in list(range(7, 61)) + list(range(-60, -6))}
    live = {s: True for s in dead}
    p, rates = core.shift_baseline([dead, live], observed=1.0, n=50)
    assert np.all(rates == 1.0) and p == 1.0
    p2, rates2 = core.shift_baseline([dead], observed=1.0, n=50)
    assert len(rates2) == 50 and p2 == 1.0


def test_shift_baseline_is_seeded():
    tab = {s: s % 3 == 0 for s in list(range(7, 61)) + list(range(-60, -6))}
    a = core.shift_baseline([tab] * 5, observed=0.5, n=100)
    b = core.shift_baseline([tab] * 5, observed=0.5, n=100)
    assert a[0] == b[0] and np.array_equal(a[1], b[1])


def test_named_position_fallbacks():
    pts = pd.DataFrame([
        {"ai": "100", "rp_id": "a", "lat": 30.10, "lon": -90.0},
        {"ai": "100", "rp_id": "b", "lat": 30.02, "lon": -90.0},
        {"ai": "200", "rp_id": "c", "lat": 30.50, "lon": -90.0},
    ])
    base = {"lat": "30.0", "lon": "-90.0", "named_ai": "100", "named_lat": "30.5004", "named_lon": "-90.0",
            "named_coord_source": "edms"}
    assert core.named_position(base, pts) == (30.02, -90.0, "eric-rp")
    # AI 300 has no release point; AI 200's stack is 45 m from the EDMS coordinate.
    assert core.named_position({**base, "named_ai": "300"}, pts) == (30.50, -90.0, "eric-same-site")
    far = {**base, "named_ai": "300", "named_lat": "30.30"}
    assert core.named_position(far, pts) == (30.30, -90.0, "edms")
    assert core.named_position({**far, "named_coord_source": "frs"}, pts)[2] == "frs"
    with pytest.raises(ValueError):
        core.named_position({**far, "named_lat": "", "named_lon": ""}, pts)


def test_validate_cone_refuses_unfrozen(tmp_path):
    _sheet(tmp_path)
    assert ctrace.main(["validate", "cone", "--data-dir", str(tmp_path)]) == 4


def _validate_env(tmp_path, monkeypatch, n_ok=16, calm_day=None, nostation_day=None, south_only_day0=True):
    sh = pd.DataFrame({c: [""] * (n_ok + 3) for c in ts.SHEET_COLS})
    sh["seq"] = range(1, len(sh) + 1)
    sh["t_number"] = [f"T9{i:05d}" for i in range(len(sh))]
    south = 30.0 - 5.0 / 111.19
    for i in range(len(sh)):
        sh.loc[i, ["obs_time_local", "lat", "lon", "geocode_m", "names_facility", "named_ai", "named_lat",
                   "named_lon", "named_coord_source"]] = [f"2024-05-{i + 2:02d} 14:30", "30.0", "-90.0", "100",
                                                         "yes", "100", str(south), "-90.0", "edms"]
    sh.loc[n_ok, "names_facility"] = ""
    sh.loc[n_ok + 1, "geocode_m"] = "unknown"
    sh.loc[n_ok + 2, "obs_time_local"] = "2024-05-30"
    path = tmp_path / "sheet.csv"
    sh.to_csv(path, index=False)
    ts.freeze(str(path), str(tmp_path))

    pts = pd.DataFrame([{"ai": "100", "ai_name": "N", "rp_id": "a", "lat": south, "lon": -90.0},
                        {"ai": "200", "ai_name": "O", "rp_id": "b", "lat": 30.0 - 4.0 / 111.19, "lon": -90.0},
                        {"ai": "300", "ai_name": "P", "rp_id": "c", "lat": 30.0 + 4.0 / 111.19, "lon": -90.0}])
    monkeypatch.setattr(ctrace, "load_eric", lambda: object())
    monkeypatch.setattr(ctrace, "eric_year", lambda t, eric=None: 2023)
    monkeypatch.setattr(ctrace, "release_points", lambda *a, **k: (pts, {}))

    def wind_at(t, lat, lon, *a, **k):
        if nostation_day is not None and t.day == nostation_day:
            raise ctrace.Stop(3, "no station")
        w = _wind(answer=t.day != calm_day, reason=None if t.day != calm_day else "calm", wd=180.0, ws=4.0)
        w["source"] = {"kind": "asos", "id": "XXX", "name": "x", "km": 5.0}
        return w, []

    monkeypatch.setattr(ctrace, "wind_at", wind_at)

    def inputs(src, t, lat, lon):
        rows = []
        for d in range(-61, 62):
            day = t.floor("h") + pd.Timedelta(days=d)
            for h in (-1, 0):
                rows.append((str(day + pd.Timedelta(hours=h)), 4.0, 180.0 if d == 0 else 0.0))
        return _hourly([(r[0][:16], r[1], r[2]) for r in rows]), None

    monkeypatch.setattr(ts, "shift_inputs", inputs)
    return path


def test_validate_cone_end_to_end(tmp_path, monkeypatch, capsys):
    _validate_env(tmp_path, monkeypatch, n_ok=18, calm_day=3, nostation_day=4)
    code = ctrace.main(["validate", "cone", "--data-dir", str(tmp_path), "--n", "99"])
    out = capsys.readouterr().out
    assert code == 0
    res = json.load(open(tmp_path / "test-C-result.json"))
    assert res["verdict"] == "PASS"
    assert res["excluded"] == {"not named": 1, "location": 1, "time": 1}
    g = res["groups"]["all"]
    assert (g["scored"], g["hits"], g["rate"]) == (16, 16, 1.0)
    assert g["no_answer"] == {"calm": 1, "no station": 1}
    assert g["p"] == 0.0
    assert g["median_other_in_cone"] == 1.0
    assert res["groups"]["station_le_10km"]["scored"] == 16
    assert res["groups"]["station_10_25km"]["scored"] == 0
    assert res["groups"]["non_eric"]["scored"] == 0 and res["groups"]["eric"]["scored"] == 16
    assert "T9" not in out and "PASS" in out


def test_validate_cone_incomplete_exit_5(tmp_path, monkeypatch, capsys):
    _validate_env(tmp_path, monkeypatch, n_ok=5)
    assert ctrace.main(["validate", "cone", "--data-dir", str(tmp_path), "--n", "20"]) == 5
    assert json.load(open(tmp_path / "test-C-result.json"))["verdict"] == "INCOMPLETE"


def test_validate_cone_fail_exit_1_prints_unvalidated(tmp_path, monkeypatch, capsys):
    _validate_env(tmp_path, monkeypatch, n_ok=16)
    monkeypatch.setattr(ts, "shift_inputs", lambda src, t, lat, lon: (_hourly(
        [(str(t.floor("h") + pd.Timedelta(hours=h, days=d))[:16], 4.0, 180.0)
         for d in range(-61, 62) for h in (-1, 0)]), None))
    assert ctrace.main(["validate", "cone", "--data-dir", str(tmp_path), "--n", "99"]) == 1
    assert "UNVALIDATED" in capsys.readouterr().out


def test_aqs_year_cache_one_query_per_year_filters_and_sorts(monkeypatch):
    calls = []
    sites = [{"site_id": "A", "poc": "1", "lat": 30.00, "lon": -90.00, "km": 0.0, "rows_path": "a"},
             {"site_id": "B", "poc": "1", "lat": 30.05, "lon": -90.00, "km": 0.0, "rows_path": "b"},
             {"site_id": "C", "poc": "1", "lat": 31.00, "lon": -90.00, "km": 0.0, "rows_path": "c"}]
    monkeypatch.setattr(ctrace, "aqs_wind_sites", lambda lat, lon, year, km=10.0: calls.append((year, km)) or sites)
    with ts.aqs_year_cache([(30.01, -90.0), (30.04, -90.0)]):
        got = ctrace.aqs_wind_sites(30.04, -90.0, 2024)
        assert [s["site_id"] for s in got] == ["B", "A"]
        assert got[0]["km"] < got[1]["km"] < 10.0
        assert [x["site_id"] for x in ctrace.aqs_wind_sites(30.01, -90.0, 2024, km=2.0)] == ["A"]
        ctrace.aqs_wind_sites(30.01, -90.0, 2023)
        assert [c[0] for c in calls] == [2024, 2023]
        assert calls[0][1] >= 25.0
    assert ctrace.aqs_wind_sites is not None and len(calls) == 2


def test_shift_inputs_asos_window(monkeypatch):
    seen = []
    obs = pd.DataFrame({"time_utc": [_utc("2024-05-10 15:10")], "ws_ms": [4.0], "wd_deg": [180.0],
                        "variable": [np.nan]})
    monkeypatch.setattr(ts.mwind, "fetch_asos", lambda st, lo, hi: seen.append((st, lo, hi)) or obs)
    t = _utc("2024-05-10 15:30")
    hourly, o = ts.shift_inputs({"kind": "asos", "id": "XXX"}, t, 30.0, -90.0)
    assert seen == [("XXX", t - pd.Timedelta(days=61), t + pd.Timedelta(days=61))]
    assert len(hourly) == 1 and o["variable"].tolist() == [False]


def test_shift_inputs_aqs_reads_matching_site_poc(monkeypatch):
    monkeypatch.setattr(ctrace, "aqs_wind_sites", lambda lat, lon, y, km=10.0: [
        {"site_id": "S1", "poc": "1", "rows_path": f"x{y}"}, {"site_id": "S1", "poc": "2", "rows_path": f"y{y}"}])
    got = {}
    monkeypatch.setattr(ts.mwind, "read_aqs_wind", lambda path, site, poc: got.update(p=path, s=site, c=poc)
                        or _hourly([("2024-05-10 15:00", 3.0, 90.0)]).drop(columns="n_obs"))
    hourly, o = ts.shift_inputs({"kind": "aqs-site", "id": "S1", "name": "POC 2"}, _utc("2024-05-10 15:30"),
                                30.0, -90.0)
    assert got == {"p": "y2024", "s": "S1", "c": "2"} and o is None and hourly["n_obs"].iloc[0] == 1


def test_shift_inputs_aqs_without_rows_falls_back_to_asos(monkeypatch):
    monkeypatch.setattr(ctrace, "aqs_wind_sites", lambda *a, **k: [])
    monkeypatch.setattr(ts.mwind, "nearest_asos", lambda lat, lon: [{"id": "NEAR", "name": "n", "km": 8.0}])
    obs = pd.DataFrame({"time_utc": [_utc("2024-05-10 15:10")], "ws_ms": [4.0], "wd_deg": [180.0],
                        "variable": [False]})
    seen = []
    monkeypatch.setattr(ts.mwind, "fetch_asos", lambda st, lo, hi: seen.append(st) or obs)
    hourly, o = ts.shift_inputs({"kind": "aqs-site", "id": "S1", "name": "POC 1"}, _utc("2024-05-10 15:30"),
                                30.0, -90.0)
    assert seen == ["NEAR"] and len(hourly) == 1 and o is not None


# --- Test H: decoy baseline and `validate hysplit` ----------------------------------------------

def _facs(rows):
    return pd.DataFrame(rows, columns=["ai", "km", "hit"])


def test_decoy_within_25pct():
    # Only A (12 km) is a legal decoy for a 10 km named facility. B and C sit just outside the
    # +-25% band and N is the named facility itself; all three would score hits if drawn.
    c = [{"named_ai": "N", "named_km": 10.0, "hit": True}]
    f = [_facs([("N", 10.0, True), ("A", 12.0, False), ("B", 12.6, True), ("C", 7.4, True)])]
    p, rates = core.decoy_baseline(c, f, n=200)
    assert len(rates) == 200 and np.all(rates == 0.0)
    assert p == 0.0


def test_decoy_edges_inclusive_and_seeded():
    c = [{"named_ai": "N", "named_km": 10.0, "hit": True}]
    f = [_facs([("N", 10.0, True), ("A", 12.5, True), ("B", 7.5, False)])]
    a = core.decoy_baseline(c, f, n=300)
    b = core.decoy_baseline(c, f, n=300)
    assert np.array_equal(a[1], b[1]) and a[0] == b[0]
    assert set(np.unique(a[1])) == {0.0, 1.0}


def test_decoy_no_candidates_counted():
    c = [{"named_ai": "N", "named_km": 10.0, "hit": True}, {"named_ai": "M", "named_km": 3.0, "hit": True}]
    f = [_facs([("N", 10.0, True), ("A", 11.0, False)]), _facs([("M", 3.0, True), ("Z", 20.0, True)])]
    pools, left_out = core.decoy_pools(c, f)
    assert left_out == 1 and len(pools) == 1
    # The left-out complaint is out of the observed count too: 1 hit of 1, not 2 of 2.
    p, rates = core.decoy_baseline(c, f, n=50)
    assert np.all(rates == 0.0) and p == 0.0
    p2, r2 = core.decoy_baseline(c[1:], f[1:], n=50)
    assert len(r2) == 50 and p2 == 1.0


def test_changed_answer():
    cone = pd.DataFrame({"ai": ["100", "200", "300"], "status": ["inside", "inside", "outside"]})
    hys = pd.DataFrame({"ai": ["100", "200", "300"], "status": ["not passed near", "passed near", "passed near"]})
    r = core.changed_answer(cone, hys, "100")
    assert r["changed"] is True and r["cone_hit"] is True and r["hys_hit"] is False
    assert r["jaccard"] == pytest.approx(1 / 3)
    r2 = core.changed_answer(cone, hys, "200")
    assert r2["changed"] is False and r2["cone_hit"] and r2["hys_hit"]
    empty = pd.DataFrame({"ai": [], "status": []})
    assert core.changed_answer(empty, empty, "1")["jaccard"] == 1.0


def _hy_validate(tmp_path, monkeypatch, nostation=(), calm=(), n_ok=27, east=False, gb_bytes=1000):
    """Frozen sheet whose complaint days are 2..n_ok+1. Stubs every network and HYSPLIT call."""
    _validate_env(tmp_path, monkeypatch, n_ok=n_ok)
    south = 30.0 - 5.0 / 111.19
    pts = pd.DataFrame([
        {"ai": "100", "ai_name": "N", "rp_id": "a", "lat": south, "lon": -90.0},
        {"ai": "200", "ai_name": "O", "rp_id": "b", "lat": 30.0, "lon": -90.0 + 5.0 / (111.19 * np.cos(np.radians(30)))},
        {"ai": "300", "ai_name": "P", "rp_id": "c", "lat": 30.0, "lon": -90.0 - 5.0 / (111.19 * np.cos(np.radians(30)))}])
    monkeypatch.setattr(ctrace, "release_points", lambda *a, **k: (pts, {}))

    def wind_at(t, lat, lon, *a, **k):
        if t.day in nostation:
            raise ctrace.Stop(3, "no station")
        w = _wind(answer=t.day not in calm, reason="calm" if t.day in calm else None)
        w["source"] = {"kind": "asos", "id": "XXX", "name": "x", "km": 5.0}
        return w, []

    monkeypatch.setattr(ctrace, "wind_at", wind_at)
    calls = {"run": [], "met": []}
    monkeypatch.setattr(ctrace, "find_hysplit", lambda: "/fake/hysplit")
    monkeypatch.setattr(ts, "_day_period_bytes", lambda day: gb_bytes)
    monkeypatch.setattr(ctrace, "_cut_covering", lambda *a, **k: None)
    monkeypatch.setattr(ctrace, "fetch_met", lambda start, hours, met_dir, yes: calls["met"].append(
        (start, met_dir, yes)) or ["m.bin"])

    def run_ens(hdir, work, start, lat, lon, h, hours, met):
        calls["run"].append((start, lat, h))
        rows = []
        for m in (1, 2):
            for age, d in ((0, 0.0), (-3, 5.0), (-6, 10.0)):
                dlat = 0.0 if east else -d / 111.19
                dlon = d / (111.19 * np.cos(np.radians(lat))) if east else 0.0
                rows.append({"member": m, "age_h": float(age), "time_utc": start + pd.Timedelta(hours=age),
                             "lat": lat + dlat, "lon": lon + dlon, "height": h})
        return pd.DataFrame(rows)

    monkeypatch.setattr(ctrace, "run_ens", run_ens)
    return calls


def _h(tmp_path, *extra):
    return ctrace.main(["validate", "hysplit", "--data-dir", str(tmp_path), "--n", "99", *extra])


def test_validate_hysplit_pass_and_split(tmp_path, monkeypatch, capsys):
    nos = set(range(2, 18))  # 16 complaints with no station; 11 more answered by the cone
    calls = _hy_validate(tmp_path, monkeypatch, nostation=nos, calm=set())
    assert _h(tmp_path) == 0
    out = capsys.readouterr().out
    res = json.load(open(tmp_path / "test-H-result.json"))
    assert res["test"] == "H" and res["verdict"] == "PASS"
    s = res["scored"]
    assert (s["scored"], s["hits"], s["rate"], s["p"], s["left_out_no_decoy"]) == (16, 16, 1.0, 0.0, 0)
    assert s["cone_unscored"] == {"no station": 16}
    assert res["compare"] == {"n": 11, "changed": 0, "unchanged": 11, "mean_jaccard": 1.0}
    assert len(calls["run"]) == 2 * 27 and {c[2] for c in calls["run"]} == {10.0, 100.0}
    assert calls["met"] and all(m[1] == str(tmp_path / "met") and m[2] is False for m in calls["met"])
    assert "T9" not in out and "PASS" in out


def test_validate_hysplit_calm_counts_as_unscored(tmp_path, monkeypatch):
    _hy_validate(tmp_path, monkeypatch, nostation=set(range(2, 10)), calm=set(range(10, 18)))
    assert _h(tmp_path) == 0
    s = json.load(open(tmp_path / "test-H-result.json"))["scored"]
    assert s["cone_unscored"] == {"calm": 8, "no station": 8} and s["scored"] == 16


def test_validate_hysplit_incomplete_exit_5(tmp_path, monkeypatch):
    _hy_validate(tmp_path, monkeypatch, nostation={2, 3, 4})
    assert _h(tmp_path) == 5
    res = json.load(open(tmp_path / "test-H-result.json"))
    assert res["verdict"] == "INCOMPLETE" and res["scored"]["scored"] == 3
    assert res["compare"]["n"] == 15


def test_validate_hysplit_fail_exit_1_changed_answer(tmp_path, monkeypatch, capsys):
    _hy_validate(tmp_path, monkeypatch, nostation=set(range(2, 18)), east=True)
    assert _h(tmp_path) == 1
    assert "UNVALIDATED" in capsys.readouterr().out
    res = json.load(open(tmp_path / "test-H-result.json"))
    assert res["scored"]["hits"] == 0 and res["verdict"] == "FAIL"
    # The cone said inside; the eastward trajectories miss the named facility.
    assert res["compare"]["changed"] == 11 and res["compare"]["unchanged"] == 0


def test_validate_hysplit_compare_is_first_15_cone_answered(tmp_path, monkeypatch):
    nos = {3, 5, 7, 9, 11, 13, 15, 17, 19, 21}
    calls = _hy_validate(tmp_path, monkeypatch, nostation=nos)
    _h(tmp_path)
    answered = [d for d in range(2, 29) if d not in nos]
    assert len(answered) == 17
    ran = {c[0].day for c in calls["run"]}
    assert ran == nos | set(answered[:15])
    assert json.load(open(tmp_path / "test-H-result.json"))["compare"]["n"] == 15


def test_validate_hysplit_gate_reports_gb_and_writes_nothing(tmp_path, monkeypatch, capsys):
    calls = _hy_validate(tmp_path, monkeypatch, nostation=set(range(2, 18)), gb_bytes=55_722_504)
    assert _h(tmp_path) == 4
    err = capsys.readouterr().err
    assert "GB" in err and "--yes-download" in err
    assert not (tmp_path / "test-H-result.json").exists()
    assert calls["run"] == [] and calls["met"] == []
    assert _h(tmp_path, "--yes-download") == 0
    assert calls["met"] and all(m[2] is True for m in calls["met"])


def test_met_bytes_needed_dedups_days_and_skips_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(ts, "_day_period_bytes", lambda day: 100)
    monkeypatch.setattr(ctrace, "_cut_covering", lambda *a, **k: None)
    a = _utc("2024-05-10 20:00")
    one = ts.met_bytes_needed([a], str(tmp_path))
    assert one == 100 * len(core.met_periods(a, 6.0))
    # The same start twice downloads once; a second start inside the first's cut adds nothing.
    assert ts.met_bytes_needed([a, a, a + pd.Timedelta(hours=1)], str(tmp_path)) == one
    monkeypatch.setattr(ctrace, "_cut_covering", lambda *a, **k: "on-disk")
    assert ts.met_bytes_needed([a], str(tmp_path)) == 0


def test_fetch_met_never_cuts_a_one_period_file(monkeypatch, tmp_path):
    _server(monkeypatch)
    # A trace ending at 00 UTC needs only that day's first period; a last-period-only day is
    # widened the other way.
    out = ctrace.fetch_met(_utc("2025-10-02 00:00"), 3, str(tmp_path), yes=True)
    names = [p.rsplit("/", 1)[1] for p in out]
    assert names == ["20251001_nam12_18-21.bin", "20251002_nam12_00-03.bin"]
    pb = core.arl_layout(_day_file(__import__("datetime").date(2025, 10, 1)))["period_bytes"]
    assert all(p.stat().st_size >= 2 * pb for p in tmp_path.glob("*.bin"))
