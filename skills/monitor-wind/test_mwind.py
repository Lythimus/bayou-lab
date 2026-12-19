"""Tests for monitor-wind. Offline by default; `-m net` calls IEM, `-m oracle` runs R openair."""
import numpy as np
import pandas as pd
import pytest

import mwind_core as core


# --- Task 1: wind arithmetic and sectors -------------------------------------------------------

def test_vector_mean_wraps():
    d = core.vector_mean_dir(np.array([350.0, 10.0]))
    assert min(d % 360, 360 - d % 360) < 1e-9


def test_vector_mean_empty_is_nan():
    assert np.isnan(core.vector_mean_dir(np.array([])))


def test_sector_of_north():
    got = core.sector_of(np.array([0.0, 359.0, 360.0, 14.9, 15.0, 195.0]))
    assert got.tolist() == [0, 0, 0, 0, 30, 210]


def test_bearing_known():
    assert abs(core.bearing_deg(30, -90, 31, -90)) < 1e-6
    b = core.bearing_deg(30, -90, 30, -89)
    assert 89 < b < 90
    assert 110 < core.haversine_km(30, -90, 31, -90) < 112


def _obs(rows):
    return pd.DataFrame(
        {
            "time_utc": pd.to_datetime([r[0] for r in rows], utc=True),
            "ws_ms": [r[1] for r in rows],
            "wd_deg": [r[2] for r in rows],
            "variable": [r[3] for r in rows],
        }
    )


def test_hourly_from_obs_calm_variable():
    obs = _obs(
        [
            ("2024-01-01 10:53", 3.0, 350.0, False),
            ("2024-01-01 10:20", 3.0, 10.0, False),
            ("2024-01-01 11:53", 4.0, 90.0, False),
            ("2024-01-01 12:10", 0.0, np.nan, False),   # 0 kt
            ("2024-01-01 12:40", 0.2, 200.0, False),
            ("2024-01-01 13:53", 2.5, np.nan, True),    # VRB only
        ]
    )
    h = core.hourly_from_obs(obs).set_index("hour_utc")
    t = lambda s: pd.Timestamp(s, tz="UTC")
    assert h.loc[t("2024-01-01 10:00"), "n_obs"] == 2
    w10 = h.loc[t("2024-01-01 10:00"), "wd"]
    assert min(w10 % 360, 360 - w10 % 360) < 1e-6
    assert h.loc[t("2024-01-01 11:00"), "wd"] == pytest.approx(90.0)
    assert not h.loc[t("2024-01-01 11:00"), "calm"]
    assert h.loc[t("2024-01-01 12:00"), "calm"]
    assert h.loc[t("2024-01-01 13:00"), "variable"]
    assert np.isnan(h.loc[t("2024-01-01 13:00"), "wd"])
    assert h.loc[t("2024-01-01 13:00"), "ws"] == pytest.approx(2.5)


# --- Task 2: readers and join ------------------------------------------------------------------

import csv
import json
import mwind

SCHEMA = [
    "source", "network", "site_id", "poc", "monitor_id", "site_name", "latitude", "longitude",
    "datum", "parameter_code", "parameter", "method_code", "method_type", "method_name",
    "sample_start_local", "sample_start_utc", "sample_end_local", "duration", "statistic",
    "value", "value_text", "unit", "mdl", "uncertainty", "qualifier", "validity", "event_type",
    "sample_type", "observation_count", "report_id", "frs_id", "date_of_last_change",
    "retrieved", "extra",
]


def _ref_rows(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SCHEMA)
        w.writeheader()
        for r in rows:
            base = dict.fromkeys(SCHEMA, "")
            base.update({"source": "aqs-airdata", "site_id": "22-033-0009", "poc": "1",
                         "latitude": "30.46", "longitude": "-91.18", "parameter_code": "42401",
                         "parameter": "Sulfur dioxide", "unit": "Parts per billion",
                         "duration": "1 HOUR", "method_type": "FEM"})
            base.update(r)
            w.writerow(base)


def test_join_dst_week_no_duplicates(tmp_path):
    utc = pd.date_range("2024-03-08", "2024-03-12 23:00", freq="h", tz="UTC")
    local = utc.tz_convert("America/Chicago")  # skips 02:00 on 03-10
    rows = [{"sample_start_local": l.strftime("%Y-%m-%dT%H:%M"),
             "sample_start_utc": u.strftime("%Y-%m-%dT%H:%M:00Z"), "value": str(i)}
            for i, (u, l) in enumerate(zip(utc, local))]
    p = tmp_path / "so2.csv"
    _ref_rows(p, rows)
    pol, meta = mwind.read_reference(str(p), None, None, None)
    wind = pd.DataFrame({"hour_utc": utc, "ws": 3.0, "wd": 90.0, "calm": False, "variable": False})
    j = mwind.join(pol, wind)
    assert j["hour_utc"].is_unique
    assert len(j) == len(utc)
    # 2024-03-10 08:00 UTC is 03:00 CDT, right after the skipped local hour
    i = utc.get_loc(pd.Timestamp("2024-03-10 08:00", tz="UTC"))
    assert j.set_index("hour_utc").loc[pd.Timestamp("2024-03-10 08:00", tz="UTC"), "value"] == i
    assert meta["site_id"] == "22-033-0009" and meta["lat"] == pytest.approx(30.46)


def test_reader_multiple_monitors_stops(tmp_path):
    p = tmp_path / "two.csv"
    _ref_rows(p, [{"sample_start_utc": "2024-01-01T00:00:00Z", "value": "1", "poc": "1"},
                  {"sample_start_utc": "2024-01-01T00:00:00Z", "value": "2", "poc": "2"}])
    with pytest.raises(mwind.Stop) as e:
        mwind.read_reference(str(p), None, None, None)
    assert e.value.code == 2
    assert "22-033-0009/1/42401" in str(e.value) and "22-033-0009/2/42401" in str(e.value)
    pol, meta = mwind.read_reference(str(p), None, "2", None)
    assert pol["value"].tolist() == [2.0]


def test_asos_auto_refuses_far_station(tmp_path, monkeypatch, capsys):
    p = tmp_path / "so2.csv"
    _ref_rows(p, [{"sample_start_utc": "2024-01-01T00:00:00Z", "value": "1"}])
    monkeypatch.setattr(mwind, "nearest_asos", lambda lat, lon, network="LA_ASOS": [
        {"id": "KXYZ", "name": "Far Field", "lat": 30.74, "lon": -91.18, "km": 31.1}])
    monkeypatch.setattr(mwind, "fetch_asos", lambda *a, **k: pytest.fail("must not fetch"))
    rc = mwind.main(["join", "--pollutant", str(p), "--asos-auto", "--out", str(tmp_path / "j.csv")])
    assert rc == 4
    assert "31" in capsys.readouterr().err


def test_aqs_wind_resultant_preferred(tmp_path):
    p = tmp_path / "wind.csv"
    t = "2024-01-01T00:00:00Z"
    _ref_rows(p, [
        {"sample_start_utc": t, "parameter_code": "61101", "value": "10", "unit": "Knots"},
        {"sample_start_utc": t, "parameter_code": "61102", "value": "270", "unit": "Degrees Compass"},
        {"sample_start_utc": t, "parameter_code": "61103", "value": "4", "unit": "Knots"},
        {"sample_start_utc": t, "parameter_code": "61104", "value": "90", "unit": "Degrees Compass"},
    ])
    w = mwind.read_aqs_wind(str(p), None, None)
    assert len(w) == 1
    assert w["wd"].iloc[0] == pytest.approx(90.0)
    assert w["ws"].iloc[0] == pytest.approx(4 * 0.514444, rel=1e-4)
    assert not w["calm"].iloc[0] and not w["variable"].iloc[0]


@pytest.mark.net
def test_fetch_asos_live_kmsy():
    obs = mwind.fetch_asos("MSY", pd.Timestamp("2024-01-01 00:00", tz="UTC"),
                           pd.Timestamp("2024-01-01 06:00", tz="UTC"))
    h = core.hourly_from_obs(obs)
    assert len(h) >= 6


# --- Task 3: roses, polar frequency, CPF, permutation -----------------------------------------

def _joined(wd, value, ws=3.0, calm=None, variable=None, start="2024-01-01"):
    n = len(wd)
    return pd.DataFrame({
        "hour_utc": pd.date_range(start, periods=n, freq="h", tz="UTC"),
        "value": np.asarray(value, dtype=float),
        "ws": np.broadcast_to(np.asarray(ws, dtype=float), (n,)).copy(),
        "wd": np.asarray(wd, dtype=float),
        "calm": np.zeros(n, bool) if calm is None else np.asarray(calm, bool),
        "variable": np.zeros(n, bool) if variable is None else np.asarray(variable, bool),
    })


def _four_sectors():
    rng = np.random.default_rng(1)
    wd = np.repeat([0.0, 90.0, 180.0, 270.0], 100)
    val = rng.uniform(0, 50, 400)
    val[100:140] = rng.uniform(100, 200, 40)   # top 10 % all at 90 degrees
    return wd, val


def test_cpf_counts():
    wd, val = _four_sectors()
    table, thr = core.cpf(_joined(wd, val), pct=90, width=30, min_n=30)
    t = table.set_index("center_deg")
    assert thr == pytest.approx(np.percentile(val, 90))
    assert t.loc[90, "n"] == 100 and t.loc[90, "m"] == 40
    assert t.loc[90, "cpf"] == pytest.approx(0.4)
    assert t.loc[[0, 180, 270], "cpf"].tolist() == [0.0, 0.0, 0.0]
    assert t.loc[60, "n"] == 0 and not t.loc[60, "eligible"]
    assert len(table) == 12
    assert core.cpf_peak(table) == 90


def test_cpf_excludes_calm_variable():
    wd, val = _four_sectors()
    calm = np.zeros(400, bool)
    var = np.zeros(400, bool)
    calm[100:110] = True    # ten high-value hours at 90 degrees are calm
    var[0:5] = True         # five north hours are variable
    table, thr = core.cpf(_joined(wd, val, calm=calm, variable=var), pct=90)
    t = table.set_index("center_deg")
    assert t.loc[90, "n"] == 90
    assert t.loc[0, "n"] == 95
    # threshold over the 390 non-calm hours (variable hours included)
    assert thr == pytest.approx(np.percentile(val[~calm], 90))


def test_cpf_peak_skips_thin_sector():
    wd, val = _four_sectors()
    wd = np.concatenate([wd, np.full(5, 300.0)])
    val = np.concatenate([val, np.full(5, 1000.0)])   # 5 hours, all high: CPF 1 but n < 30
    table, _ = core.cpf(_joined(wd, val))
    assert table.set_index("center_deg").loc[300, "cpf"] == 1.0
    assert core.cpf_peak(table) == 90


def test_cpf_all_sectors_thin_exits_3(tmp_path, capsys):
    rng = np.random.default_rng(2)
    j = _joined(rng.uniform(0, 360, 50), rng.uniform(0, 10, 50))
    p = tmp_path / "j.csv"
    mwind.write_joined(j, {"monitor": {"lat": 30.0, "lon": -90.0}}, str(p))
    rc = mwind.main(["cpf", "--joined", str(p), "--out", str(tmp_path / "out")])
    assert rc == 3
    assert "n < 30" in capsys.readouterr().err


def _year(signal: bool, seed=7):
    rng = np.random.default_rng(seed)
    n = 8760
    wd = rng.uniform(0, 360, n)
    val = rng.gamma(2.0, 5.0, n)
    if signal:
        val = val + np.where((wd >= 75) & (wd < 105), 25.0, 0.0)
    return _joined(wd, val)


def test_permutation_signal_vs_noise():
    assert core.cpf_permutation(_year(True), n_perm=199) <= 0.01
    assert core.cpf_permutation(_year(False), n_perm=199) > 0.05


def test_permutation_keeps_gaps():
    j = _year(True)
    j = j.drop(index=range(1000, 1500)).reset_index(drop=True)   # a 500-hour wind/pollutant gap
    assert core.cpf_permutation(j, n_perm=99) <= 0.02


def test_wind_rose_sums_100():
    rng = np.random.default_rng(3)
    calm = rng.random(500) < 0.1
    j = _joined(rng.uniform(0, 360, 500), rng.uniform(0, 10, 500), ws=rng.uniform(0, 9, 500),
                calm=calm)
    rose = core.wind_rose(j)
    assert rose.to_numpy().sum() == pytest.approx(100.0)
    assert rose.attrs["calm"] == int(calm.sum())
    pr = core.pollution_rose(j, breaks=[0, 2, 5, 10])
    assert pr.to_numpy().sum() == pytest.approx(100.0)


def test_percentile_rose_and_polar_freq():
    wd, val = _four_sectors()
    pr = core.percentile_rose(_joined(wd, val), pcts=(50, 90))
    assert pr.loc[0, 50] == pytest.approx(np.percentile(val[:100], 50))
    pf = core.polar_freq(_joined(wd, val, ws=2.5), ws_int=1.0, wd_width=10, stat="count")
    row = pf[(pf["ws_bin"] == 2.0) & (pf["wd_bin"] == 90)]
    assert row["value"].iloc[0] == 100


def test_cpf_cli_reports_candidate_sector(tmp_path, capsys):
    j = _year(True)
    p = tmp_path / "j.csv"
    mwind.write_joined(j, {"monitor": {"lat": 30.0, "lon": -90.0}}, str(p))
    out = tmp_path / "out"
    rc = mwind.main(["cpf", "--joined", str(p), "--n-perm", "99", "--out", str(out),
                     "--source", "East plant,30.0,-89.9", "--source", "West plant,30.0,-90.1"])
    assert rc == 0
    rep = (out / "cpf-report.md").read_text()
    assert "East plant" in rep and "lies in the peak sector" in rep
    assert "West plant" in rep and "is outside the peak sector" in rep
    assert "30:2383.10" in rep
    s = json.loads((out / "cpf.json").read_text())
    assert s["peak_deg"] == 90
    assert s["n_perm_used"] == 99 and "99 usable circular shifts" in rep


def test_roses_cli_and_camra_block(tmp_path, monkeypatch):
    utc = pd.date_range("2024-01-01", periods=800, freq="h", tz="UTC")
    rng = np.random.default_rng(4)
    plain = tmp_path / "sensor.csv"
    pd.DataFrame({"t": utc.tz_convert("Etc/GMT+6").tz_localize(None),
                  "pm": rng.uniform(0, 30, 800)}).to_csv(plain, index=False)
    wind = pd.DataFrame({"hour_utc": utc, "ws": rng.uniform(0, 8, 800),
                         "wd": rng.uniform(0, 360, 800), "n_obs": 1, "calm": False,
                         "variable": False})
    monkeypatch.setattr(mwind, "asos_station", lambda s, n="LA_ASOS": {
        "id": "MSY", "name": "New Orleans", "lat": 30.0, "lon": -90.05})
    monkeypatch.setattr(mwind, "fetch_asos", lambda *a, **k: None)
    monkeypatch.setattr(core, "hourly_from_obs", lambda obs: wind)
    j = tmp_path / "j.csv"
    rc = mwind.main(["join", "--plain", str(plain), "--time-col", "t", "--value-col", "pm",
                     "--tz", "Etc/GMT+6", "--lat", "30.0", "--lon", "-90.0", "--low-cost",
                     "--asos", "MSY", "--out", str(j)])
    assert rc == 0
    out = tmp_path / "r"
    assert mwind.main(["roses", "--joined", str(j), "--out", str(out)]) == 0
    rep = (out / "roses-report.md").read_text()
    assert rep.splitlines()[2].startswith("Tier:")
    assert "30:2383.1 et seq." in rep
    for f in ("wind-rose.csv", "wind-rose.png", "pollution-rose.png", "percentile-rose.csv"):
        assert (out / f).exists()


# --- Task 4: per-sample sectors and cpf --series -----------------------------------------------

def _wind_hours(start, wds, calm=None):
    n = len(wds)
    return pd.DataFrame({
        "hour_utc": pd.date_range(start, periods=n, freq="h", tz="UTC"),
        "ws": 3.0, "wd": np.asarray(wds, float),
        "calm": np.zeros(n, bool) if calm is None else np.asarray(calm, bool),
        "variable": False})


def _samples(start, hours):
    s = pd.Timestamp(start, tz="UTC")
    return pd.DataFrame({"start_utc": [s], "end_utc": [s + pd.Timedelta(hours=hours)]})


def test_sample_sectors_dominant():
    w = _wind_hours("2024-01-01 06:00", [90.0] * 14 + [270.0] * 10)
    r = core.sample_sectors(w, _samples("2024-01-01 06:00", 24)).iloc[0]
    assert r["dominant"] == "90"
    assert r["frac_90"] == pytest.approx(14 / 24, abs=1e-3)
    assert r["n_hours"] == 24 and r["valid_hours"] == 24


def test_sample_sectors_mixed():
    w = _wind_hours("2024-01-01 06:00", [90.0] * 12 + [270.0] * 12)
    assert core.sample_sectors(w, _samples("2024-01-01 06:00", 24)).iloc[0]["dominant"] == "mixed"


def test_sample_sectors_low_cover():
    calm = [False] * 15 + [True] * 9
    w = _wind_hours("2024-01-01 06:00", [90.0] * 24, calm=calm)
    r = core.sample_sectors(w, _samples("2024-01-01 06:00", 24)).iloc[0]
    assert r["valid_hours"] == 15 and r["calm_hours"] == 9
    assert r["dominant"] == "mixed"


def test_two_week_period():
    w = _wind_hours("2024-03-01", [180.0] * 200 + [0.0] * 136 + [90.0] * 48)  # 48 h after the period
    r = core.sample_sectors(w, _samples("2024-03-01", 336)).iloc[0]
    assert r["n_hours"] == 336 and r["valid_hours"] == 336
    assert r["dominant"] == "180"
    assert r["frac_90"] == 0


def test_cpf_series_cli(tmp_path, monkeypatch):
    rng = np.random.default_rng(5)
    days = pd.date_range("2023-01-01", periods=600, freq="D")
    dom = rng.choice([0.0, 90.0, 180.0, 270.0], 600)
    val = rng.gamma(2, 1, 600) + np.where(dom == 90.0, 4.0, 0.0)
    series = tmp_path / "contributions.csv"
    pd.DataFrame({"Date": days.strftime("%Y-%m-%d"), "Factor 1": val}).to_csv(series, index=False)
    hours = pd.date_range("2023-01-01 06:00", periods=600 * 24, freq="h", tz="UTC")
    wind = pd.DataFrame({"hour_utc": hours, "ws": 3.0, "wd": np.repeat(dom, 24),
                         "calm": False, "variable": False})
    wf = tmp_path / "wind.csv"
    mwind.write_joined(wind.assign(value=np.nan), {"monitor": {"lat": 30.0, "lon": -90.0}}, str(wf))
    out = tmp_path / "o"
    rc = mwind.main(["cpf", "--series", str(series), "--time-col", "Date", "--value-col",
                     "Factor 1", "--tz", "Etc/GMT+6", "--duration", "24h", "--wind-hourly", str(wf),
                     "--n-perm", "99", "--out", str(out)])
    assert rc == 0
    rep = (out / "cpf-report.md").read_text()
    assert "EXPERIMENTAL" in rep and "contributions.csv" in rep
    assert json.loads((out / "cpf.json").read_text())["peak_deg"] == 90


def test_sectors_cli_reference_rows(tmp_path):
    p = tmp_path / "pm.csv"
    _ref_rows(p, [{"sample_start_local": "2024-01-01", "sample_start_utc": "",
                   "duration": "24 HOUR", "value": "9.1", "parameter_code": "88101"},
                  {"sample_start_local": "2024-01-02", "sample_start_utc": "",
                   "duration": "24 HOUR", "value": "4.0", "parameter_code": "88101"}])
    wind = _wind_hours("2024-01-01 06:00", [90.0] * 24 + [12.0] * 6 + [200.0] * 18)
    wf = tmp_path / "w.csv"
    mwind.write_joined(wind.assign(value=np.nan), {"monitor": {}}, str(wf))
    out = tmp_path / "o"
    assert mwind.main(["sectors", "--samples", str(p), "--reference", "--tz", "Etc/GMT+6",
                       "--wind-hourly", str(wf), "--out", str(out)]) == 0
    got = pd.read_csv(out / "sectors.csv")
    assert got["dominant"].astype(str).tolist() == ["90", "210"]
    assert got["start_utc"].tolist() == ["2024-01-01T06:00:00Z", "2024-01-02T06:00:00Z"]
    assert "EXPERIMENTAL" in (out / "sectors-report.md").read_text()


def test_sectors_low_cost_adds_camra_block(tmp_path):
    p = tmp_path / "pm.csv"
    _ref_rows(p, [{"sample_start_local": "2024-01-01", "sample_start_utc": "",
                   "duration": "24 HOUR", "value": "9.1", "parameter_code": "88101"}])
    wf = tmp_path / "w.csv"
    mwind.write_joined(_wind_hours("2024-01-01 06:00", [90.0] * 24).assign(value=np.nan),
                       {"monitor": {}}, str(wf))
    out = tmp_path / "o"
    assert mwind.main(["sectors", "--samples", str(p), "--reference", "--tz", "Etc/GMT+6",
                       "--wind-hourly", str(wf), "--low-cost", "--out", str(out)]) == 0
    assert "(CAMRA)" in (out / "sectors-report.md").read_text()


def test_cpf_series_low_cost_adds_camra_block(tmp_path):
    rng = np.random.default_rng(5)
    days = pd.date_range("2023-01-01", periods=300, freq="D")
    dom = rng.choice([0.0, 90.0, 180.0, 270.0], 300)
    series = tmp_path / "s.csv"
    pd.DataFrame({"Date": days.strftime("%Y-%m-%d"), "v": rng.gamma(2, 1, 300)}).to_csv(series, index=False)
    hours = pd.date_range("2023-01-01 06:00", periods=300 * 24, freq="h", tz="UTC")
    wind = pd.DataFrame({"hour_utc": hours, "ws": 3.0, "wd": np.repeat(dom, 24),
                         "calm": False, "variable": False})
    wf = tmp_path / "wind.csv"
    mwind.write_joined(wind.assign(value=np.nan), {"monitor": {"lat": 30.0, "lon": -90.0}}, str(wf))
    out = tmp_path / "o"
    assert mwind.main(["cpf", "--series", str(series), "--time-col", "Date", "--value-col", "v",
                       "--tz", "Etc/GMT+6", "--duration", "24h", "--wind-hourly", str(wf),
                       "--n-perm", "19", "--low-cost", "--out", str(out)]) == 0
    assert "(CAMRA)" in (out / "cpf-report.md").read_text()


def test_cpf_joined_low_cost_without_monitor_meta(tmp_path):
    p = tmp_path / "j.csv"
    mwind.write_joined(_polar_data(3000), {"monitor": None}, str(p))
    out = tmp_path / "o"
    assert mwind.main(["cpf", "--joined", str(p), "--n-perm", "19", "--low-cost",
                       "--out", str(out)]) == 0
    assert "(CAMRA)" in (out / "cpf-report.md").read_text()


# --- Task 5: smoothed polar surface -------------------------------------------------------------

def _polar_data(n=6000, seed=6):
    rng = np.random.default_rng(seed)
    wd = rng.uniform(0, 360, n)
    ws = rng.uniform(0.6, 8, n)
    ang = (wd - 90 + 180) % 360 - 180
    val = 5 + rng.gamma(2, 1, n) + 30 * np.exp(-((ws - 4) ** 2) / 2 - ang ** 2 / (2 * 15 ** 2))
    return _joined(wd, val, ws=ws)


def test_polar_surface_peak_direction():
    s = core.polar_surface(_polar_data(), stat="mean")
    z = s["z"]
    i = np.nanargmax(z)
    u, v = s["grid_u"].ravel()[i], s["grid_v"].ravel()[i]
    d = np.rad2deg(np.arctan2(u, v)) % 360
    assert abs(d - 90) <= 10
    assert 2.5 <= np.hypot(u, v) <= 5.5
    assert np.isnan(z).any()            # cells far from any bin are left empty
    assert s["lam"] > 0


def test_polar_cpf_range():
    s = core.polar_surface(_polar_data(), stat="cpf", pct=90)
    z = s["z"][~np.isnan(s["z"])]
    assert z.min() >= 0 and z.max() <= 1
    i = np.nanargmax(s["z"])
    d = np.rad2deg(np.arctan2(s["grid_u"].ravel()[i], s["grid_v"].ravel()[i])) % 360
    assert abs(d - 90) <= 15


def test_polar_bins_follow_openair_rounding():
    # 10-degree data: openair puts 0 and 10 in the first (10-degree) bin and 360 in the last
    j = _joined(np.array([0.0, 10.0, 20.0, 360.0] * 50), np.arange(200.0), ws=2.0)
    b = core.polar_bins(j, stat="count")
    got = b.groupby("wd")["n"].sum()
    assert got.loc[10] == 100 and got.loc[20] == 50 and got.loc[360] == 50
    assert core.polar_wd_width(j["wd"]) == 10
    assert core.polar_wd_width(np.array([0.0, 12.0])) == 5


def test_tps_gcv_matches_brute_force():
    from scipy.interpolate import RBFInterpolator
    rng = np.random.default_rng(8)
    xy = rng.uniform(-5, 5, (40, 2))
    y = np.sin(xy[:, 0]) + 0.3 * rng.normal(size=40)
    w = rng.choice([0.25, 0.5, 1.0], 40)
    for lam in (0.05, 2.0):
        H = np.column_stack([
            RBFInterpolator(xy, np.eye(40)[i], kernel="thin_plate_spline", degree=1,
                            smoothing=lam / w)(xy) for i in range(40)])
        fit = H @ y
        want = 40 * np.sum(w * (y - fit) ** 2) / (40 - np.trace(H)) ** 2
        got = core._tps_gcv(xy, y, w, np.array([lam]))[0]
        assert got == pytest.approx(want, rel=1e-6)


def test_polar_cli(tmp_path):
    p = tmp_path / "j.csv"
    mwind.write_joined(_polar_data(3000), {"monitor": {"lat": 30.0, "lon": -90.0}}, str(p))
    out = tmp_path / "o"
    rc = mwind.main(["polar", "--joined", str(p), "--stat", "cpf", "--out", str(out),
                     "--source", "East plant,30.0,-89.95"])
    assert rc == 0
    for f in ("polar-cpf.png", "polar-cpf-grid.csv", "polar-report.md"):
        assert (out / f).exists()
    rep = (out / "polar-report.md").read_text()
    assert rep.splitlines()[2] == mwind.tier("polar")[0] and "East plant" in rep


# --- Task 6: openair's own conventions (rule="openair") -----------------------------------------

def _raw(rows, cols=("ws", "wd", "value")):
    """Hourly rows as openair sees them: calm and variable come from ws and wd alone."""
    df = pd.DataFrame(rows, columns=list(cols), dtype=float)
    df["calm"] = False
    df["variable"] = False
    return df


def test_sector_of_openair_half_rounds_down():
    got = core.sector_of(np.array([15.0, 15.0001, 45.0, 345.0, 345.1, 0.0, 360.0, np.nan]),
                         30, rule="openair")
    assert got[:7].tolist() == [0, 30, 30, 330, 0, 0, 0]
    assert np.isnan(got[7])
    # the centred rule puts the exact halves in the upper sector
    assert core.sector_of(np.array([15.0, 345.0]), 30).tolist() == [30, 0]


def test_r_pretty_matches_r():
    assert np.allclose(core.r_pretty(0, 1, 6), [0, .2, .4, .6, .8, 1])
    assert np.allclose(core.r_pretty(1, 97, 6), [0, 20, 40, 60, 80, 100])
    assert np.allclose(core.r_pretty(3, 1234, 6), np.arange(0, 1401, 200))
    assert np.allclose(core.r_pretty(0.5, 0.52, 6), [0.5, 0.505, 0.51, 0.515, 0.52])
    assert np.allclose(core.r_pretty(5, 5, 6), [2, 4, 6])
    assert np.allclose(core.r_pretty(0, 90, 6), [0, 20, 40, 60, 80, 100])


def test_wind_rose_openair_denominator_and_bands():
    df = _raw([(0, 90, 1), (0, np.nan, 1), (np.nan, 90, 1), (1.5, np.nan, 1),
               (2.0, 15, 1), (2.5, 45, 1), (7.0, 100, 1), (3.0, 344, 1)])
    tab = core.wind_rose(df, 30, rule="openair")
    assert tab.shape == (12, 4)          # (0,2] (2,4] (4,6] (6,7]: the max is appended
    p = 100 / 7                          # 7 rows have a speed; calm and no-direction rows count
    assert tab.loc[0].iloc[0] == pytest.approx(p)     # 2.0 m/s at 15 deg: north, (0,2]
    assert tab.loc[30].iloc[1] == pytest.approx(p)
    assert tab.loc[90].iloc[3] == pytest.approx(p)
    assert tab.loc[330].iloc[1] == pytest.approx(p)
    assert tab.to_numpy().sum() == pytest.approx(4 * p)
    assert tab.attrs["hours"] == 7 and tab.attrs["calm"] == 2
    assert tab.attrs["sector_n"][0] == 1 and tab.attrs["sector_n"][90] == 1


def test_pollution_rose_openair_edges_and_missing():
    df = _raw([(0, 90, 50), (np.nan, 90, 999), (2, 15, 0), (2, 45, 10), (2, 100, 25),
               (2, 200, np.nan), (2, np.nan, 5)])
    tab = core.pollution_rose(df, 30, breaks=[0, 10, 20], rule="openair")
    assert tab.shape == (12, 3)          # (0,10] (10,20] (20,25]: max of rows with a speed
    p = 100 / 6
    assert tab.loc[30].iloc[0] == pytest.approx(p)
    assert tab.loc[90].iloc[2] == pytest.approx(p)
    assert tab.loc[0].sum() == 0         # a value equal to the lowest break falls in no band
    assert tab.to_numpy().sum() == pytest.approx(2 * p)
    assert tab.attrs["sector_n"][0] == 1 and tab.attrs["sector_n"][210] == 1


def test_pollution_rose_openair_default_breaks():
    df = _raw([(1.0, 90, v) for v in range(101)])
    tab = core.pollution_rose(df, 30, rule="openair")
    assert np.allclose(tab.attrs["breaks"], [0, 20, 40, 60, 80, 100])


def test_percentile_rose_openair_rows():
    df = _raw([(0, 0, 1000), (0, 90, 4), (np.nan, 90, 8), (3, 90, np.nan), (3, 85, 2),
               (3, 95, 6), (3, np.nan, 7), (3, 0, 3)])
    tab = core.percentile_rose(df, 10, rule="openair")
    assert len(tab) == 36
    assert tab.loc[90, 25] == pytest.approx(5)     # 4, 8, 6: type-7 quantile
    assert tab.loc[90, 50] == pytest.approx(6)
    assert tab.loc[90, 95] == pytest.approx(7.8)
    assert tab.loc[90, "mean"] == pytest.approx(6)
    assert tab.loc[80, 50] == 2                    # 85 rounds down to 80
    assert tab.loc[0, 50] == 3 and tab.loc[0, "n"] == 1   # ws 0 with wd 0 is dropped


def test_percentile_rose_ignores_missing_values():
    df = _joined([90.0] * 4, [1.0, 2.0, np.nan, 3.0])
    tab = core.percentile_rose(df, 30)
    assert tab.loc[90, 50] == 2


def test_polar_freq_openair_bins():
    df = _raw([(0, 90, 10), (1.0, 85, 20), (1.2, 95, 30), (0.5, 90, np.nan), (2.0, 355, 40),
               (2.0, 356, 50), (np.nan, 90, 5), (3, np.nan, 5)])
    cnt = core.polar_freq(df, 1.0, 10, stat="count", rule="openair").set_index(["ws_bin", "wd_bin"])
    assert cnt["value"].to_dict() == {(1, 80): 1, (1, 90): 2, (2, 0): 1, (2, 90): 1, (2, 350): 1}
    mean = core.polar_freq(df, 1.0, 10, stat="mean", rule="openair").set_index(["ws_bin", "wd_bin"])
    assert mean["value"].to_dict() == {(1, 80): 20, (1, 90): 10, (2, 0): 50, (2, 90): 30,
                                       (2, 350): 40}


# --- Task 6: scoring against the oracle --------------------------------------------------------

def test_rel_ok_rule():
    import mwind_validate as val
    assert val.rel_ok(np.array([100.0, 0.0, np.nan]), np.array([100.00005, 5e-7, np.nan])).all()
    assert not val.rel_ok(np.array([0.0]), np.array([2e-6])).any()
    assert not val.rel_ok(np.array([np.nan]), np.array([1.0])).any()


def test_oa_rose_cells_differences_and_maps_north():
    import mwind_validate as val
    tab = val.oa_rose_cells({"wd": [30, 360], "freqs": [3, 1], "Interval1": [1.0, 0.5],
                             "Interval2": [3.0, 0.5]})
    assert tab.loc[0].tolist() == [0.5, 0.0] and tab.loc[30].tolist() == [1.0, 2.0]
    assert tab.attrs["freqs"] == {0.0: 1, 30.0: 3}


def test_oa_percentile_table_recovers_centres():
    import mwind_validate as val
    # openair draws each sector value at c-5 and c+5 (clamped to 0..360), ids 2k-1 and 2k, and
    # adds a copy of the 360 sector at 0
    fr = {"wd": [0, 5, 5, 15, 355, 360, 0, 5, 5, 15, 355, 360],
          "nox": [7, 7, 3, 3, 7, 7, 8, 8, 4, 4, 8, 8],
          "percentile": [50] * 6 + [999] * 6, "id": [1, 2, 3, 4, 5, 6] * 2}
    tab = val.oa_percentile_table(fr, "nox")
    assert tab.loc[10, 50] == 3 and tab.loc[0, 50] == 7
    assert tab.loc[10, "mean"] == 4 and tab.loc[0, "mean"] == 8
    assert len(tab) == 2


def test_score_surface_matches_by_grid_index():
    import mwind_validate as val
    upper = 10.0
    g = np.linspace(-upper, upper, core.POLAR_FINE)
    gu, gv = np.meshgrid(g, g, indexing="ij")
    z = np.exp(-((gu - 3) ** 2 + (gv - 3) ** 2) / 8)       # peak towards 45 degrees
    py = {"grid_u": gu, "grid_v": gv, "z": z.copy(), "upper": upper}
    keep = gu ** 2 + gv ** 2 <= upper ** 2
    oa = {"u": gu[keep].tolist(), "v": gv[keep].tolist(), "z": z[keep].tolist()}
    s = val.score_surface(oa, py)
    assert s["r"] == pytest.approx(1.0) and s["peak_diff_deg"] < 1e-9 and s["ok"]
    py["z"][gu > 0] = np.nan                                 # blank half of the cells
    s = val.score_surface(oa, py)
    assert s["blank_frac"] > 0.05 and not s["ok"]


def test_peak_difference_wraps():
    import mwind_validate as val
    assert val.angle_diff(355.0, 5.0) == pytest.approx(10.0)


@pytest.mark.oracle
def test_validate_openair_counts_pass(tmp_path):
    import glob
    import json
    import os
    import shutil

    import mwind
    if not shutil.which("Rscript") or not glob.glob(os.path.join(mwind.R_CACHE, "openair-*")):
        pytest.skip("needs Rscript and the openair cache library (validate openair --install)")
    out = tmp_path / "a.json"
    mwind.main(["validate", "openair", "--out", str(out)])
    res = json.loads(out.read_text())
    assert res["data"] == "mydata"
    counts = [x for x in res["items"] if x["kind"] == "count"]
    assert len(counts) == 13 and all(x["ok"] for x in counts), [x for x in counts if not x["ok"]]


# --- Task 7: test B scoring --------------------------------------------------------------------

def test_score_site_signal_from_source_bearing():
    import mwind_validate as val
    df = _year(True)                                       # high values from 75-105 degrees
    r = val.score_site(df, 30.0, -90.0, 30.0, -89.95, n_perm=199)
    assert r["peak_deg"] == 90 and r["relation"] == "lies in the peak sector"
    assert r["p"] < 0.05 and r["pass"]
    r = val.score_site(df, 30.0, -90.0, 30.0, -90.05, n_perm=199)   # source due west
    assert r["relation"] == "is outside the peak sector" and not r["pass"]


def test_inclusion_reasons():
    import mwind_validate as val
    assert val.inclusion(5.0, 0.8, 0.0) == []
    assert val.inclusion(5.0, 0.8, 9.9) == []
    assert len(val.inclusion(0.3, 0.9, 0.0)) == 1
    assert len(val.inclusion(21.0, 0.9, 0.0)) == 1
    assert len(val.inclusion(5.0, 0.74, None)) == 2
    assert "10 km" in val.inclusion(5.0, 0.9, 12.0)[0]


def test_overall_rule():
    import mwind_validate as val
    assert val.overall([True, True, True]) == "PASS"
    assert val.overall([True, True, True, True, False]) == "PASS"
    assert val.overall([True, True, False]) == "FAIL"
    assert val.overall([True, True]) == "INCOMPLETE"


def _testb_files(d, site, lat, lon, seed=3):
    rng = np.random.default_rng(seed)
    hrs = pd.date_range("2023-01-01", "2024-12-31 23:00", freq="h", tz="UTC")
    wd = rng.uniform(0, 360, len(hrs))
    so2 = rng.gamma(2.0, 2.0, len(hrs)) + np.where((wd >= 75) & (wd < 105), 15.0, 0.0)
    base = {"site_id": site, "latitude": str(lat), "longitude": str(lon)}
    ts = [t.strftime("%Y-%m-%dT%H:%M:%SZ") for t in hrs]
    (d / "testB").mkdir(parents=True, exist_ok=True)
    _ref_rows(d / "testB" / f"{site}_so2.csv",
              [dict(base, sample_start_utc=t, value=f"{v:.2f}") for t, v in zip(ts, so2)])
    rows = []
    for t, w in zip(ts, wd):
        rows.append(dict(base, sample_start_utc=t, parameter_code="61103", value="5", unit="Knots"))
        rows.append(dict(base, sample_start_utc=t, parameter_code="61104", value=f"{w:.1f}",
                         unit="Degrees Compass"))
    _ref_rows(d / "testB" / f"{site}_wind.csv", rows)


def test_validate_sources_incomplete_with_one_site(tmp_path, capsys):
    _testb_files(tmp_path, "22-087-0004", 30.0, -90.0)
    sites = {"sites": [
        {"site_id": "22-087-0004", "poc": "1", "facility": "East plant", "document": "x p. 1",
         "fac_lat": 30.0, "fac_lon": -89.95, "coord_source": "test"},
        {"site_id": "22-087-0007", "poc": "1", "facility": "No data", "document": "x p. 1",
         "fac_lat": 30.0, "fac_lon": -89.95, "coord_source": "test"}],
        "unscored": [{"site_id": "22-019-0008", "reason": "two named sources"}]}
    sp = tmp_path / "testB-sites.json"
    sp.write_text(json.dumps(sites))
    out = tmp_path / "res"
    rc = mwind.main(["validate", "sources", "--data-dir", str(tmp_path), "--sites", str(sp),
                     "--n-perm", "99", "--out", str(out)])
    assert rc == 5
    res = json.loads((out / "test-B-result.json").read_text())
    assert res["overall"] == "INCOMPLETE"
    s = {x["site_id"]: x for x in res["sites"]}
    assert s["22-087-0004"]["scored"] and s["22-087-0004"]["pass"]
    assert not s["22-087-0007"]["scored"] and "no SO2 rows" in s["22-087-0007"]["excluded"][0]
    assert res["unscored"][0]["site_id"] == "22-019-0008"
    assert (out / "22-087-0004-cpf-rose.png").exists()


def test_validate_sources_header_only_wind_falls_back_to_asos(tmp_path, monkeypatch):
    _testb_files(tmp_path, "22-089-0006", 30.0, -90.0)
    _ref_rows(tmp_path / "testB" / "22-089-0006_wind.csv", [])   # aqs.py found no wind rows
    monkeypatch.setattr(mwind, "nearest_asos", lambda lat, lon, network="LA_ASOS": [
        {"id": "XXX", "name": "Far field", "lat": 30.1, "lon": -90.0, "km": 12.0}])
    sp = tmp_path / "s.json"
    sp.write_text(json.dumps({"sites": [
        {"site_id": "22-089-0006", "poc": None, "facility": "East plant", "document": "x",
         "fac_lat": 30.0, "fac_lon": -89.95, "coord_source": "test"}]}))
    rc = mwind.main(["validate", "sources", "--data-dir", str(tmp_path), "--sites", str(sp),
                     "--n-perm", "99", "--out", str(tmp_path / "r")])
    assert rc == 5
    s = json.loads((tmp_path / "r" / "test-B-result.json").read_text())["sites"][0]
    assert s["wind"]["kind"] == "asos" and any("12.0 km" in x for x in s["excluded"])


def test_tiers_after_recorded_validation():
    # A passed (counts and surface), B INCOMPLETE: roses and cpf stay exploratory, polar follows A
    assert mwind.VALIDATION == {"A_counts": True, "A_surface": True, "B": "incomplete"}
    for cmd in ("roses", "cpf"):
        line, ok = mwind.tier(cmd)
        assert line.startswith("Tier: exploratory") and not ok
    assert mwind.tier("polar")[0].startswith("Tier: published method")
    assert mwind.tier("sectors")[0].startswith("Tier: exploratory")


def test_permutation_calibrated_on_one_in_three_schedule():
    # values independent of wind, sampled 1 day in 3: p < 0.05 should be rare (5% expected);
    # shifts that land values on days without wind give no statistic and must not count
    small, used = 0, []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        t = pd.date_range("2022-01-01 06:00", periods=3 * 365, freq="D", tz="UTC")[::3]
        df = pd.DataFrame({"hour_utc": t, "value": rng.lognormal(size=len(t)), "ws": 1.0,
                           "wd": rng.choice(np.arange(0, 360, 30), len(t)).astype(float),
                           "calm": False, "variable": False})
        info = {}
        p = core.cpf_permutation(df, 90, 30, 30, n_perm=99, step_h=24, info=info)
        small += p < 0.05
        used.append(info["n_used"])
    assert small <= 3
    assert min(used) == 99


def test_read_plain_averages_sub_hourly_rows(tmp_path):
    t = pd.date_range("2024-06-01 00:00", periods=289, freq="10min")   # 48 h + one reading
    p = tmp_path / "s.csv"
    pd.DataFrame({"time": t.strftime("%Y-%m-%d %H:%M"), "pm25": np.arange(289) % 6}).to_csv(p, index=False)
    h = mwind.read_plain(str(p), "time", "Etc/GMT+6", "pm25")
    assert len(h) == 48                         # the lone reading in hour 49 is too few
    assert (h["value"] == 2.5).all()            # mean of 0..5
    assert h["hour_utc"].iloc[0] == pd.Timestamp("2024-06-01 06:00", tz="UTC")
    assert h.attrs["averaged"] == {"interval_min": 10.0, "min_per_hour": 5,
                                   "hours_dropped_incomplete": 1, "rows": 289}


def test_join_plain_dst_ambiguous_time_exits_2(tmp_path, capsys):
    p = tmp_path / "s.csv"
    pd.DataFrame({"time": ["2024-11-03 00:30", "2024-11-03 01:30", "2024-11-03 01:30"],
                  "pm25": [1, 2, 3]}).to_csv(p, index=False)
    rc = mwind.main(["join", "--plain", str(p), "--time-col", "time", "--value-col", "pm25",
                     "--tz", "America/Chicago", "--lat", "30", "--lon", "-90", "--asos", "MSY",
                     "--out", str(tmp_path / "j.csv")])
    assert rc == 2
    assert "Etc/GMT+6" in capsys.readouterr().err


def test_fetch_asos_spaces_uncached_requests(monkeypatch, tmp_path):
    body = b"station,valid,drct,sknt\nMSY,2024-01-01 00:00,180,5\n"
    sleeps = []
    monkeypatch.setattr(mwind, "CACHE", str(tmp_path))
    monkeypatch.setattr(mwind, "IEM_PAUSE_S", 10.0)
    monkeypatch.setattr(mwind, "_last_iem", [0.0])
    monkeypatch.setattr(mwind, "_get", lambda *a, **k: body)
    monkeypatch.setattr(mwind.time, "sleep", sleeps.append)
    t = pd.Timestamp("2024-01-01 00:00", tz="UTC")
    mwind.fetch_asos("MSY", t, t)
    mwind.fetch_asos("CWF", t, t)   # second uncached request waits out the pause
    mwind.fetch_asos("CWF", t, t)   # cached: no request, no wait
    assert len(sleeps) == 1 and 0 < sleeps[0] <= 10.0
