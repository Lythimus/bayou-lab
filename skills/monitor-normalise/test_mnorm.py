"""Run: uv run -q --no-project --with pytest --with numpy --with pandas --with requests \
    --with truststore pytest skills/monitor-normalise"""
import json
import os
import shutil

import numpy as np
import pandas as pd
import pytest

import mnorm

needs_r = pytest.mark.skipif(not shutil.which("Rscript") or
                             not os.path.isdir(os.path.join(mnorm.R_LIB, "ranger")),
                             reason="R packages not installed")


def test_sector_is_clockwise_and_crosses_north():
    assert mnorm.in_sector([45, 60, 104.9, 105, 0], 45, 105).tolist() == [True, True, True, False, False]
    assert mnorm.in_sector([350, 10, 30, 180], 330, 30).tolist() == [True, True, False, False]


def test_noaa_fields_missing_codes_and_quality_flags(tmp_path):
    f = tmp_path / "s.csv"
    f.write_text("DATE,LATITUDE,LONGITUDE,REPORT_TYPE,WND,TMP,DEW,MA1\n"
                 '2016-01-01T00:53:00,30.5,-91.1,FM-15,"030,5,N,0041,5","+0122,5","+0122,5","10237,5,10209,5"\n'
                 '2016-01-01T01:53:00,30.5,-91.1,FM-15,"999,9,V,0026,5","+9999,9","+0033,5","99999,9,99999,9"\n'
                 '2016-01-01T02:53:00,30.5,-91.1,FM-15,"360,5,N,0100,3","-0010,5","-0050,5",\n'
                 '2016-01-01T05:59:00,30.5,-91.1,SOD  ,"030,5,N,0041,5","+0122,5","+0039,5",\n')
    o, st = mnorm.read_noaa([str(f)])
    assert len(o) == 3 and st == {"lat": 30.5, "lon": -91.1}
    assert o.loc[0, ["ws_ms", "wd_deg", "air_temp", "rh", "pressure"]].tolist() == pytest.approx(
        [4.1, 30, 12.2, 100, 1023.7])
    assert o.loc[1, "variable"] and np.isnan(o.loc[1, "air_temp"]) and np.isnan(o.loc[1, "pressure"])
    assert o.loc[2, "wd_deg"] == 0 and np.isnan(o.loc[2, "ws_ms"])
    assert o.loc[2, "rh"] == pytest.approx(74.2, abs=0.5)


def synthetic(step, seed=3):
    """Two years of hours whose level follows wind and temperature, windier in the second year."""
    rng = np.random.default_rng(seed)
    t = pd.date_range("2015-01-01", "2016-12-31 23:00", freq="h")
    late = t >= "2016-01-01"
    ar = np.zeros(len(t))
    e = rng.normal(size=len(t))
    for i in range(1, len(t)):
        ar[i] = 0.95 * ar[i - 1] + e[i] * 0.31
    ws = np.clip(3 + ar + 0.8 * late, 0.5, None)
    temp = 20 - 9 * np.cos(2 * np.pi * (t.dayofyear - 15) / 365) + rng.normal(size=len(t)) * 2
    wd = rng.uniform(0, 360, len(t))
    v = 30 / ws * np.where(late, step, 1) * np.exp(rng.normal(size=len(t)) * 0.2)
    return pd.DataFrame({"local": t, "value": v, "ws": ws, "wd": wd, "air_temp": temp,
                         "rh": rng.uniform(30, 100, len(t)), "pressure": rng.normal(1015, 5, len(t))})


@needs_r
@pytest.mark.parametrize("step", [1.0, 0.7])
def test_normalise_removes_a_weather_shift_and_keeps_the_step(tmp_path, step):
    df = synthetic(step)
    daily = mnorm.normalise(df, str(tmp_path), "t", 1, "2015-01-01", "2017-01-01", refits=5)
    late = daily["day"] >= "2016-01-01"
    assert mnorm.coverage(df, "2016-01-01")["raw ratio"] < step - 0.1
    assert daily[late]["value"].mean() / daily[~late]["value"].mean() == pytest.approx(step, abs=0.06)


# --- step ---------------------------------------------------------------------------------------

LIM = {"min_km": 20, "max_km": 300, "min_controls": 3,
       "all": {"q05": -0.15, "q95": 0.16, "tier": "exploratory"},
       "sector": {"q05": -0.3, "q95": 0.3, "tier": "exploratory"}}
DATE = pd.Timestamp("2016-01-01")
# About 55, 90, 130 and 190 km north of the target.
CONTROL_LATS = (30.5, 30.8, 31.2, 31.7)


@pytest.fixture(autouse=True)
def limits_file(tmp_path, monkeypatch):
    f = tmp_path / "limits.json"
    f.write_text(json.dumps(LIM))
    monkeypatch.setattr(mnorm, "LIMITS", str(f))


def rows(site, lat, factor=1.0, seed=0, date=DATE, offset=6, param="42602", poc="1", codes=("074", "074"),
         hit=None):
    """Two years of bayou reference rows; hours after the date (in `hit`, if given) times `factor`."""
    utc = pd.date_range(date - pd.DateOffset(months=12), date + pd.DateOffset(months=12), freq="h",
                        inclusive="left") + pd.Timedelta(hours=6)
    local = utc - pd.Timedelta(hours=offset)
    late = utc - pd.Timedelta(hours=6) >= date
    v = 10 * np.exp(0.3 * np.cos(2 * np.pi * local.hour / 24)
                    + np.random.default_rng(seed).normal(0, 0.3, len(utc)))
    v = np.where(late & (True if hit is None else hit), factor * v, v)
    return pd.DataFrame({"site_id": site, "poc": poc, "parameter_code": param, "parameter": "x",
                         "unit": "Parts per billion", "latitude": lat, "longitude": -91.0,
                         "method_code": np.where(late, codes[1], codes[0]),
                         "sample_start_local": local.strftime("%Y-%m-%dT%H:%M"),
                         "sample_start_utc": utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                         "duration": "1 HOUR", "value": v})


def controls(n=4, **k):
    return [rows(f"22-001-{i:04d}", CONTROL_LATS[i], seed=10 + i, **k) for i in range(n)]


def write(path, frames):
    pd.concat(frames).to_csv(path, index=False)
    return str(path)


def run(tmp_path, target, ctl, *extra, date="2016-01-01"):
    """Exit code and the JSON result (None if the run was refused)."""
    data = target if isinstance(target, str) else write(tmp_path / "t.csv", [target])
    code = mnorm.main(["step", "--data", data, "--controls", write(tmp_path / "c.csv", ctl),
                       "--date", date, "--out", str(tmp_path / "out"), *extra])
    f = tmp_path / "out" / "step.json"
    return code, json.loads(f.read_text()) if f.exists() else None


def joined(path, frame, wd):
    """The target as `weather` writes it, with a given wind direction for each hour."""
    d = pd.DataFrame({"hour_utc": pd.to_datetime(frame["sample_start_utc"], utc=True), "value": frame["value"],
                      "ws": 3.0, "wd": wd, "calm": False, "variable": False, "method_code": frame["method_code"]})
    mnorm.mwind.write_joined(d, {"monitor": {
        "site_id": frame["site_id"].iloc[0], "poc": "1", "parameter_code": "42602",
        "unit": "Parts per billion", "lat": 30.0, "lon": -91.0}}, str(path))
    return str(path)


def test_step_reports_ratio_interval_controls_and_raw(tmp_path, capsys):
    code, r = run(tmp_path, rows("22-033-0009", 30.0, 0.7), controls())
    assert code == 0 and r["ratio"] == pytest.approx(0.7, abs=0.03) and r["lo"] < r["ratio"] < r["hi"]
    assert r["lo"] == pytest.approx(r["ratio"] * np.exp(-0.16)) and r["hi"] == pytest.approx(
        r["ratio"] * np.exp(0.15))
    assert [round(c["km"]) for c in r["controls"]] == [56, 89, 133, 189]
    assert r["raw_ratio"] == pytest.approx(0.7, abs=0.03)
    out = capsys.readouterr().out
    assert "UNVALIDATED" not in out and "more change than monitors usually drift" in out
    assert "holds 1 does not show that nothing changed" in out


def test_change_shared_with_the_controls_is_removed(tmp_path):
    _, r = run(tmp_path, rows("22-033-0009", 30.0, 0.7), controls(factor=0.7))
    assert r["ratio"] == pytest.approx(1.0, abs=0.03) and r["raw_ratio"] == pytest.approx(0.7, abs=0.03)


def test_step_refuses_two_controls(tmp_path):
    assert run(tmp_path, rows("22-033-0009", 30.0), controls(2)) == (4, None)


def test_step_refuses_a_method_change(tmp_path, capsys):
    t = rows("22-033-0009", 30.0, codes=("074", "200"))
    assert run(tmp_path, t, controls())[0] == 4
    err = capsys.readouterr().err
    assert "074" in err and "200" in err
    assert run(tmp_path, t.drop(columns="method_code"), controls())[0] == 0
    assert "WARNING: no method codes" in capsys.readouterr().out


def test_controls_drop_self_neighbour_far_and_other_pollutant(tmp_path):
    t = rows("22-033-0009", 30.0)
    bad = [t, rows("22-033-0010", 30.1), rows("22-099-0001", 33.0), rows("22-098-0001", 30.6, param="42401"),
           rows("22-001-0000", CONTROL_LATS[0], poc="2"), rows("22-097-0001", 30.9, codes=("074", "200"))]
    _, r = run(tmp_path, t, controls() + bad)
    assert [c["id"] for c in r["controls"]] == [f"22-001-{i:04d}-1" for i in range(4)]
    why = " | ".join(r["dropped"])
    for part in ("22-033-0009-1: the target", "22-033-0010-1: 11 km", "22-099-0001-1: 334 km",
                 "22-098-0001-1: another pollutant", "22-001-0000-2: another monitor at this site",
                 "22-097-0001-1: method"):
        assert part in why


def test_control_in_another_time_zone_matches_by_utc(tmp_path):
    t = rows("22-033-0009", 30.0)
    wd = np.random.default_rng(5).uniform(0, 360, len(t))
    hit = (wd >= 45) & (wd < 105)
    ctl = controls(3, factor=0.5, offset=8, hit=hit)
    code, r = run(tmp_path, joined(tmp_path / "j.csv", t, wd), ctl, "--sector", "45,105")
    assert code == 0 and [c["ratio"] for c in r["controls"]] == pytest.approx([0.5] * 3, abs=0.04)
    assert r["ratio"] == pytest.approx(2, abs=0.15)


def test_sector_needs_wind(tmp_path):
    assert run(tmp_path, rows("22-033-0009", 30.0), controls(), "--sector", "45,105")[0] == 2


def test_excluded_days_are_left_out_of_target_and_controls(tmp_path):
    spike = pd.Series(pd.date_range("2016-03-01", periods=10, freq="D")).dt.strftime("%Y-%m-%d")
    frames = [rows("22-033-0009", 30.0), *controls(3)]
    for f in frames:
        f.loc[f["sample_start_local"].str[:10].isin(set(spike)), "value"] *= 50
    _, r = run(tmp_path, frames[0], frames[1:], "--exclude", "2016-03-01:2016-03-10")
    assert r["raw_ratio"] == pytest.approx(1, abs=0.03)
    assert [c["ratio"] for c in r["controls"]] == pytest.approx([1] * 3, abs=0.03)


def test_tier_falls_back_to_unvalidated():
    ppb = "Parts per billion"
    failed = {**LIM, "sector": {**LIM["sector"], "tier": "failed"}}
    assert mnorm.step_tier(failed, "42602", ppb, 5.0, None) == "exploratory"
    assert mnorm.step_tier(failed, "42602", ppb, 5.0, (45, 105)) == "failed"
    assert mnorm.step_tier(LIM, "42602", "Parts per million", 20.0, None) == "failed"


def test_shipped_tiers_cover_only_what_was_tested():
    lim = mnorm.load_limits(os.path.join(mnorm.HERE, "step_limits.json"))
    ppb = "Parts per billion"
    for sector in (None, (45, 105)):
        assert mnorm.step_tier(lim, "42602", ppb, 5.0, sector) == "exploratory"
        assert mnorm.step_tier(lim, "42401", ppb, 20.0, sector) == "failed"
        assert mnorm.step_tier(lim, "42602", ppb, 4.9, sector) == "failed"


def test_step_says_remote_monitors_were_not_tested(tmp_path, capsys):
    run(tmp_path, rows("22-033-0009", 30.0), controls())
    out = capsys.readouterr().out
    assert "airport weather station within 25 km" in out and "remote monitors were not tested" in out


@pytest.mark.parametrize("kind", ["SO2", "low NO2"])
def test_untested_series_gets_no_interval(tmp_path, capsys, kind):
    """The limits come from NO2 at 5 ppb or more, and SO2 drifts far more than that."""
    frames = [rows("22-033-0009", 30.0, 0.7, param="42401" if kind == "SO2" else "42602"),
              *controls(param="42401" if kind == "SO2" else "42602")]
    if kind == "low NO2":
        frames[0]["value"] *= 0.3
    code, r = run(tmp_path, frames[0], frames[1:])
    assert code == 0 and r["ratio"] == pytest.approx(0.7, abs=0.03) and r["lo"] is None and r["hi"] is None
    out = capsys.readouterr().out
    assert "UNVALIDATED: the test covered only hourly NO2 averaging 5 ppb or more" in out
    assert "90% interval" not in out and "excludes 1" not in out


def by_year(folder, name, frames):
    """One file per calendar year, as EPA's yearly downloads give them."""
    d = pd.concat(frames)
    return ",".join(write(folder / f"{name}{y}.csv", [g]) for y, g in d.groupby(d["sample_start_utc"].str[:4]))


def test_target_and_controls_split_by_year(tmp_path):
    t, c = rows("22-033-0009", 30.0, 0.7), controls()
    _, whole = run(tmp_path, t, c)
    out = tmp_path / "split"
    assert mnorm.main(["step", "--data", by_year(tmp_path, "t", [t]), "--controls", by_year(tmp_path, "c", c),
                       "--date", "2016-01-01", "--out", str(out)]) == 0
    split = json.loads((out / "step.json").read_text())
    assert split["ratio"] == pytest.approx(whole["ratio"]) and split["controls"] == whole["controls"]


def test_refusal_says_why_controls_were_left_out(tmp_path, capsys):
    assert run(tmp_path, rows("22-033-0009", 30.0), controls(param="42401"))[0] == 4
    err = capsys.readouterr().err
    assert "0 usable control monitors" in err and "22-001-0000-1: another pollutant (42401)" in err


def test_partly_blank_method_codes_warn(tmp_path, capsys):
    assert run(tmp_path, rows("22-033-0009", 30.0, codes=("074", "")), controls())[0] == 0
    assert "WARNING: some hours in --data have no method code" in capsys.readouterr().out
    c = controls()
    c[1]["method_code"] = ""
    assert run(tmp_path, rows("22-033-0009", 30.0), c)[0] == 0
    assert "WARNING: controls with hours lacking a method code: 22-001-0001-1" in capsys.readouterr().out


def test_weather_on_a_joined_file_restores_method_codes(tmp_path, monkeypatch):
    t = rows("22-033-0009", 30.0, codes=("074", "200"))
    src, out = joined(tmp_path / "j.csv", t.drop(columns="method_code").assign(method_code=""), 90.0), tmp_path / "w.csv"
    monkeypatch.setattr(mnorm.mwind, "asos_station", lambda *a: {"id": "BTR", "name": "x", "lat": 30.0, "lon": -91.0})
    hours = pd.to_datetime(t["sample_start_utc"], utc=True)
    monkeypatch.setattr(mnorm, "fetch_met", lambda *a: pd.DataFrame(
        {"hour_utc": hours, "air_temp": 20.0, "rh": 50.0, "pressure": 1013.0}))
    assert mnorm.main(["weather", "--joined", src, "--asos", "BTR", "--pollutant", write(tmp_path / "p.csv", [t]),
                       "--out", str(out)]) == 0
    assert run(tmp_path, str(out), controls(), "--sector", "45,105")[0] == 4




def test_window_touching_2020_warns(tmp_path, capsys):
    d = pd.Timestamp("2019-09-01")
    assert run(tmp_path, rows("22-033-0009", 30.0, date=d), controls(date=d), date="2019-09-01")[0] == 0
    assert "2013-2018" in capsys.readouterr().out


def test_weather_join_keeps_method_codes(tmp_path):
    write(tmp_path / "p.csv", [rows("22-033-0009", 30.5, codes=("074", "200"))])
    hours = pd.date_range("2015-12-31 20:53", periods=12, freq="h")
    (tmp_path / "n.csv").write_text("DATE,LATITUDE,LONGITUDE,REPORT_TYPE,WND,TMP,DEW,MA1\n" + "".join(
        f'{h:%Y-%m-%dT%H:%M:%S},30.5,-91.0,FM-15,"030,5,N,0041,5","+0122,5","+0100,5","10237,5,10209,5"\n'
        for h in hours))
    assert mnorm.main(["weather", "--pollutant", str(tmp_path / "p.csv"), "--noaa", str(tmp_path / "n.csv"),
                       "--out", str(tmp_path / "j.csv")]) == 0
    m, = mnorm.read_monitors(str(tmp_path / "j.csv"), "Etc/GMT+6")
    assert m["id"] == "22-033-0009-1" and m["param"] == "42602"
    assert m["df"]["mc"].tolist() == ["074"] * 10 + ["200"] * 2
