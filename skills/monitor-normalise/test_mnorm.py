"""Run: uv run -q --no-project --with pytest --with numpy --with pandas --with requests \
    --with truststore pytest skills/monitor-normalise"""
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


def test_step_ratio_uses_twelve_months_each_side():
    days = pd.date_range("2014-01-01", "2017-12-31")
    v = np.where(days < "2015-01-01", 99.0, np.where(days < "2016-01-01", 10.0,
                 np.where(days < "2017-01-01", 8.0, 99.0)))
    d = pd.DataFrame({"day": days, "refit": 1, "value": v})
    assert mnorm.step_ratios(d, "2016-01-01") == pytest.approx([0.8])


def test_placebo_dates_are_fixed_and_a_year_from_each_end():
    d = mnorm.placebo_dates()
    assert d == mnorm.placebo_dates() and len(set(d)) == 20
    assert min(d) >= "2014-01-01" and max(d) <= "2017-12-31"


def test_inject_touches_only_the_sector_after_the_date():
    df = pd.DataFrame({"local": pd.to_datetime(["2015-12-31 23:00", "2016-01-01 00:00", "2016-01-01 00:00"]),
                       "wd": [60, 60, 200], "value": [10.0, 10.0, 10.0]})
    assert mnorm.inject(df, 0.5, "2016-01-01", 45, 105)["value"].tolist() == [10, 5, 10]


def test_score_a_needs_every_estimate_near_and_four_covered():
    def rows(miss_cover, far):
        return [{"true": s, "seed": k, "ratio": s + (0.2 if k <= far else 0.01),
                 "lo": s + (0.01 if k <= miss_cover else -0.05), "hi": s + 0.3}
                for s in mnorm.A_SIZES for k in mnorm.A_SEEDS]
    assert all(v["pass"] for v in mnorm.score_a(rows(1, 0)).values())
    assert not any(v["pass"] for v in mnorm.score_a(rows(2, 0)).values())
    assert not any(v["pass"] for v in mnorm.score_a(rows(0, 1)).values())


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
def test_weather_shift_is_removed_and_step_kept(tmp_path, step):
    df = synthetic(step)
    raw = mnorm.coverage(df, "2016-01-01")["raw ratio"]
    daily = mnorm.normalise(df, str(tmp_path), "t", 1, "2015-01-01", "2017-01-01", refits=5)
    r = mnorm.summarise(mnorm.step_ratios(daily, "2016-01-01"))
    assert raw < step - 0.1
    assert abs(r["ratio"] - step) < 0.06
