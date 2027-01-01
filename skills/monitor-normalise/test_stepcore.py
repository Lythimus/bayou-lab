"""Run: uv run -q --no-project --with pytest --with numpy --with pandas --with requests \
    --with truststore pytest skills/monitor-normalise"""
import numpy as np
import pandas as pd
import pytest

import stepcore
from stepcore import Refused, adjust, interval, limits, log_change, plume_cut, slots

DATE = pd.Timestamp("2016-01-01")


def cut(r):
    """Two years of hours, mean near 10, with daily and annual cycles; "after" hours times r."""
    t = pd.date_range("2015-01-01", "2016-12-31 23:00", freq="h")
    noise = np.random.default_rng(1).normal(0, 0.5, len(t))
    v = 10 * np.exp(0.4 * np.cos(2 * np.pi * (t.hour - 7) / 24)
                    + 0.3 * np.cos(2 * np.pi * t.dayofyear / 365) + noise - 0.25)
    return pd.DataFrame({"local": t, "value": np.where(t >= DATE, r, 1) * v})


def est(df):
    return log_change(df, DATE, 500)


def after_sum(df):
    return df.loc[df["local"] >= DATE, "value"].sum()


@pytest.mark.parametrize("r", [0.8, 0.7, 0.5])
def test_uniform_cut_is_recovered(r):
    assert np.exp(est(cut(r)) - est(cut(1.0))) == pytest.approx(r, abs=0.01)


def test_uneven_cut_matches_the_ratio_of_totals():
    base, uneven = cut(1.0), cut(1.0)
    hit = (uneven["local"] >= DATE) & (uneven["local"].dt.hour < 6)
    uneven.loc[hit, "value"] *= 0.5
    assert np.exp(est(uneven) - est(base)) == pytest.approx(after_sum(uneven) / after_sum(base), abs=0.01)


def test_interval_subtracts_the_error_limits():
    assert interval(0.0, (-0.1, 0.2)) == pytest.approx((1.0, np.exp(-0.2), np.exp(0.1)))


def test_limits_weight_monitors_equally():
    err = pd.DataFrame({"monitor": ["A"] * 1000 + list("BCDEFGHIJK"),
                        "err": [0.0] * 1000 + [float(i) for i in range(1, 11)]})
    assert limits(err) == (0, 10)


def test_zero_and_negative_hours_fit():
    df = cut(0.7)
    u = np.random.default_rng(2).random(len(df))
    df.loc[u < 0.02, "value"] = 0.0
    df.loc[u > 0.99, "value"] = -0.5
    assert np.exp(est(df)) == pytest.approx(np.exp(est(cut(0.7))), abs=0.03)


@pytest.mark.parametrize("date", ["2016-02-29", "2015-03-17"])
def test_slots_mid_month_and_leap_day(date):
    d = pd.Timestamp(date)
    t = pd.Series(pd.date_range(d - pd.DateOffset(months=14), d + pd.DateOffset(months=14), freq="h"))
    slot, after = slots(t, date)
    inside = (t >= d - pd.DateOffset(months=12)) & (t < d + pd.DateOffset(months=12))
    assert ((slot >= 0) == inside).all()
    for side in (False, True):
        s = slot[(slot >= 0) & (after == side)]
        assert sorted(set(s)) == list(range(12)) and (np.diff(s) >= 0).all()
    assert (after[slot >= 0] == (t >= d)[slot >= 0]).all()


def test_three_missing_months_pass_and_four_refuse():
    df = cut(1.0)
    m = df["local"].dt.to_period("M").astype(str)
    assert np.isfinite(est(df[~m.isin(["2015-02", "2015-07", "2016-10"])]))
    with pytest.raises(Refused):
        est(df[~m.isin(["2015-02", "2015-07", "2016-10", "2016-11"])])


def test_all_zero_side_is_refused():
    df = cut(1.0)
    df.loc[df["local"] >= DATE, "value"] = 0.0
    with pytest.raises(Refused):
        est(df)


def test_adjust_refuses_two_controls():
    assert adjust(-0.3, [-0.1, 0.0, 0.5], 3) == pytest.approx(-0.3)
    with pytest.raises(Refused):
        adjust(-0.3, [-0.1, 0.0], 3)


def test_plume_cut():
    v, med = np.array([10.0, 4.0, 10.0, 10.0]), np.array([6.0, 6.0, 6.0, np.nan])
    assert plume_cut(v, np.array([True, True, False, True]), med).tolist() == [8, 4, 10, 10]


def test_km_matches_one_degree_of_latitude():
    assert stepcore.km(30.0, -90.0, np.array([31.0, 30.0]), np.array([-90.0, -90.0])) == pytest.approx(
        [111.19, 0], abs=0.05)


def test_each_side_needs_enough_hours_in_total():
    df = cut(1.0).iloc[::20]
    assert np.isfinite(log_change(df, DATE, 20, 400))
    with pytest.raises(Refused):
        log_change(df, DATE, 20, 500)


def test_eligible_needs_months_and_one_method_code_in_the_window():
    df = cut(1.0).assign(mc="074")
    assert stepcore.eligible(df, DATE, 500) and not stepcore.eligible(df, DATE, 800)
    df.loc[df["local"] >= "2016-06-01", "mc"] = "200"
    assert not stepcore.eligible(df, DATE, 500)
    assert not stepcore.eligible(df[df["local"] < DATE], DATE, 500)


def test_one_poc_keeps_the_lowest_number():
    assert stepcore.one_poc(["22-1-1-10", "22-1-1-2", "22-1-2-1"]) == ["22-1-1-2", "22-1-2-1"]
