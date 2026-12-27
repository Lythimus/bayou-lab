import math

import numpy as np
import pandas as pd
import pytest

import sno2_ozone as oz


def test_mda8_uses_windows_starting_7_to_23_local():
    h = np.zeros(48)
    h[0:7] = 500            # before 07:00: outside every window
    h[12:20] = 60
    assert oz.mda8(h[:31]) == pytest.approx(60)
    h = np.zeros(48)
    h[24:31] = 80           # 23:00 window reaches 07:00 the next morning
    assert oz.mda8(h[:31]) == pytest.approx(70)


def grid():
    k = np.array([[0, 10, 40.], [10, 0, 30], [40, 30, 0]])
    y = np.array([[50, 60, 80.], [50, np.nan, 80]])
    return k, y


def test_neighbours_leave_self_out_and_skip_missing():
    k, y = grid()
    idw, near, dist = oz.neighbours(y, k, np.array([True] * 3), 1)
    assert idw[0, 0] == pytest.approx((60 / 10 + 80 / 40) / (1 / 10 + 1 / 40))
    assert (near[0, 0], dist[0, 0]) == (60, 10)
    assert (near[1, 0], dist[1, 0]) == (80, 40)      # the nearest site is silent that day


def test_held_out_sites_never_reach_any_input():
    k, y = grid()
    train = np.array([True, False, True])
    a = oz.neighbours(y, k, train, 2)
    y2 = y.copy()
    y2[:, 1] = 999
    b = oz.neighbours(y2, k, train, 2)
    for u, v in zip(a, b):
        np.testing.assert_array_equal(u, v)
    np.testing.assert_array_equal(oz.krige(y, k, train, 100, .1)[:, 1],
                                  oz.krige(y2, k, train, 100, .1)[:, 1])


def test_day_without_other_monitors_is_blank():
    k, y = grid()
    y[1] = [50, np.nan, np.nan]
    idw, near, dist = oz.neighbours(y, k, np.array([True] * 3), 2)
    assert all(math.isnan(a[1, 0]) for a in (idw, near, dist))


def test_krige_constant_field_and_weighting():
    k, _ = grid()
    train = np.array([True, False, True])
    flat = oz.krige(np.full((1, 3), 40.), k, train, 100, .1)
    assert flat[0, 1] == pytest.approx(40)
    p = oz.krige(np.array([[50, 0, 80.]]), k, train, 100, .01)[0, 1]
    assert 50 < p < 65                               # closer to the nearer site


def test_training_sites_are_kriged_without_themselves():
    rng = np.random.default_rng(0)
    la, lo = rng.uniform(29, 31, 7), rng.uniform(-92, -90, 7)
    k, y = oz.distances(la, lo), rng.uniform(20, 80, (3, 7))
    y[1, 4] = np.nan
    every = np.ones(7, bool)
    got = oz.krige(y, k, every, 200, .05)
    for s in range(7):
        want = oz.krige(y, k, np.arange(7) != s, 200, .05)[:, s]
        ok = np.isfinite(y[:, s])
        np.testing.assert_allclose(got[ok, s], want[ok])


def test_panel_inputs_ignore_held_out_ozone():
    sites = [f"s{i}" for i in range(6)]
    t = pd.DataFrame([{"site": s, "date": d, "state": "LA", "lat": 30 + .2 * i, "lon": -91 - .1 * i,
                       "y": 40. + 3 * i + j} for i, s in enumerate(sites)
                      for j, d in enumerate(["2024-01-01", "2024-01-02"])])
    p, base = oz.Panel(t), {"idw_power": 2, "krige_args": [200, .05]}
    te = np.flatnonzero(t["site"] == "s2")
    tr = np.flatnonzero(t["site"] != "s2")
    assert p.inputs(tr, base).shape == (12, len(oz.NEIGHBOUR))
    assert not oz.leaks(p, [(tr, te)], base)


def test_blocks_join_chains():
    la = np.array([30, 30.3, 30.6, 32.])             # 33 km steps, then far away
    b = oz.blocks(la, np.full(4, -91.))
    assert b[0] == b[1] == b[2] != b[3]


def test_verdict_needs_every_part():
    base = {"all": 5., "over70": 10., "louisiana": 4.}
    good = {"all": 4.4, "over70": 9., "louisiana": 3.9}
    assert oz.verdict(base, good, [-.8, -.2], 6., 5.9)["pass"]
    assert not oz.verdict(base, {**good, "all": 4.6}, [-.8, -.2], 6., 5.9)["pass"]
    assert not oz.verdict(base, good, [-.8, .1], 6., 5.9)["pass"]
    assert not oz.verdict(base, {**good, "over70": 10.1}, [-.8, -.2], 6., 5.9)["pass"]
    assert not oz.verdict(base, {**good, "louisiana": 4.1}, [-.8, -.2], 6., 5.9)["pass"]
    assert not oz.verdict(base, good, [-.8, -.2], 6., 6.)["pass"]


def test_site_interval_resamples_sites():
    y = np.zeros(40)
    g = np.repeat(np.arange(4), 10)
    lo, hi = oz.site_interval(y, [np.full(40, 2.)], [np.full(40, 1.)], g)
    assert lo == pytest.approx(-1) and hi == pytest.approx(-1)


def test_clean_rows_picks_lowest_poc_and_complete_days():
    r = pd.DataFrame({"State Code": [22, 22, 22], "County Code": [33, 33, 33], "Site Num": [9, 9, 9],
                      "POC": [2, 1, 1], "Latitude": 30.4, "Longitude": -91.2, "State Name": "Louisiana",
                      "County Name": "EBR", "Date Local": ["2024-06-01", "2024-06-01", "2024-06-02"],
                      "Event Type": None, "Observation Percent": [100, 100, 50],
                      "1st Max Value": [.080, .070, .060]})
    out = oz.clean(r)
    assert out[["site", "date", "y"]].values.tolist() == [["22-033-0009", "2024-06-01", 70.0]]
