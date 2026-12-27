"""Facility-NOx features against hand-worked cases, the two-source merge, and the pass rule's edges."""
import math

import pytest

import sno2_nox as nx

LA, LO = 30.0, -95.0
KX = nx.KM_LAT * math.cos(math.radians(LA))


def src(x, y, annual=365.0, steady=None, plant=None):
    return {"lat": LA + y / nx.KM_LAT, "lon": LO + x / KX, "annual": annual,
            "steady": annual / 365 if steady is None else steady, "plant": plant}


def up(sources, u, v, daily=None, date="2024-07-01"):
    return nx.upwind_features(nx.layout(LA, LO, sources), daily or {}, date, u, v)


def test_annual_features():
    f = nx.annual_features(nx.layout(LA, LO, [src(3, 0, 200), src(0, 10, 500), src(0.1, 0, 50),
                                              src(0, 30, 9000)]))
    assert f["nox_5km"] == pytest.approx(250)
    assert f["nox_20km"] == pytest.approx(200 / 3 + 500 / 10 + 50)
    assert f["dist_nox100_km"] == pytest.approx(3)


def test_distance_is_capped_without_a_large_source():
    assert nx.annual_features(nx.layout(LA, LO, [src(1, 0, 99)]))["dist_nox100_km"] == nx.BIG_CAP_KM
    assert nx.annual_features([]) == {"nox_5km": 0, "nox_20km": 0, "dist_nox100_km": nx.BIG_CAP_KM}


def test_source_counts_only_when_upwind():
    west = [src(-10, 0)]
    assert up(west, 2, 0)["nox_upwind"] == pytest.approx(1 / (10 * 2))      # blowing to the east
    assert up(west, -2, 0)["nox_upwind"] == pytest.approx(0, abs=1e-6)
    a = math.radians(30)
    assert up(west, 2 * math.cos(a), 2 * math.sin(a))["nox_upwind"] == pytest.approx(
        math.exp(-0.5) / 20)


def test_floors_calm_and_missing_wind():
    assert up([src(0.2, 0)], -0.5, 0)["nox_upwind"] == pytest.approx(1)
    assert up([src(10, 0)], 0, 0)["nox_upwind"] == pytest.approx(1 / 10)
    assert math.isnan(up([src(10, 0)], math.nan, 1)["nox_upwind"])


def test_power_plant_uses_its_own_day():
    s = [src(-10, 0, annual=3650, steady=0, plant="7"), src(-10, 0, annual=365)]
    daily = {"7": {"2024-07-01": 4.0}}
    f = up(s, 1, 0, daily)
    assert f["egu_upwind"] == pytest.approx(0.4)
    assert f["nox_upwind"] == pytest.approx(0.5)
    assert up(s, 1, 0, daily, "2024-07-02")["egu_upwind"] == 0


def test_merge_counts_a_plant_once():
    nei = {"a": {"lat": LA, "lon": LO, "tons": 1000.0, "name": "Gulf Chemical Cogen"},
           "b": {"lat": LA + 0.001, "lon": LO, "tons": 90.0, "name": "Tank Farm"}}
    plants = {"7": {"lat": LA + 0.002, "lon": LO, "name": "Gulf Cogen"},
              "8": {"lat": LA + 1, "lon": LO, "name": "Far Plant"}}
    daily = {"7": {"2023-01-01": 600.0, "2024-01-01": 50.0}, "8": {"2023-01-01": 5.0}}
    m = nx.match(plants, nei, {"7": 600.0, "8": 5.0})
    assert m == {"7": "a", "8": None}
    s = nx.merge(nei, plants, daily, m)
    assert sum(x["annual"] for x in s) == pytest.approx(1000 + 90 + 5)
    joined = nx.layout(LA, LO, s)
    assert sorted(o["annual"] for o in joined) == pytest.approx([90, 1000])


def test_cogeneration_unit_goes_to_a_host_that_can_hold_it():
    nei = {"small": {"lat": LA, "lon": LO, "tons": 300.0, "name": "Silica"},
           "host": {"lat": LA + 0.005, "lon": LO, "tons": 4000.0, "name": "Chlorine Works"}}
    assert nx.match({"7": {"lat": LA, "lon": LO, "name": "R S Cogen"}}, nei, {"7": 660.0}) == {"7": "host"}


def test_merge_never_goes_negative():
    nei = {"a": {"lat": LA, "lon": LO, "tons": 10.0, "name": "X"}}
    plants = {"7": {"lat": LA, "lon": LO, "name": "X"}}
    s = nx.merge(nei, plants, {"7": {"2023-05-01": 12.0}}, {"7": "a"})
    assert [x["annual"] for x in s] == [0, 12]


def scores(target, others, better=13):
    return {"target_rmse": target, "others_rmse": others,
            "by_site": {s: 5.0 if k < better else 7.0 for k, s in enumerate(nx.TARGET)}}


BASE = {"target_rmse": 6.73, "others_rmse": 5.67, "by_site": {s: 6.0 for s in nx.TARGET}}


@pytest.mark.parametrize("new, base, ok", [
    (scores(6.39, 5.70), BASE, True),
    (scores(6.40, 5.70), BASE, False),
    (scores(6.39, 5.71), BASE, False),
    (scores(6.39, 5.70, better=10), BASE, True),
    (scores(6.39, 5.70, better=9), BASE, False),
    (scores(6.39, 5.70), {**BASE, "target_rmse": 6.70}, False),
])
def test_pass_rule_edges(new, base, ok):
    assert nx.verdict(base, new)["pass"] is ok


def test_summary_groups_and_peaks():
    pd = pytest.importorskip("pandas")
    t = pd.DataFrame({"site": list(nx.TARGET) + ["48-999-0001"], "y": [30.0] + [10.0] * 13})
    s = nx.summary(t, [t["y"] + 1, t["y"] - 3])
    assert s["target_rmse"] == pytest.approx(2) and s["others_rmse"] == pytest.approx(2)
    assert s["peak_bias"] == pytest.approx(-1)
