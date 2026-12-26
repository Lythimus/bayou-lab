"""Traffic features against hand-worked geometry, paging, and the pass rule's edges."""
import math

import pytest

import sno2
import sno2_traffic as tr

LA, LO = 30.0, -95.0
KX = tr.KM_LAT * math.cos(math.radians(LA))


def seg(pts_km, aadt=1000, cls=1, fac=2, su=None, co=None, oid=1):
    return {"attributes": {"OBJECTID": oid, "F_SYSTEM": cls, "FACILITY_TYPE": fac, "AADT": aadt,
                           "AADT_SINGLE_UNIT": su, "AADT_COMBINATION": co},
            "geometry": {"paths": [[[LO + x / KX, LA + y / tr.KM_LAT] for x, y in pts_km]]}}


def test_road_through_the_centre():
    road = seg([(-20, 0), (20, 0)], aadt=60000, su=1000, co=2000)
    v, c = tr.traffic_features(LA, LO, [road], [road])
    assert v["vkt_1km"] == pytest.approx(60000 * 2)
    assert v["vkt_5km"] == pytest.approx(60000 * 10)
    assert v["vkt_cell"] == pytest.approx(60000 * 0.01 * KX)
    assert v["truck_vkt_1km"] == pytest.approx(3000 * 2)
    assert v["dist_aadt50k_km"] == pytest.approx(0, abs=1e-6)
    assert c == {"counted_5km": pytest.approx(1), "truck_counted_1km": pytest.approx(1)}


def test_offset_road_chord_and_distance():
    road = seg([(-20, 0.6), (20, 0.6)], aadt=50000)
    v, _ = tr.traffic_features(LA, LO, [road], [road])
    assert v["vkt_1km"] == pytest.approx(50000 * 1.6, rel=1e-6)
    assert v["vkt_cell"] == 0
    assert v["dist_aadt50k_km"] == pytest.approx(0.6)


def test_segment_ending_inside():
    v, _ = tr.traffic_features(LA, LO, [seg([(0, 0), (0, 3)])], [])
    assert v["vkt_1km"] == pytest.approx(1000)
    assert v["vkt_5km"] == pytest.approx(3000)


def test_ramps_and_local_streets_ignored():
    segs = [seg([(-1, 0), (1, 0)], fac=4), seg([(-1, 0), (1, 0)], cls=7)]
    v, c = tr.traffic_features(LA, LO, segs, [seg([(-1, 0), (1, 0)], aadt=90000, fac=4)])
    assert v["vkt_5km"] == 0 and v["dist_aadt50k_km"] == tr.BUSY_CAP_KM
    assert math.isnan(c["counted_5km"])


def test_uncounted_road_lowers_coverage_not_traffic():
    segs = [seg([(-1, 0), (1, 0)]), seg([(0, -1), (0, 1)], aadt=None)]
    v, c = tr.traffic_features(LA, LO, segs, [])
    assert v["vkt_5km"] == pytest.approx(2000)
    assert c["counted_5km"] == pytest.approx(0.5)


def test_uncounted_trucks_are_missing_not_zero():
    v, c = tr.traffic_features(LA, LO, [seg([(-1, 0), (1, 0)])], [])
    assert math.isnan(v["truck_vkt_1km"]) and c["truck_counted_1km"] == 0
    v, _ = tr.traffic_features(LA, LO, [seg([(-1, 0), (1, 0)], cls=5)], [])
    assert v["truck_vkt_1km"] == 0


def _pages(monkeypatch, pages):
    seen = []

    def q(params):
        seen.append(params["resultOffset"])
        return pages[len(seen) - 1]
    monkeypatch.setattr(tr, "query", q)
    return seen


def test_paging_collects_every_page(monkeypatch):
    a, b = seg([(0, 0), (1, 0)], oid=1), seg([(0, 0), (1, 0)], oid=2)
    seen = _pages(monkeypatch, [{"features": [a], "exceededTransferLimit": True}, {"features": [b]}])
    assert len(tr.segments(LA, LO, 5, "1=1")) == 2 and seen == [0, 1]


def test_repeated_page_refused(monkeypatch):
    a = seg([(0, 0), (1, 0)], oid=1)
    _pages(monkeypatch, [{"features": [a], "exceededTransferLimit": True}, {"features": [a]}])
    with pytest.raises(SystemExit, match="twice"):
        tr.segments(LA, LO, 5, "1=1")


@pytest.mark.parametrize("busy_at,searched,dist", [
    (3, [5], 3), (8, [5, 12], 8), (20, [5, 12, 25], 20), (None, [5, 12, 25], 25)])
def test_search_widens_only_until_the_nearest_busy_road_is_certain(tmp_path, monkeypatch, busy_at,
                                                                   searched, dist):
    i, j = sno2.cell_index(LA, LO)
    la, lo = sno2.cell_centre(i, j)
    calls = []

    def fake(la_, lo_, km, where):
        calls.append(km)
        if busy_at is None or busy_at > km:
            return []
        y = la + busy_at / tr.KM_LAT
        return [{"attributes": dict(seg([(0, 0)], aadt=80000)["attributes"]),
                 "geometry": {"paths": [[[lo - 0.1, y], [lo + 0.1, y]]]}}]
    monkeypatch.setattr(tr, "segments", fake)
    near, busy = tr.cell_segments(tmp_path, i, j)
    assert calls == searched
    assert tr.traffic_features(la, lo, near, busy)[0]["dist_aadt50k_km"] == pytest.approx(dist)
    assert tr.cell_segments(tmp_path, i, j) == (near, busy) and calls == searched


def _scores(rmse, n_better=8, base=10.0):
    return {"rmse": rmse, "by_site": {f"s{k}": base - 1 if k < n_better else base + 1 for k in range(8)}}


BASE = {"rmse": 10.46, "by_site": {f"s{k}": 10.0 for k in range(8)}}


@pytest.mark.parametrize("new,other,ok", [
    (_scores(9.41), 5.99, True),
    (_scores(9.42), 5.99, False),
    (_scores(9.0, n_better=6), 5.96, True),
    (_scores(9.0, n_better=5), 5.96, False),
    (_scores(9.0), 6.00, False)])
def test_pass_rule_edges(new, other, ok):
    assert tr.verdict(BASE, new, other)["pass"] is ok


def test_ten_percent_also_holds_against_the_rerun_baseline():
    assert not tr.verdict(dict(BASE, rmse=10.0), _scores(9.2), 5.9)["pass"]


def test_traffic_keeps_rows_so_folds_match(tmp_path):
    import pandas as pd
    t = pd.DataFrame([{"site": f"s{k:02d}", "state": "LA" if k % 6 == 0 else "TX", "y": 1.0}
                      for k in range(51) for _ in range(5 + k % 7)])
    (tmp_path / "static").mkdir()
    pd.DataFrame([{"site": s, **{c: 1 for c in tr.TRAFFIC_COLS}} for s in t["site"].unique()]).to_csv(
        tmp_path / "static" / "traffic.csv", index=False)
    a, b = sno2.folds(t, 3), sno2.folds(tr.with_traffic(tmp_path, t), 3)
    assert all((x[1] == y[1]).all() for x, y in zip(a, b))


def test_site_without_traffic_refused(tmp_path):
    import pandas as pd
    (tmp_path / "static").mkdir()
    pd.DataFrame([{"site": "a", **{c: 1 for c in tr.TRAFFIC_COLS}}]).to_csv(
        tmp_path / "static" / "traffic.csv", index=False)
    with pytest.raises(SystemExit, match="no traffic row"):
        tr.with_traffic(tmp_path, pd.DataFrame({"site": ["a", "b"]}))
