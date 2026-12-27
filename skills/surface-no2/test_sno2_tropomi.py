"""TROPOMI pixel placement, site features, the shuffled control, and the pass rule's edges."""
import numpy as np
import pandas as pd
import pytest

import sno2_tropomi as tr

Q = tr.xyz(30.0, -95.0)


def at(east_km, north_km=0.0):
    k = np.degrees(1 / tr.EARTH_KM)
    return tr.xyz(30 + north_km * k, -95 + east_km * k / np.cos(np.radians(30)))


def feats(kms, qa, no2):
    return tr.site_features(np.array([at(k) for k in kms]), np.array(qa, "uint8"),
                            np.array(no2, float) / tr.UMOL, Q)


def swath(shift):
    """A made-up ascending pass: straight track, pixels at fixed angles to its side."""
    s = np.linspace(22, 41, 200)
    sla, slo = s, -95 + shift - 0.25 * (s - 22)
    off = (np.full(9, 0.002), np.linspace(-0.15, 0.15, 9))
    p = tr.pixel_xyz(sla, slo, off)
    lat, lon = np.degrees(np.arcsin(p[..., 2])), np.degrees(np.arctan2(p[..., 1], p[..., 0]))
    return {"sla": sla, "slo": slo, "lat": lat, "lon": lon}, off


def test_offsets_learned_on_one_orbit_place_another():
    a, off = swath(0)
    b, _ = swath(7)
    got = tr.pixel_offsets(a)
    assert np.allclose(got, off, atol=1e-6)
    d = tr.pixel_xyz(b["sla"], b["slo"], got) - tr.xyz(b["lat"], b["lon"])
    assert np.linalg.norm(d, axis=-1).max() * tr.EARTH_KM < 0.1


def test_only_good_pixels_count():
    f = feats([1, 5, 10, 14, 20], [75, 80, 100, 50, 100], [90, 4, 8, 90, 90])
    assert f["trop_near"] == pytest.approx(4)
    assert f["trop_mean_15km"] == pytest.approx(6)
    assert f["trop_max_15km"] == pytest.approx(8)
    assert f["trop_good_share"] == pytest.approx(0.5)


def test_too_few_good_pixels_leaves_columns_blank_but_keeps_the_share():
    f = feats([1, 2, 3, 4, 5], [100, 0, 0, 0, 0], [5] * 5)
    assert f["trop_good_share"] == pytest.approx(0.2)
    assert all(np.isnan(f[c]) for c in tr.COLS)
    assert not np.isnan(feats([1, 2, 3, 4], [100, 0, 0, 0], [5] * 4)["trop_mean_15km"])


def test_fill_values_and_missed_swaths():
    f = tr.site_features(np.array([at(1), at(2)]), np.array([100, 100], "uint8"),
                         np.array([9.97e36, 5 / tr.UMOL]), Q)
    assert f["trop_max_15km"] == pytest.approx(5)
    assert feats([13], [100], [5]) is None
    assert tr.site_features(np.zeros((0, 3)), np.zeros(0), np.zeros(0), Q) is None


def test_shuffle_stays_within_site_and_month():
    days = [f"2024-0{m}-{d:02d}" for m in (1, 2) for d in range(1, 21)]
    t = pd.DataFrame([(s, d) for s in "ab" for d in days], columns=["site", "date"])
    for c in tr.TROP_COLS:
        t[c] = np.arange(len(t), dtype=float)
    t.loc[::4, tr.COLS] = np.nan
    x = tr.shuffle_days(t)
    pd.testing.assert_series_equal(x["trop_mean_15km"].isna(), t["trop_mean_15km"].isna())
    k = [t["site"], t["date"].str[:7]]
    for c in tr.COLS:
        a, b = (v.groupby(k)[c].apply(lambda g: sorted(g.dropna())) for v in (t, x))
        assert (a == b).all()
    assert (x["trop_near"].dropna() == x["trop_mean_15km"].dropna()).all()
    assert (x["trop_near"] != t["trop_near"])[t["trop_near"].notna()].mean() > 0.7


def test_newest_whole_file_of_an_orbit_is_used(monkeypatch):
    found = [{"orbit": 1, "key": "a1", "size": 6e8}, {"orbit": 1, "key": "a2", "size": 6e8},
             {"orbit": 1, "key": "a3", "size": 3e6}, {"orbit": 2, "key": "b1", "size": 3e6}]
    monkeypatch.setattr(tr.snox, "candidate_orbits", lambda *a: found)
    assert [o["key"] for o in tr.day_orbits(None)] == ["a2"]


def test_cut_off_archive_file_is_saved_empty(monkeypatch, tmp_path):
    import h5py
    whole = tmp_path / "whole.nc"
    with h5py.File(whole, "w") as h:
        h["PRODUCT/qa_value"] = np.zeros(100000)
    cut = tmp_path / "cut.nc"
    cut.write_bytes(whole.read_bytes()[:-1000])

    def opened(url, **kw):
        fh = open(cut, "rb")
        fh_cache = type("C", (), {"total_requested_bytes": 5})()

        class F:
            cache = fh_cache

            def __getattr__(self, n):
                return getattr(fh, n)
        return F()
    monkeypatch.setattr(tr.snox, "open_remote", opened)
    (tmp_path / "orbits").mkdir()
    assert tr.fetch_orbit("x/cut.nc", tmp_path) == 5
    assert tr.orbit_features(tmp_path / "orbits" / "cut.npz", None, {"a": (30, -95)}) == {}


def test_groups():
    t = pd.DataFrame({"site": ["22-1", "48-1", "48-1", "48-1"], "no2_mean": [1, np.nan, np.nan, np.nan],
                      "trop_mean_15km": [1, 1, 1, np.nan],
                      "eff_cloud_fraction_mean": [.1, .5, np.nan, .5]})
    g = {k: v.tolist() for k, v in tr.groups(t).items()}
    assert g["target"] == [False, True, True, False]
    assert g["target_cloudy"] == [False, True, False, False]
    assert g["target_outage"] == [False, False, True, False]


def test_interval_sign_and_day_clustering():
    rng = np.random.default_rng(1)
    days = np.repeat(np.arange(100), 20)
    y, e = np.zeros(2000), rng.normal(size=2000)
    lo, hi = tr.day_interval(y, [2 * e], [e], days)
    assert lo < hi < 0
    lo, hi = tr.day_interval(y, [e], [e], days)
    assert lo == hi == 0


S = {"target": 6.0, "all": 5.9}


@pytest.mark.parametrize("new, control, interval, ok", [
    ({"target": 5.8, "all": 5.9}, 5.95, [-.3, -.01], True),
    ({"target": 5.83, "all": 5.8}, 5.95, [-.3, -.01], False),       # under 3%
    ({"target": 5.8, "all": 5.9}, 5.95, [-.3, 0.0], False),         # interval reaches zero
    ({"target": 5.8, "all": 5.91}, 5.95, [-.3, -.01], False),       # worse overall
    ({"target": 5.8, "all": 5.9}, 5.89, [-.3, -.01], False),        # control gains over half
])
def test_verdict(new, control, interval, ok):
    assert tr.verdict(S, new, {"target": control}, interval)["pass"] is ok


def test_a_worse_model_never_passes():
    r = tr.verdict(S, {"target": 6.2, "all": 5.9}, {"target": 6.5}, [.1, .3])
    assert not r["pass"] and not r["control_gains_less_than_half"]
