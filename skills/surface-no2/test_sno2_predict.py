"""Tests for the prediction path. Run with pytest; `-m data` needs SNO2_DATA, `-m net` the web."""
import os

import pytest

import sno2


# ---------------------------------------------------------------- synthetic inputs

SITES = [("22-051-1001", 144, 862, 0), ("22-033-0009", 120, 850, 1)]
DAYS = ["2024-01-01", "2024-01-02", "2024-01-03"]


def write_gridmet(dirpath, lat_c, lon_c, half, days, seed):
    """gridMET-like NCSS files: lat descending on the 1/24 deg grid, day since 1900-01-01."""
    import datetime as dt
    import netCDF4
    import numpy as np
    rng = np.random.default_rng(seed)
    step = 1 / 24
    lat = np.arange(np.floor((lat_c + half) / step), np.floor((lat_c - half) / step) - 1, -1) * step
    lon = np.arange(np.floor((lon_c - half) / step), np.floor((lon_c + half) / step) + 1) * step
    dnum = [(dt.date.fromisoformat(d) - dt.date(1900, 1, 1)).days for d in days]
    dirpath.mkdir(parents=True, exist_ok=True)
    for short, name in sno2.GRIDMET_VARS.items():
        with netCDF4.Dataset(dirpath / f"{short}.nc", "w") as ds:
            ds.createDimension("day", len(dnum))
            ds.createDimension("lat", len(lat))
            ds.createDimension("lon", len(lon))
            ds.createVariable("day", "f8", ("day",))[:] = dnum
            ds.createVariable("lat", "f8", ("lat",))[:] = lat
            ds.createVariable("lon", "f8", ("lon",))[:] = lon
            hi = 360 if short == "th" else 30
            ds.createVariable(name, "f4", ("day", "lat", "lon"))[:] = rng.uniform(
                0.5, hi, (len(dnum), len(lat), len(lon)))


def write_geoscf(data, days, seed=1):
    import numpy as np
    rng = np.random.default_rng(seed)
    lat, lon = np.arange(28.5, 33.75, 0.25), np.arange(-99.0, -88.25, 0.25)
    arrs = {f: rng.uniform(0, 10, (len(days), len(lat), len(lon))) for f in sno2.GEOS_FEATS}
    (data / "geoscf").mkdir(parents=True, exist_ok=True)
    np.savez(data / "geoscf" / "daily.npz", lat=lat, lon=lon, dates=np.array(days), **arrs)


def tempo_row(rng, blank=False):
    cols = sno2.TEMPO_COLS + ["_dMdx", "_dMdy"]
    return {k: ("" if blank else repr(float(rng.normal(5, 2)))) for k in cols}


def make_fake_data(root):
    """A training data folder small enough to build a table from in a second."""
    import csv
    import numpy as np
    rng = np.random.default_rng(0)
    d = root / "data"
    for sub in ("aqs", "aef", "static", "features"):
        (d / sub).mkdir(parents=True)
    with open(d / "aqs" / "sites.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["site", "lat", "lon", "cell_i", "cell_j", "near_road", "state"])
        for sid, i, j, nr in SITES:
            la, lo = sno2.cell_centre(i, j)
            w.writerow([sid, la, lo, i, j, nr, "LA"])
    with open(d / "aqs" / "daily_max.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["site", "date", "no2_max_ppb"])
        for sid, *_ in SITES:
            for day in DAYS:
                w.writerow([sid, day, f"{rng.uniform(1, 40):.1f}"])
    for name, cols in (("aef", sno2.AEF_FEATS), ("static", sno2.STATIC_COLS)):
        with open(d / name / "sites.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["site"] + cols)
            for sid, *_ in SITES:
                w.writerow([sid] + [f"{x:.6g}" for x in rng.normal(size=len(cols))])
    cols = ["site", "date", "scans_kept", "scans_dropped"] + sno2.TEMPO_COLS + ["_dMdx", "_dMdy"]
    for cfg in ("P", "S"):
        with open(d / "features" / f"tempo_{cfg}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for sid, *_ in SITES:
                for n, day in enumerate(DAYS[:2]):      # day 3 has no scans
                    w.writerow({"site": sid, "date": day, "scans_kept": 9, "scans_dropped": 0,
                                **tempo_row(rng, blank=(cfg == "S" and n == 1))})
    for k, (sid, i, j, _) in enumerate(SITES):
        la, lo = sno2.cell_centre(i, j)
        write_gridmet(d / "gridmet" / sid, la, lo, sno2.GRIDMET_HALF, ["2023-12-31"] + DAYS, k)
    write_geoscf(d, DAYS)
    return d


@pytest.fixture
def fake_data(tmp_path):
    return make_fake_data(tmp_path)


def test_assemble_row_returns_every_feature(fake_data):
    import math
    la, lo = sno2.cell_centre(144, 862)
    g = sno2.gridmet_site(fake_data / "gridmet" / "22-051-1001", la, lo)["2024-01-01"]
    gc = sno2.geoscf_site(fake_data, la, lo)["2024-01-01"]
    tp = {k: 3.0 for k in sno2.TEMPO_COLS + ["_dMdx", "_dMdy"]}
    static = {k: "1.5" for k in sno2.STATIC_COLS}
    aef = {k: "0.25" for k in sno2.AEF_FEATS}
    r = sno2.assemble_row("2024-01-01", g, tp, {}, gc, static, aef)
    assert set(r) >= set(sno2.FEATURES)
    assert math.isnan(r["no2_max_lag1"]) and r["no2_mean"] == 3.0 and r["A00"] == 0.25
    assert r["advection"] == r["u"] * 3.0 + r["v"] * 3.0


@pytest.mark.data
def test_table_unchanged(tmp_path):
    """build_table on the real data folder reproduces the tables the pass rule was run on."""
    import pandas as pd
    src = os.environ.get("SNO2_DATA")
    if not src:
        pytest.skip("SNO2_DATA not set")
    src = __import__("pathlib").Path(src)
    tmp = tmp_path / "data"
    tmp.mkdir()
    for sub in ("aqs", "aef", "static", "gridmet", "geoscf"):
        (tmp / sub).symlink_to(src / sub)
    (tmp / "features").mkdir()
    for f in (src / "features").iterdir():
        if not f.name.startswith("table_"):
            (tmp / "features" / f.name).symlink_to(f)
    sno2.build_table(tmp)
    for cfg in ("P", "S"):
        pd.testing.assert_frame_equal(pd.read_csv(tmp / "features" / f"table_{cfg}.csv"),
                                      pd.read_csv(src / "features" / f"table_{cfg}.csv"),
                                      check_exact=False, rtol=1e-12)


# ---------------------------------------------------------------- window

def test_bbox_window_snaps():
    w = sno2.bbox_window(29.905, -90.415, 29.915, -90.405)
    i0, j0 = sno2.cell_index(29.905, -90.415)
    i1, j1 = sno2.cell_index(29.915, -90.405)
    assert (w["i0"], w["j0"], w["i1"], w["j1"]) == (i0, j0, i1, j1)
    assert len(w["cells"]) == (i1 - i0 + 1) * (j1 - j0 + 1)
    assert w["polygon"] is None
    for i, j in w["cells"]:
        la, lo = sno2.cell_centre(i, j)
        assert sno2.S < la < sno2.N and sno2.W < lo < sno2.E


def test_bbox_outside_box_dies():
    with pytest.raises(SystemExit):
        sno2.bbox_window(30.0, -88.7, 30.1, -88.6)


@pytest.mark.net
def test_parish_window_st_charles():
    w = sno2.parish_window("LA", "St. Charles", 5)
    cells = set(w["cells"])
    assert sno2.cell_index(30.000, -90.410) in cells      # Norco
    assert sno2.cell_index(30.000, -90.483) in cells      # Killona
    assert 1500 <= len(cells) <= 6000
    assert w["polygon"]["type"] in ("Polygon", "MultiPolygon")
    for i, j in cells:
        assert 0 <= i < sno2.NLAT and 0 <= j < sno2.NLON


# ---------------------------------------------------------------- area of applicability

def _toy_training(n_sites=20, days=5, seed=0):
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(seed)
    loc = sno2.STATIC_COLS + sno2.AEF_FEATS
    rows = []
    for s in range(n_sites):
        v = dict(zip(loc, rng.normal(size=len(loc))))
        for d in range(days):
            r = {f: rng.normal() for f in sno2.FEATURES}
            r.update(v)
            r.update(site=f"s{s}", date=f"2024-01-{d + 1:02d}", y=rng.normal())
            rows.append(r)
    t = pd.DataFrame(rows)
    site_fold = {f"s{s}": s % 5 for s in range(n_sites)}
    f = t["site"].map(site_fold).to_numpy()
    fl = [(np.where(f != k)[0], np.where(f == k)[0]) for k in range(5)]
    model = sno2.lgb_model({"n_estimators": 20, "num_leaves": 7}, n_jobs=1).fit(
        t[sno2.FEATURES].to_numpy(), t["y"].to_numpy())
    return t, model, fl


def test_aoa_training_point_inside():
    t, model, fl = _toy_training()
    fit = sno2.aoa_fit(t, model, fl)
    loc = sno2.STATIC_COLS + sno2.AEF_FEATS
    di, inside = sno2.aoa_apply(fit, t.loc[[0], loc].to_numpy())
    assert di[0] == 0.0 and inside[0] == 1


def test_aoa_far_point_outside():
    import numpy as np
    t, model, fl = _toy_training()
    fit = sno2.aoa_fit(t, model, fl)
    loc = sno2.STATIC_COLS + sno2.AEF_FEATS
    site = t.groupby("site")[loc].first()
    far = (site.mean() + 10 * site.std()).to_numpy()[None, :]
    di, inside = sno2.aoa_apply(fit, far)
    assert inside[0] == 0 and di[0] > fit["threshold"]
    assert np.isfinite(fit["threshold"]) and fit["threshold"] <= fit["train_di"].max()


def test_aoa_nan_outside():
    import numpy as np
    t, model, fl = _toy_training()
    fit = sno2.aoa_fit(t, model, fl)
    loc = sno2.STATIC_COLS + sno2.AEF_FEATS
    x = t.loc[[0], loc].to_numpy().copy()
    x[0, 0] = np.nan
    di, inside = sno2.aoa_apply(fit, x)
    assert inside[0] == 0 and inside.dtype == np.int8


# ---------------------------------------------------------------- window feature table

def make_wdir(root, data, win, days):
    """Window inputs as fetch_window writes them, with the first fake site's static and AEF
    values at every cell and a window-wide gridMET subset."""
    import csv
    import numpy as np
    wdir = root / "work"
    i0, i1, j0, j1 = win["i0"], win["i1"], win["j0"], win["j1"]
    la0, lo0 = sno2.cell_centre(i0, j0)
    la1, lo1 = sno2.cell_centre(i1, j1)
    write_gridmet(wdir / "gridmet", (la0 + la1) / 2, (lo0 + lo1) / 2,
                  max(la1 - la0, lo1 - lo0) / 2 + sno2.GRIDMET_HALF, days, 7)
    st = next(csv.DictReader(open(data / "static" / "sites.csv")))
    ae = next(csv.DictReader(open(data / "aef" / "sites.csv")))
    with open(wdir / "static.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cell", "cell_i", "cell_j"] + sno2.STATIC_COLS)
        for i, j in win["cells"]:
            w.writerow([f"{i}_{j}", i, j] + [st[c] for c in sno2.STATIC_COLS])
    with open(wdir / "aef.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cell"] + sno2.AEF_FEATS)
        for i, j in win["cells"]:
            w.writerow([f"{i}_{j}"] + [ae[c] for c in sno2.AEF_FEATS])
    return wdir


def test_window_table_all_days(fake_data, tmp_path):
    import datetime as dt
    import numpy as np
    win = sno2.bbox_window(29.94, -90.24, 29.96, -90.22)
    days = [dt.date.fromisoformat(d) for d in DAYS]
    wdir = make_wdir(tmp_path, fake_data, win, ["2023-12-31"] + DAYS)
    rng = np.random.default_rng(3)
    tempo = {(f"{i}_{j}", DAYS[0]): {k: float(rng.normal(5, 1))
                                     for k in sno2.TEMPO_COLS + ["_dMdx", "_dMdy"]}
             for i, j in win["cells"]}
    t = sno2.window_table(fake_data, wdir, win, days, tempo)
    n = len(win["cells"])
    assert len(t) == 3 * n
    assert t.groupby("date")["has_tempo"].agg(["min", "max"]).values.tolist() == [[1, 1], [0, 0], [0, 0]]


def test_window_table_columns(fake_data, tmp_path):
    import datetime as dt
    win = sno2.bbox_window(29.94, -90.24, 29.95, -90.23)
    wdir = make_wdir(tmp_path, fake_data, win, ["2023-12-31"] + DAYS)
    t = sno2.window_table(fake_data, wdir, win, [dt.date(2024, 1, 1)], {})
    assert list(t.columns) == ["cell", "cell_i", "cell_j", "date", "has_tempo"] + sno2.FEATURES


def test_window_table_matches_training_row(fake_data, tmp_path):
    """A pseudo-site at a training monitor's cell, fed the same inputs, gives its table rows."""
    import csv
    import datetime as dt
    import shutil
    import pandas as pd
    sno2.build_table(fake_data)
    sid, i, j, _ = SITES[0]
    win = sno2.bbox_window(*sno2.cell_centre(i, j), *sno2.cell_centre(i, j))
    wdir = make_wdir(tmp_path, fake_data, win, DAYS)
    shutil.rmtree(wdir / "gridmet")
    shutil.copytree(fake_data / "gridmet" / sid, wdir / "gridmet")
    tempo = {}
    for r in csv.DictReader(open(fake_data / "features" / "tempo_S.csv")):
        if r["site"] == sid:
            tempo[(f"{i}_{j}", r["date"])] = r
    t = sno2.window_table(fake_data, wdir, win, [dt.date.fromisoformat(d) for d in DAYS], tempo)
    ref = pd.read_csv(fake_data / "features" / "table_S.csv")
    ref = ref[ref["site"] == sid].reset_index(drop=True)
    pd.testing.assert_frame_equal(t[sno2.FEATURES].reset_index(drop=True), ref[sno2.FEATURES],
                                  check_exact=False, rtol=1e-12)


def write_tempo_scan(dirpath, utc, seed, cloud_max=0.4):
    """A TEMPO L3-like granule on the 0.02 deg grid over 29.5-30.5 N, 90.8-89.8 W."""
    import netCDF4
    import numpy as np
    rng = np.random.default_rng(seed)
    lat = 29.5 + 0.01 + 0.02 * np.arange(50)
    lon = -90.8 + 0.01 + 0.02 * np.arange(50)
    dirpath.mkdir(parents=True, exist_ok=True)
    p = dirpath / f"TEMPO_NO2_L3_V04_{utc}_S001.nc4"
    with netCDF4.Dataset(p, "w") as ds:
        ds.createDimension("time", 1)
        ds.createDimension("latitude", 50)
        ds.createDimension("longitude", 50)
        ds.createVariable("latitude", "f8", ("latitude",))[:] = lat
        ds.createVariable("longitude", "f8", ("longitude",))[:] = lon
        g, s = ds.createGroup("product"), ds.createGroup("support_data")
        g.createVariable("vertical_column_troposphere", "f8", ("time", "latitude", "longitude"))[:] = \
            rng.uniform(1e15, 9e15, (1, 50, 50))
        g.createVariable("main_data_quality_flag", "i2", ("time", "latitude", "longitude"))[:] = 0
        s.createVariable("eff_cloud_fraction", "f4", ("time", "latitude", "longitude"))[:] = \
            rng.uniform(0, cloud_max, (1, 50, 50))
    return p


def test_window_tempo_matches_tempo_day(tmp_path):
    import datetime as dt
    import math
    d = tmp_path / "tempo"
    for k, utc in enumerate(["20240101T150000Z", "20240101T170000Z", "20240101T190000Z",
                             "20240101T210000Z", "20240101T223000Z"]):
        write_tempo_scan(d, utc, k)
    win = sno2.bbox_window(29.95, -90.30, 29.96, -90.29)
    got = sno2.window_tempo(d, win, [dt.date(2024, 1, 1), dt.date(2024, 1, 2)], workers=1, chunk=2)
    assert {k[1] for k in got} == {"2024-01-01"}                  # no scans on day 2
    sites = [{"site": sno2.cell_name(i, j), "cell_i": i, "cell_j": j} for i, j in win["cells"]]
    by = sno2.tempo_files_by_day(d)
    ref = sno2.tempo_day((dt.date(2024, 1, 1), by[dt.date(2024, 1, 1)], sites,
                          sno2.site_windows(sites)))["S"]
    assert len(got) == len(ref) == len(win["cells"])
    for o in ref:
        g = got[(o["site"], "2024-01-01")]
        for k, v in o.items():
            assert g[k] == v or (isinstance(v, float) and math.isnan(v) and math.isnan(g[k]))


# ---------------------------------------------------------------- window inputs

# Geometry the ORNL MODIS subset API returned on 2026-12-11 for Kenner's cell centre
# (30.045, -90.275), kmAboveBelow = kmLeftRight = 1 and = 3. Data rows run north to south.
VCF_1KM = {"xllcorner": "-8690356.62", "yllcorner": "3339789.75", "cellsize": 231.656358264,
           "nrows": 9, "ncols": 9}
VCF_3KM = {"xllcorner": "-8692209.91", "yllcorner": "3337936.47", "cellsize": 231.656358264,
           "nrows": 25, "ncols": 25}


def _vcf(geom, values):
    return dict(geom, subset=[{"data": [float(x) for x in values.ravel()]}])


def test_vcf_centred_subset_is_training_slice():
    import numpy as np
    a = np.arange(81, dtype=float).reshape(9, 9)
    got = sno2.vcf_cell_from_subset(_vcf(VCF_1KM, a), 30.045, -90.275)
    assert got == float(np.mean(a[2:7, 2:7]))        # training's n // 2 slice


def test_vcf_offcentre_cell_in_wide_subset():
    import numpy as np
    big = (np.arange(625, dtype=float) % 97).reshape(25, 25)       # VCF percent, 0-100
    # The 1 km subset is the wide one's centre 9 x 9, so the same cell gives the same slice.
    assert sno2.vcf_cell_from_subset(_vcf(VCF_3KM, big), 30.045, -90.275) == float(np.mean(big[10:15, 10:15]))
    # 0.0021 deg north (~234 m, one pixel) moves the slice up one row, not down. On the
    # sinusoidal grid the same move also shifts x ~184 m east at 90 W, into the next column.
    north = sno2.vcf_cell_from_subset(_vcf(VCF_3KM, big), 30.045 + 0.0021, -90.275)
    assert north == float(np.mean(big[9:14, 11:16]))


def test_vcf_water_and_fill_are_nan():
    import numpy as np
    a = np.full((9, 9), 200.0)
    a[4, 4] = 50.0
    assert sno2.vcf_cell_from_subset(_vcf(VCF_1KM, a), 30.045, -90.275) == 50.0


def test_size_gate():
    small = sno2.download_estimate(sno2.bbox_window(29.9, -90.5, 30.1, -90.2),
                                   sno2.START, sno2.END, new_aef_tiles=0)
    assert 0 < small < 50e6
    big = sno2.download_estimate(sno2.bbox_window(29.9, -90.5, 30.1, -90.2),
                                 sno2.START, sno2.END, new_aef_tiles=4)
    assert big > 50e6
    with pytest.raises(SystemExit, match="--yes"):
        sno2.size_gate(big, yes=False)
    sno2.size_gate(big, yes=True)


# ---------------------------------------------------------------- parity

def test_compare_features_tolerance():
    import numpy as np
    import pandas as pd
    ref = pd.DataFrame({"a": [1.0, np.nan, 1000.0], "b": [0.0, 2.0, 3.0]})
    ok = ref.copy()
    ok.loc[2, "a"] = 1000.0 + 9e-4            # 9e-7 relative
    ok.loc[0, "b"] = 5e-7                     # absolute, |b| < 1
    r = sno2.compare_features(ok, ref, ["a", "b"])
    assert r["pass"] and r["max_rel_diff"] < 1e-6
    bad = ref.copy()
    bad.loc[1, "a"] = 0.0                      # NaN vs a number
    r = sno2.compare_features(bad, ref, ["a", "b"])
    assert not r["pass"] and r["worst_feature"] == "a"
    bad = ref.copy()
    bad.loc[2, "b"] = 3.0 + 1e-5
    r = sno2.compare_features(bad, ref, ["a", "b"])
    assert not r["pass"] and r["worst_feature"] == "b"


# ---------------------------------------------------------------- predict

def test_predict_refuses_without_parity(tmp_path):
    with pytest.raises(SystemExit, match="parity"):
        sno2.main(["predict", "--data", str(tmp_path), "--tempo", str(tmp_path), "--out",
                   str(tmp_path / "out"), "--bbox", "29.9,-90.3,29.95,-90.25"])


def test_predict_refuses_stale_parity(tmp_path):
    import json
    w = tmp_path / "work"
    w.mkdir()
    (w / "parity.json").write_text(json.dumps({"pass": True, "code_sha256": "0" * 64}))
    with pytest.raises(SystemExit, match="parity"):
        sno2.require_parity(w)


def test_predict_refuses_without_result_json(fake_data, tmp_path):
    """A data folder never validated has no tier to label; only a failed pass rule means
    "exploratory"."""
    import json
    win = sno2.bbox_window(29.9, -90.3, 29.95, -90.25)
    out = tmp_path / "out"
    w = out / f"work_{win['name']}_2024-01-01_2024-01-01"
    w.mkdir(parents=True)
    (w / "parity.json").write_text(json.dumps({"pass": True, "code_sha256": sno2.code_sha256()}))
    tempo = tmp_path / "tempo"
    write_tempo_scan(tempo, "20240101T190000Z", 0)
    with pytest.raises(SystemExit, match="result.json"):
        sno2.main(["predict", "--data", str(fake_data), "--tempo", str(tempo), "--out",
                   str(out), "--bbox", "29.9,-90.3,29.95,-90.25", "--start", "2024-01-01",
                   "--end", "2024-01-01"])


def test_summaries():
    import datetime as dt
    import numpy as np
    dates = [dt.date(2024, 1, 15), dt.date(2024, 2, 1), dt.date(2024, 7, 1), dt.date(2024, 7, 2)]
    a = np.arange(16, dtype="float32").reshape(4, 2, 2)
    a[1, 0, 0] = np.nan
    s = sno2.summarize(a, dates)
    assert np.allclose(s["mean"], np.nanmean(a, axis=0))
    assert np.allclose(s["median"], np.nanmedian(a, axis=0))
    assert np.allclose(s["p90"], np.nanpercentile(a, 90, axis=0))
    assert s["n_days"][0, 0] == 3 and s["n_days"][1, 1] == 4
    assert s["seasons"] == ["DJF", "MAM", "JJA", "SON"]
    assert np.allclose(s["season_mean"][0], np.nanmean(a[:2], axis=0))     # DJF
    assert np.allclose(s["season_mean"][2], a[2:].mean(axis=0))            # JJA
    assert np.isnan(s["season_mean"][1]).all() and np.isnan(s["season_mean"][3]).all()


def test_nan_static_cell_predicted():
    import numpy as np
    t, model, fl = _toy_training()
    fit = sno2.aoa_fit(t, model, fl)
    row = t.loc[[0], sno2.FEATURES].copy()
    row[sno2.STATIC_COLS] = np.nan
    p = model.predict(row.to_numpy())
    assert np.isfinite(p).all()
    di, inside = sno2.aoa_apply(fit, row[sno2.LOCATION_COLS].to_numpy())
    assert inside[0] == 0


def test_season_of():
    import datetime as dt
    assert [sno2.season_of(dt.date(2024, m, 1)) for m in (12, 1, 2, 3, 6, 9, 11)] == [0, 0, 0, 1, 2, 3, 3]


def test_write_grid_roundtrip(tmp_path):
    import datetime as dt
    import netCDF4
    import numpy as np
    dates = [dt.date(2024, 1, 1), dt.date(2024, 1, 2)]
    win = sno2.bbox_window(29.95, -90.30, 29.96, -90.28)
    ny, nx = win["i1"] - win["i0"] + 1, win["j1"] - win["j0"] + 1
    daily = np.full((2, ny, nx), 10.0, dtype="float32")
    ht = np.ones((2, ny, nx), dtype="int8")
    grid = np.zeros((ny, nx))
    p = sno2.write_grid(tmp_path, win, dates, daily, ht, sno2.summarize(daily, dates), grid, grid,
                        grid.astype("int8") + 1, grid.astype("int8") + 1,
                        {"params_sha256": "x", "local_check": "[]"})
    with netCDF4.Dataset(p) as ds:
        for v in ("no2_dmax", "has_tempo", "mean", "median", "p90", "season_mean", "n_days",
                  "dist_monitor_km", "di", "aoa", "in_polygon"):
            assert v in ds.variables, v
        assert ds.config == "S" and ds.tier == "published method"
        assert ds.pass_rule_date == "2026-12-10"
        assert "not a measurement" in ds.caveat and "CAMRA" in ds.camra
        assert "AlphaEarth" in ds.attribution
        assert "interval" not in " ".join(ds.variables)
        assert np.allclose(ds["lat"][:], [sno2.cell_centre(i, 0)[0] for i in range(win["i0"], win["i1"] + 1)])
    assert p.with_name(p.name.replace(".nc", "_mean.tif")).exists()
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("own_results", [False, True])
def test_predict_end_to_end(fake_data, tmp_path, monkeypatch, own_results):
    """predict on synthetic inputs: right cells and days filled, TEMPO days flagged, file
    written. Downloads and the AOA are stubbed; both have their own tests."""
    import datetime as dt
    import json
    import netCDF4
    import numpy as np
    sno2.build_table(fake_data)
    res = tmp_path / "results_run1" if own_results else fake_data / "results"
    res.mkdir()
    (res / "S_params.json").write_text(json.dumps({"params": {"n_estimators": 5, "num_leaves": 3,
                                                              "min_child_samples": 1}}))
    (res / "result.json").write_text(json.dumps({"pass": True}))
    (res / "S_oof_seed1.csv").write_text("site,date,y,pred\n22-051-1001,2024-01-01,10,12\n")
    tempo = tmp_path / "tempo"
    for k, utc in enumerate(["20240101T150000Z", "20240101T170000Z", "20240101T190000Z",
                             "20240101T210000Z", "20240103T190000Z"]):
        write_tempo_scan(tempo, utc, k, cloud_max=0.1)      # clear, so config S keeps day 1
    win = sno2.bbox_window(29.95, -90.30, 29.96, -90.28)
    out = tmp_path / "out"
    wdir = out / f"work_{win['name']}_2024-01-01_2024-01-03"
    make_wdir(wdir.parent, fake_data, win, ["2023-12-31"] + DAYS)
    (wdir.parent / "work").rename(wdir)
    (wdir / "parity.json").write_text(json.dumps({"pass": True, "code_sha256": sno2.code_sha256()}))
    monkeypatch.setattr(sno2, "START", dt.date(2023, 12, 31))
    monkeypatch.setattr(sno2, "fetch_window", lambda *a, **k: None)
    monkeypatch.setattr(sno2, "folds", lambda t, seed: [])
    monkeypatch.setattr(sno2, "aoa_fit", lambda t, m, fl: {})
    monkeypatch.setattr(sno2, "aoa_apply", lambda fit, X: (np.zeros(len(X)), np.ones(len(X), "int8")))
    p = sno2.main(["predict", "--data", str(fake_data), "--tempo", str(tempo), "--out", str(out),
                   "--bbox", "29.95,-90.30,29.96,-90.28", "--start", "2024-01-01",
                   "--end", "2024-01-03", "--workers", "1", "--chunk", "2"]
                  + (["--results", str(res)] if own_results else []))
    with netCDF4.Dataset(p) as ds:
        x = np.ma.filled(ds["no2_dmax"][:], np.nan)
        ht = ds["has_tempo"][:]
        assert x.shape == (3, win["i1"] - win["i0"] + 1, win["j1"] - win["j0"] + 1)
        assert np.isfinite(x).all()
        assert ht[0].all() and not ht[1].any()         # scans on day 1; none on day 2
        assert (ds["n_days"][:] == 3).all() and ds.tier == "published method"
        assert json.loads(ds.local_check)[0]["site"] == "22-051-1001"
        d = ds["dist_monitor_km"][:]                    # Kenner's cell centre is 30.045 N
        assert ((d > 9) & (d < 12)).all()


MODIS_X0, MODIS_Y0, MODIS_CS = -20015109.354, 10007554.677, 231.656358264


def fake_vcf_subset(la, lo, km_ns, km_ew):
    """The ORNL API's geometry: the global sinusoidal pixel holding the point, plus
    floor(km * 1000 / 250) pixels each side, 250 m being the product's nominal resolution
    (matches probes of 1, 3, 34 and 51 km: 9, 25, 273 and 409 pixels)."""
    import math
    import numpy as np
    x = sno2.MODIS_R * math.radians(lo) * math.cos(math.radians(la))
    y = sno2.MODIS_R * math.radians(la)
    col = math.floor((x - MODIS_X0) / MODIS_CS)
    row = math.floor((MODIS_Y0 - y) / MODIS_CS)
    kx, ky = math.floor(km_ew * 1000 / 250), math.floor(km_ns * 1000 / 250)
    nr, nc = 2 * ky + 1, 2 * kx + 1
    return {"xllcorner": MODIS_X0 + (col - kx) * MODIS_CS,
            "yllcorner": MODIS_Y0 - (row + ky + 1) * MODIS_CS, "cellsize": MODIS_CS,
            "nrows": nr, "ncols": nc, "subset": [{"data": list(np.full(nr * nc, 50.0))}]}


def test_fake_vcf_matches_probe():
    g = fake_vcf_subset(30.045, -90.275, 1, 1)
    assert abs(g["xllcorner"] - float(VCF_1KM["xllcorner"])) < 0.1        # API rounds to cm
    assert abs(g["yllcorner"] - float(VCF_1KM["yllcorner"])) < 0.1 and g["nrows"] == 9


def test_vcf_request_covers_st_charles_window():
    win = sno2._window(104, 829, 160, 878, None, "st_charles_extent")
    la, lo, km_ns, km_ew = sno2.vcf_request(win)
    sub = fake_vcf_subset(la, lo, km_ns, km_ew)
    for i, j in win["cells"]:
        assert sno2.vcf_cell_from_subset(sub, *sno2.cell_centre(i, j)) == 50.0
    assert max(km_ns, km_ew) <= 100
