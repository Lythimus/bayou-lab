"""Tests for no2-exposure. `-m net` calls Census services."""
import math

import numpy as np
import pandas as pd
import pytest

import no2x

ATTRS = {"tier": "published method", "pass_rule_date": "2026-12-10", "config": "S",
         "caveat": "Modeled estimate, not a measurement.", "camra": "CAMRA lead.",
         "attribution": "AlphaEarth etc."}


def write_grid(path, mean, daily=None, attrs=ATTRS, lat0=29.90, lon0=-90.50, res=0.01,
               aoa=None, in_polygon=None, dates=None):
    """A grid in surface-no2 predict's format: lat/lon are cell centres, ascending."""
    import datetime as dt
    import netCDF4
    ny, nx = mean.shape
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("lat", ny)
        ds.createDimension("lon", nx)
        ds.createVariable("lat", "f8", ("lat",))[:] = lat0 + res * (np.arange(ny) + 0.5)
        ds.createVariable("lon", "f8", ("lon",))[:] = lon0 + res * (np.arange(nx) + 0.5)
        ds.createVariable("mean", "f4", ("lat", "lon"))[:] = mean
        ds.createVariable("p90", "f4", ("lat", "lon"))[:] = mean * 1.5
        ds.createVariable("aoa", "i1", ("lat", "lon"))[:] = np.ones((ny, nx)) if aoa is None else aoa
        ds.createVariable("in_polygon", "i1", ("lat", "lon"))[:] = (
            np.ones((ny, nx)) if in_polygon is None else in_polygon)
        ds.createVariable("dist_monitor_km", "f4", ("lat", "lon"))[:] = np.full((ny, nx), 12.0)
        if daily is not None:
            nt = daily.shape[0]
            dates = dates or [dt.date(2024, 1, 1) + dt.timedelta(days=k) for k in range(nt)]
            ds.createDimension("time", nt)
            t = ds.createVariable("time", "i4", ("time",))
            t[:] = [(d - dt.date(1970, 1, 1)).days for d in dates]
            t.units = "days since 1970-01-01"
            ds.createVariable("no2_dmax", "f4", ("time", "lat", "lon"))[:] = daily
        for k, v in attrs.items():
            ds.setncattr(k, v)
        ds.setncattr("grid_resolution_deg", res)
    return path


MEAN = np.array([[10.0, 20.0, 30.0], [11.0, 21.0, 31.0], [12.0, 22.0, 32.0]])


def cell_pt(i, j, lat0=29.90, lon0=-90.50, res=0.01):
    return lat0 + res * (i + 0.5), lon0 + res * (j + 0.5)


def blocks6():
    """Six blocks: three in block group ...1 (cells (0,0), (0,1), (1,1)), three in ...2."""
    rows = []
    for k, (i, j, pop) in enumerate([(0, 0, 100), (0, 1, 50), (1, 1, 50),
                                     (2, 2, 200), (2, 1, 0), (1, 2, 100)]):
        la, lo = cell_pt(i, j)
        bg = "220890601001" if k < 3 else "220890601002"
        rows.append({"geoid": f"{bg}{k:03d}", "pop": pop, "lat": la, "lon": lo})
    return pd.DataFrame(rows)


def acs2():
    return no2x.acs_parse([
        {"GEO_ID": "1500000US220890601001", "B03002_001E": "200", "B03002_003E": "120",
         "B03002_004E": "60", "B03002_006E": "0", "B03002_012E": "20", "C17002_001E": "200",
         **{f"C17002_00{k}E": "10" for k in range(2, 8)}, "B01001_003E": "5",
         "B01001_027E": "5", **{f"B01001_0{k}E": "2" for k in (20, 21, 22, 23, 24, 25)},
         **{f"B01001_0{k}E": "2" for k in (44, 45, 46, 47, 48, 49)}},
        {"GEO_ID": "1500000US220890601002", "B03002_001E": "300", "B03002_003E": "30",
         "B03002_004E": "250", "B03002_006E": "0", "B03002_012E": "20", "C17002_001E": "-666666666",
         **{f"C17002_00{k}E": "5" for k in range(2, 8)}, "B01001_003E": "10",
         "B01001_027E": "10", **{f"B01001_0{k}E": "1" for k in (20, 21, 22, 23, 24, 25)},
         **{f"B01001_0{k}E": "1" for k in (44, 45, 46, 47, 48, 49)}},
    ], year=2024)


def svi1():
    return pd.DataFrame([{"tract": "22089060100", "RPL_THEMES": 0.8, "RPL_THEME1": 0.7,
                          "RPL_THEME2": 0.6, "RPL_THEME3": 0.9, "RPL_THEME4": 0.5}])


def test_bg_weighted_mean(tmp_path):
    g = no2x.read_grid(write_grid(tmp_path / "g.nc", MEAN), need_daily=False)
    bg, tract, parish, groups = no2x.areas(g, blocks6(), acs2(), svi1())
    b = bg.set_index("geoid")
    assert b.loc["220890601001", "pop"] == 200
    assert math.isclose(b.loc["220890601001", "no2_mean"], (100 * 10 + 50 * 20 + 50 * 21) / 200)
    assert math.isclose(b.loc["220890601002", "no2_mean"], (200 * 32 + 100 * 31) / 300)
    assert math.isclose(b.loc["220890601002", "no2_p90"], 1.5 * (200 * 32 + 100 * 31) / 300, rel_tol=1e-6)
    assert math.isclose(b.loc["220890601001", "share_black_nh"], 60 / 200)
    assert tract.iloc[0]["RPL_THEMES"] == 0.8


def test_aggregation_consistent(tmp_path):
    g = no2x.read_grid(write_grid(tmp_path / "g.nc", MEAN), need_daily=False)
    bg, tract, parish, groups = no2x.areas(g, blocks6(), acs2(), svi1())
    assert parish["pop"] == 500
    want = (100 * 10 + 50 * 20 + 50 * 21 + 200 * 32 + 100 * 31) / 500
    assert math.isclose(parish["no2_mean"], want, rel_tol=1e-12)
    assert math.isclose((bg["no2_mean"] * bg["pop"]).sum() / bg["pop"].sum(), want, rel_tol=1e-12)
    gr = groups.set_index("group")
    assert math.isclose(gr.loc["black_nh", "no2_mean"],
                        (60 * bg.iloc[0]["no2_mean"] + 250 * bg.iloc[1]["no2_mean"]) / 310)


def test_block_outside_grid_aborts(tmp_path):
    g = no2x.read_grid(write_grid(tmp_path / "g.nc", MEAN), need_daily=False)
    b = blocks6()
    b.loc[0, "lat"] = 29.80                       # south of the grid, populated
    with pytest.raises(SystemExit, match=b.loc[0, "geoid"]):
        no2x.areas(g, b, acs2(), svi1())
    b = blocks6()
    b.loc[4, "lat"] = 29.80                       # unpopulated block outside: ignored
    no2x.areas(g, b, acs2(), svi1())


def test_block_just_inside_cell_edge(tmp_path):
    g = no2x.read_grid(write_grid(tmp_path / "g.nc", MEAN), need_daily=False)
    assert no2x.cell_of(g, 29.90 + 1e-9, -90.50 + 1e-9) == (0, 0)
    assert no2x.cell_of(g, 29.91 + 1e-9, -90.48 + 1e-9) == (1, 2)
    assert no2x.cell_of(g, 29.91 - 1e-9, -90.48 - 1e-9) == (0, 1)


def test_acs_sentinel_nan(tmp_path):
    a = acs2().set_index("geoid")
    assert math.isnan(a.loc["220890601002", "pov_universe"])
    assert a.loc["220890601001", "below_2x"] == 60
    assert a.loc["220890601001", "age65plus"] == 24 and a.loc["220890601001", "under5"] == 10
    assert a.loc["220890601001", "other"] == 200 - 120 - 60 - 0 - 20
    g = no2x.read_grid(write_grid(tmp_path / "g.nc", MEAN), need_daily=False)
    bg, *_ = no2x.areas(g, blocks6(), acs2(), svi1())
    assert math.isnan(bg.set_index("geoid").loc["220890601002", "share_below_2x"])


def test_grid_missing_attrs_refused(tmp_path):
    attrs = {k: v for k, v in ATTRS.items() if k != "tier"}
    with pytest.raises(SystemExit, match="tier"):
        no2x.read_grid(write_grid(tmp_path / "g.nc", MEAN, attrs=attrs), need_daily=False)


def test_grid_without_daily_refused_for_siting(tmp_path):
    with pytest.raises(SystemExit, match="no2_dmax"):
        no2x.read_grid(write_grid(tmp_path / "g.nc", MEAN), need_daily=True)


def test_read_grid_fields(tmp_path):
    inp = np.array([[1, 1, 0], [1, 1, 0], [1, 0, 0]])
    g = no2x.read_grid(write_grid(tmp_path / "g.nc", MEAN, daily=np.stack([MEAN, MEAN + 1]),
                                  in_polygon=inp), need_daily=True)
    assert g["daily"].shape == (2, 3, 3) and g["dates"][1].isoformat() == "2024-01-02"
    assert (g["in_polygon"] == inp).all() and g["attrs"]["tier"] == "published method"
    assert math.isclose(g["res"], 0.01) and math.isclose(g["lat0"], 29.90)


def test_when_top_days(tmp_path):
    daily = np.stack([MEAN, MEAN + 5, MEAN - 5])
    g = no2x.read_grid(write_grid(tmp_path / "g.nc", MEAN, daily=daily), need_daily=True)
    bg, tract, parish, groups = no2x.areas(g, blocks6(), acs2(), svi1())
    when = parish["when"]
    first = when[when["geoid"] == "220890601001"].sort_values("rank")
    assert first.iloc[0]["date"] == "2024-01-02"
    assert math.isclose(first.iloc[0]["no2"], (100 * 15 + 50 * 25 + 50 * 26) / 200)


@pytest.mark.net
def test_census_blocks_st_charles(tmp_path):
    b = no2x.census_blocks("LA", "St. Charles", tmp_path)
    assert b["pop"].sum() == 52549 and len(b) == 1254


# ---------------------------------------------------------------- fenceline

FAC_LAT, FAC_LON = 30.00, -90.40
BIG = np.add.outer(np.arange(40.0), np.arange(40.0))        # 40 x 40 cells, 29.80-30.20 N


def big_grid(tmp_path):
    return no2x.read_grid(write_grid(tmp_path / "big.nc", BIG, lat0=29.80, lon0=-90.60),
                          need_daily=False)


def square(lat0=29.85, lat1=30.15, lon0=-90.55, lon1=-90.25):
    return {"type": "Polygon", "coordinates": [[[lon0, lat0], [lon1, lat0], [lon1, lat1],
                                                [lon0, lat1], [lon0, lat0]]]}


def fac_df(rows):
    return pd.DataFrame([dict({"name": "Plant", "id": "1", "year": 2023, "units": "tons"}, **r)
                         for r in rows])


def ring_blocks():
    km = [1.0, 3.0, 6.0]
    return pd.DataFrame({"geoid": [f"22089060100100{k}" for k in range(3)], "pop": [10, 20, 30],
                         "lat": [FAC_LAT + d / 111.195 for d in km], "lon": [FAC_LON] * 3})


def test_ring_assignment(tmp_path):
    fac = fac_df([{"lat": FAC_LAT, "lon": FAC_LON, "nox_tpy": 500.0}])
    r = no2x.fenceline(big_grid(tmp_path), ring_blocks(), acs2(), fac, square()).set_index("ring")
    assert list(r.index) == ["0-1 mi", "1-3 mi", "rest of parish"]
    assert (r["pop"] == [10, 20, 30]).all()
    assert r.loc["0-1 mi", "facilities"] == 1


def test_outside_parish_facility_counts():
    # The square's east edge is -90.25; 2 km and 6 km east of it at 30.0 N.
    dlon = lambda km: km / (111.32 * math.cos(math.radians(30.0)))
    fac = fac_df([{"lat": 30.0, "lon": -90.25 + dlon(2.0), "nox_tpy": 500.0, "id": "a"},
                  {"lat": 30.0, "lon": -90.25 + dlon(6.0), "nox_tpy": 500.0, "id": "b"}])
    q = no2x.qualifying(fac, square())
    assert list(q["id"]) == ["a"]
    assert 1900 < q.iloc[0]["dist_to_parish_m"] < 2100


def test_below_threshold_ignored():
    fac = fac_df([{"lat": 30.0, "lon": -90.4, "nox_tpy": 99.9, "id": "a"},
                  {"lat": 30.0, "lon": -90.4, "nox_tpy": 100.0, "id": "b"}])
    assert list(no2x.qualifying(fac, square())["id"]) == ["b"]


def test_bad_facility_rows(tmp_path):
    p = tmp_path / "f.csv"
    p.write_text("name,id,lat,lon,nox_tpy,year,units\nGood,1,30.0,-90.4,150,2023,tons\n"
                 "NoLat,2,,-90.4,150,2023,tons\n")
    with pytest.raises(SystemExit, match="NoLat"):
        no2x.read_facilities(p)
    p.write_text("name,id,lat,lon,nox_tpy,year,units\nPounds,3,30.0,-90.4,300000,2023,lb\n")
    with pytest.raises(SystemExit, match="Pounds"):
        no2x.read_facilities(p)
    p.write_text("name,id,lat,lon,nox_tpy,year,units\nBlankNox,4,30.0,-90.4,,2023,tons\n")
    with pytest.raises(SystemExit, match="BlankNox"):
        no2x.read_facilities(p)
    p.write_text("name,id,lat,lon,nox_tpy,year,units\nGood,1,30.0,-90.4,150,2023,tons\n")
    assert no2x.read_facilities(p).iloc[0]["nox_tpy"] == 150.0


# ---------------------------------------------------------------- siting

def low_rank_field(days=200, cells=50, modes=3, seed=0):
    rng = np.random.default_rng(seed)
    return 20 + rng.normal(size=(days, modes)) @ rng.normal(size=(modes, cells))


def test_qr_exact_low_rank():
    X = low_rank_field()
    picks = no2x.qr_sites(X[:150], 3, [], np.ones(50, bool))
    assert len(picks) == 3 and len(set(picks)) == 3
    mean, Psi = no2x.pod(X[:150], 3)
    rec = no2x.reconstruct(Psi, mean, picks, X[150:])
    assert np.sqrt(np.mean((rec - X[150:]) ** 2)) < 1e-8


def test_fixed_included_not_repicked():
    X = low_rank_field()
    picks = no2x.qr_sites(X[:150], 2, [5], np.ones(50, bool))
    assert len(picks) == 2 and 5 not in picks
    mean, Psi = no2x.pod(X[:150], 3)
    rec = no2x.reconstruct(Psi, mean, [5] + picks, X[150:])
    assert np.sqrt(np.mean((rec - X[150:]) ** 2)) < 1e-8      # fixed + picks still exact


def test_noncandidate_never_picked():
    X = low_rank_field()
    first = no2x.qr_sites(X[:150], 3, [], np.ones(50, bool))
    cand = np.ones(50, bool)
    cand[first] = False
    picks = no2x.qr_sites(X[:150], 3, [], cand)
    assert not set(picks) & set(first) and all(cand[p] for p in picks)


def test_pass_rule_logic():
    rnd = [0.5] * 5 + [1.0] * 95                   # median 1.0
    assert no2x.pass_rule(0.79, rnd)["pass"]
    assert no2x.pass_rule(0.79, rnd)["n_beaten"] == 95
    assert not no2x.pass_rule(0.81, rnd)["pass"]
    rnd94 = [0.5] * 6 + [1.0] * 94
    assert not no2x.pass_rule(0.79, rnd94)["pass"]


def test_siting_test_splits_at_2025():
    import datetime as dt
    X = low_rank_field(days=200)
    dates = [dt.date(2024, 7, 1) + dt.timedelta(days=k) for k in range(200)]
    r = no2x.siting_test(X, dates, np.ones(50, bool), [], 3)
    n_train = sum(d < dt.date(2025, 1, 1) for d in dates)
    assert r["train_days"] == n_train and r["test_days"] == 200 - n_train
    assert len(r["random_rmse"]) == 100 and isinstance(r["pass"], bool)
    assert r["picks_rmse"] < 1e-8


def test_siting_needs_2025_days():
    import datetime as dt
    X = low_rank_field(days=50)
    dates = [dt.date(2024, 1, 1) + dt.timedelta(days=k) for k in range(50)]
    with pytest.raises(SystemExit, match="2025"):
        no2x.siting_test(X, dates, np.ones(50, bool), [], 3)


def test_siting_cli_outputs(tmp_path, monkeypatch):
    import datetime as dt
    import json
    rng = np.random.default_rng(1)
    ny = nx = 6
    days = 300
    dates = [dt.date(2024, 7, 1) + dt.timedelta(days=k) for k in range(days)]
    daily = (20 + rng.normal(size=(days, 3)) @ rng.normal(size=(3, ny * nx))
             + 0.1 * rng.normal(size=(days, ny * nx))).reshape(days, ny, nx)
    inp = np.ones((ny, nx), int)
    inp[:, 5] = 0                                       # margin column
    grid = write_grid(tmp_path / "g.nc", daily.mean(axis=0), daily=daily, in_polygon=inp,
                      dates=dates)
    blocks = pd.DataFrame([{"geoid": f"2208906010010{k:02d}", "pop": 10,
                            "lat": cell_pt(i, j)[0], "lon": cell_pt(i, j)[1]}
                           for k, (i, j) in enumerate((i, j) for i in range(ny) for j in range(4))])
    monkeypatch.setattr(no2x, "census_blocks", lambda *a: blocks)
    ex = tmp_path / "existing.csv"
    la, lo = cell_pt(2, 4)                              # inside the field, unpopulated
    ex.write_text(f"site,lat,lon\nM1,{la},{lo}\n")
    out = tmp_path / "out"
    no2x.main(["siting", "--grid", str(grid), "--parish", "X", "--state", "LA", "--existing",
               str(ex), "--n", "3", "--out", str(out), "--cache", str(tmp_path)])
    s = pd.read_csv(out / "siting.csv", comment="#")
    assert list(s["rank"]) == [1, 2, 3] and (s["population"] > 0).all()
    head = (out / "siting.csv").read_text().splitlines()[0]
    assert head.startswith("# ") and ("tier: published method" in head or "UNVALIDATED" in head)
    r = json.loads((out / "siting_test.json").read_text())
    assert r["fixed"] and isinstance(r["pass"], bool) and len(r["random_rmse"]) == 100
    z = np.load(out / "field_for_mrdmdcc.npz")
    assert z["X"].shape == (days, ny * 5) and len(z["dates"]) == days


# ---------------------------------------------------------------- report

def full_run(tmp_path, monkeypatch, siting_pass):
    import datetime as dt
    rng = np.random.default_rng(2)
    days = 300
    dates = [dt.date(2024, 7, 1) + dt.timedelta(days=k) for k in range(days)]
    daily = (20 + rng.normal(size=(days, 3)) @ rng.normal(size=(3, 9))).reshape(days, 3, 3)
    attrs = dict(ATTRS, local_check='[{"site": "22-051-1001", "km_from_window": 0.0, '
                                    '"rmse": 6.1, "bias": -0.4, "seeds": {"1": {}}}]')
    grid = write_grid(tmp_path / "g.nc", daily.mean(axis=0), daily=daily, dates=dates, attrs=attrs)
    monkeypatch.setattr(no2x, "census_blocks", lambda *a: blocks6())
    monkeypatch.setattr(no2x, "acs_block_groups", lambda *a: acs2())
    monkeypatch.setattr(no2x, "tract_svi", lambda *a: svi1())
    monkeypatch.setattr(no2x, "parish_info", lambda *a: {"polygon": square(29.85, 30.0, -90.55, -90.40)})
    real = no2x.pass_rule
    monkeypatch.setattr(no2x, "pass_rule", lambda p, r: dict(real(p, r), **{"pass": siting_pass}))
    fac = tmp_path / "fac.csv"
    la, lo = cell_pt(1, 1)
    fac.write_text(f"name,id,lat,lon,nox_tpy,year,units\nPlant,1,{la},{lo},250,2023,tons\n")
    ex = tmp_path / "ex.csv"
    ex.write_text("site,lat,lon\nK,30.04,-90.27\n")
    out = tmp_path / "out"
    common = ["--grid", str(grid), "--parish", "St. Charles", "--state", "LA", "--out", str(out),
              "--cache", str(tmp_path)]
    no2x.main(["areas"] + common)
    no2x.main(["fenceline", "--facilities", str(fac)] + common)
    no2x.main(["siting", "--existing", str(ex), "--n", "2"] + common)
    no2x.main(["report", "--dir", str(out)])
    return (out / "report.md").read_text()


def test_report_leads_with_tier(tmp_path, monkeypatch):
    md = full_run(tmp_path, monkeypatch, siting_pass=False)
    lines = [x for x in md.splitlines() if x.strip()]
    assert lines[0].startswith("# ")
    assert "published method" in lines[1]
    k_unval = md.index("UNVALIDATED: siting pass rule failed")
    k_table = md.index("| rank |")
    assert k_unval < k_table
    for s in ("not a measurement", "CAMRA", "satellite-nox", "source-apportionment",
              "not a statement of where NO2 is highest", "22-051-1001", "0-1 mi"):
        assert s in md, s


def test_report_siting_pass_has_no_unvalidated(tmp_path, monkeypatch):
    md = full_run(tmp_path, monkeypatch, siting_pass=True)
    assert "UNVALIDATED" not in md


def test_svi_failure_stops(tmp_path, monkeypatch):
    import subprocess
    monkeypatch.setattr(no2x, "parish_info", lambda *a: {"geoid": "22089", "state": "22", "county": "089"})
    monkeypatch.setattr(no2x, "arcgis_all", lambda *a: [{"GEOID": "22089060100", "INTPTLAT": "30.0",
                                                          "INTPTLON": "-90.4"}])
    monkeypatch.setattr(no2x, "bayou_root", lambda: str(tmp_path))
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(
        a, 2, stdout='{"status": "source_failed", "error": "timeout"}', stderr=""))
    with pytest.raises(SystemExit, match="22089060100"):
        no2x.tract_svi("LA", "St. Charles", tmp_path)
    assert not (tmp_path / "svi_22089.csv").exists()
