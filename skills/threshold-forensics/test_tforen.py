import csv
import math
import zipfile

import numpy as np
import pytest
from scipy.integrate import quad

import tforen as t

TH = (math.log(1.6), math.log(2.5), 0.2, 0.3)


def test_gb2_density_integrates_to_cdf():
    for x in (0.5, 5.0, 40.0):
        area = quad(lambda v: math.exp(t.gb2_logpdf(v, TH)), 0, x)[0]
        assert area == pytest.approx(float(t.gb2_cdf(x, TH)), abs=1e-6)


def test_gb2_draws_follow_cdf():
    x = t.gb2_draw(200_000, TH, np.random.default_rng(0))
    for q in (1.0, 5.0, 15.0):
        assert (x < q).mean() == pytest.approx(float(t.gb2_cdf(q, TH)), abs=0.005)


def test_measures_by_hand():
    # Lower edge belongs to the interval, upper edge does not.
    cells = np.array([1.0, 1.2, 4.5, 5.0, 5.5])
    w = np.array([1.0, 1.0, 2.0, 4.0, 2.0])
    m = t.measures(cells, w, TH, (5.0, (3.5, 7.5), (1,)), 0.5)
    model = float(t.gb2_cdf(5.5, TH) - t.gb2_cdf(4.5, TH))
    assert m["observed_interval"] == pytest.approx(0.6)
    assert m["at_threshold"] == pytest.approx(0.4)
    assert m["eta_s"] == pytest.approx(0.4 - 0.5 * model)


def test_empty_comparison_interval_is_left_out():
    cells, w = np.array([1.0, 1.2, 5.0]), np.ones(3)
    a = t.measures(cells, w, TH, (5.0, (3.5, 7.5), (1, 9)), 0.5)
    b = t.measures(cells, w, TH, (5.0, (3.5, 7.5), (1,)), 0.5)
    assert a["eta_s"] == b["eta_s"]


def test_snap_keeps_values_on_their_side_of_every_edge():
    x = t.gb2_draw(50_000, TH, np.random.default_rng(1))
    s = t.snap(x)
    for e in [k / 2 for k in range(1, 42)]:
        assert ((x < e) == (s < e)).all()
        assert not np.any(s == e)


def test_recovers_shift_and_ignores_rounding():
    shifted = [t.simulate_once((TH, 0.1, 0.05, 15000, 50, i)) for i in range(4)]
    quiet = [t.simulate_once((TH, 0.1, 0.0, 15000, 50, i)) for i in range(4)]
    assert np.mean([g[1] for g in shifted]) == pytest.approx(shifted[0][0], abs=0.004)
    assert abs(np.mean([g[1] for g in quiet])) < 0.002


def write(path, header, data):
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows([header, *data])


def test_load_filters(tmp_path):
    write(tmp_path / t.MEMBERS[1], ["PWSID", "PWS_ACTIVITY_CODE", "PWS_DEACTIVATION_DATE", "POPULATION_SERVED_COUNT"],
          [["LA1", "A", "", "3300"], ["LA2", "I", "05/01/2023", "100"], ["AL3", "A", "", "3301"]])
    h = ["PWSID", "SAMPLE_ID", "SAMPLING_START_DATE", "SAMPLE_FIRST_REPORTED_DATE", "CONTAMINANT_CODE",
         "RESULT_SIGN_CODE", "SAMPLE_MEASURE", "UNIT_OF_MEASURE"]
    write(tmp_path / t.MEMBERS[0], h, [
        ["LA1", "a", "12/31/2015", "03/01/2020", "PB90", "", "0.005", "mg/L"],
        ["LA1", "a", "12/31/2015", "03/01/2020", "PB90", "", "0.005", "mg/L"],
        ["LA1", "b", "01/01/2016", "03/01/2020", "PB90", "", "0", "mg/L"],
        ["LA1", "c", "01/01/2016", "03/01/2020", "CU90", "", "1.4", "mg/L"],
        ["LA2", "d", "01/01/2016", "03/01/2020", "PB90", "", "0.005", "mg/L"],
        ["AL3", "e", "2016-01-01", "03/01/2022", "PB90", "", "0.015", "mg/L"],
        ["AL3", "f", "2016-01-01", "03/01/2020", "PB90", "<", "0.002", "mg/L"]])
    d = t.load_lcr(str(tmp_path))
    assert list(d["x"]) == [5.0, 15.0] and list(d["year"]) == [2015, 2016]
    assert d["dropped"]["duplicate"] == 1 and d["dropped"]["zero or non-detect"] == 2
    assert t.pick(d, "small").tolist() == [True, False] and t.pick(d, exclude="AL").tolist() == [True, False]
    old = t.load_lcr(str(tmp_path), 2021)
    assert sorted(old["pws"]) == ["LA1", "LA2"] and old["dropped"]["received later"] == 1


def test_renamed_column_stops(tmp_path):
    write(tmp_path / t.MEMBERS[1], ["PWSID", "ACTIVITY"], [["LA1", "A"]])
    with pytest.raises(t.Stop) as e:
        t.load_lcr(str(tmp_path))
    assert e.value.code == t.EXIT_INCOMPLETE


def test_range_file_reads_one_member(tmp_path, monkeypatch):
    z = tmp_path / "a.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        f.writestr("big.csv", "x" * 100_000)
        f.writestr("small.csv", "a,b\n1,2\n")
    blob = z.read_bytes()

    class Resp:
        status = 206

        def __init__(self, body):
            self.body, self.headers = body, {"Content-Length": str(len(blob))}

        def read(self):
            return self.body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

    def fake(req, timeout=0):
        if req.get_method() == "HEAD":
            return Resp(b"")
        lo, hi = req.get_header("Range")[6:].split("-")
        return Resp(blob[int(lo):int(hi) + 1])

    monkeypatch.setattr(t.urllib.request, "urlopen", fake)
    assert zipfile.ZipFile(t.RangeFile("http://x")).read("small.csv") == b"a,b\n1,2\n"


@pytest.mark.parametrize("extra", [["--window", "0.0046", "0.0075", "--points", "0.001"],
                                   ["--window", "0.0035", "0.0075", "--points", "0.007"]])
def test_bad_windows_are_refused(tmp_path, extra):
    write(tmp_path / "v.csv", ["v"], [["0.005"]] * 600)
    assert t.main(["test", "--csv", str(tmp_path / "v.csv"), "--value-col", "v", "--threshold", "0.005",
                   "--unit", "0.001", *extra]) == t.EXIT_USAGE


def test_csv_in_other_units_matches_direct_run(tmp_path):
    x = t.gb2_draw(4000, TH, np.random.default_rng(3))
    x = np.where(np.arange(4000) % 5 == 0, np.maximum(np.floor(x + 0.5), 1), x)
    write(tmp_path / "v.csv", ["v"], [[repr(float(v) / 1000)] for v in x])
    a = t.cmd_test(t.argparse.Namespace(csv=str(tmp_path / "v.csv"), value_col="v", cluster_col=None, threshold=0.005,
                                        unit=0.001, window=[0.0035, 0.0075],
                                        points=[0.001, 0.002, 0.003, 0.008, 0.009], boot=50, out=None))
    b = t.analyse(x, np.arange(4000), t.LCR[:1], 0.5, 50)
    assert a["thresholds"][0]["eta_s"] == pytest.approx(b["thresholds"][0]["eta_s"], abs=1e-6)


def test_state_that_rounds_everywhere_is_not_singled_out(capsys):
    x = np.concatenate([np.repeat([1.0, 2.0, 5.0], 40), np.repeat([1.1, 2.2, 5.2], 10)])
    d = {"x": np.tile(x, 2), "year": np.full(300, 2018), "pop": np.full(300, 100),
         "state": np.repeat(["LA", "TX"], 150)}
    assert t.place_state(d, "LA", (2016, 2020))["small"]["reading"] == "not distinguishable"
    d["x"][:150] = np.concatenate([np.repeat([1.0, 2.0], 10), np.repeat(5.0, 50), np.repeat([1.1, 2.2], 40)])
    assert t.place_state(d, "LA", (2016, 2020))["small"]["reading"] == "higher at the threshold"
    d["x"][:150] = np.repeat([1.0, 2.0, 5.0], 50)
    assert t.place_state(d, "LA", (2016, 2020))["small"]["reading"].startswith("CANNOT TELL")


def test_tier_covers_only_what_was_checked():
    assert t.tier((2011, 2015)) == t.tier((2016, 2020)) == "published method"
    assert t.tier((2021, 2025)) == t.tier((2011, 2015), "AL") == t.tier() == "exploratory"
