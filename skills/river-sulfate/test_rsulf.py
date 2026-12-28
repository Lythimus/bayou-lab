"""Offline tests on made-up records. Run through uv with the pins in SKILL.md: python -I test_rsulf.py"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rsulf as r  # noqa: E402


def rec(**k):
    d = dict(org="LADEQWPD_WQX", type="Sample-Routine", date="2010-01-05", site="S1", cond=None, val="10",
             unit="mg/L", frac="Total", spec=None, pcode=None, lim=None, limunit=None)
    d.update(k)
    return d


def clean(*rows):
    return r.clean(pd.DataFrame(list(rows)))


class Clean(unittest.TestCase):
    def test_units_become_mg_per_l_as_sulfate(self):
        c = clean(rec(site="a", unit="ppm"), rec(site="b", unit="ug/l", val="10000"), rec(site="c", spec="as S"),
                  rec(site="d", unit="ueq/L"), rec(site="e", unit="mg/l as S"))
        got = dict(zip(c.site, c.high))
        self.assertEqual(set(got), {"a", "b", "c", "e"})
        self.assertAlmostEqual(got["b"], 10)
        self.assertAlmostEqual(got["c"], 29.96, 2)
        self.assertAlmostEqual(got["e"], 29.96, 2)

    def test_quality_control_blank_and_blind_samples_are_dropped(self):
        c = clean(rec(type="Quality Control Sample-Field Replicate"), rec(type="Quality Control Sample-Field Blank"))
        self.assertEqual(len(c), 0)

    def test_usgs_keeps_only_sulfate_parameter_codes(self):
        c = clean(rec(org="USGS-LA", site="a", pcode="00945"), rec(org="USGS", site="b", pcode="99890"))
        self.assertEqual(list(c.site), ["a"])

    def test_one_value_per_day_prefers_dissolved_then_detected_then_median(self):
        c = clean(rec(val="50", frac="Total"), rec(val="10", frac="Dissolved"), rec(val="14", frac="Filtered field and/or lab"),
                  rec(val=None, cond="Not Detected", lim="5", limunit="mg/L", frac="Dissolved"))
        self.assertEqual(len(c), 1)
        self.assertEqual((c.low[0], c.high[0], bool(c.detected[0])), (12, 12, True))

    def test_non_detect_spans_zero_to_its_limit(self):
        c = clean(rec(val=None, cond="Not Detected", lim="5", limunit="ppm"))
        self.assertEqual((c.low[0], c.high[0], bool(c.detected[0])), (0, 5, False))

    def test_zero_limit_and_zero_value_take_first_positive_limit_and_no_limit_is_dropped(self):
        c = clean(rec(site="a", date="2004-05-01", val=None, cond="Not Detected", lim="0.00", limunit="ppm"),
                  rec(site="b", date="2005-05-01", val="0"),
                  rec(site="c", date="2006-05-01", val=None, cond="Not Detected", lim="1.30", limunit="ppm"),
                  rec(site="c", date="2011-05-01", val=None, cond="Not Detected", lim="1.00", limunit="ppm"),
                  rec(site="d", date="2012-05-01", val=None, cond="Not Detected"))
        got = {(s, h) for s, h in zip(c.site, c.high)}
        self.assertEqual(got, {("a", 1.3), ("b", 1.3), ("c", 1.3), ("c", 1.0)})
        self.assertFalse(c.detected.any())


class Flow(unittest.TestCase):
    def test_short_gaps_are_filled_on_a_log_scale_and_long_ones_kept(self):
        d = pd.date_range("2010-01-01", periods=40)
        q = pd.Series(100.0, d)
        q.iloc[4] = 400.0
        q = q.drop(d[3]).drop(d[10:18])
        f = r.fill_gaps(q)
        self.assertAlmostEqual(f[d[3]], 200)
        self.assertEqual(len(f), 32)

    def test_nwis_rdb(self):
        t = ("# c\nagency_cd\tsite_no\tdatetime\t1_00060_00003\t1_00060_00003_cd\n5s\t15s\t20d\t14n\t10s\n"
             "USGS\t1\t2010-01-01\t12\tA\nUSGS\t1\t2010-01-02\t\tA\nUSGS\t1\t2010-01-03\tIce\tA\n")
        self.assertEqual(r.parse_rdb(t).to_dict(), {pd.Timestamp("2010-01-01"): 12.0})


class SeaSalt(unittest.TestCase):
    def test_excess_and_interval(self):
        x = r.sea_salt(pd.DataFrame({"so4_low": [150.0, 0], "so4_high": [150.0, 5], "cl": [1000.0, 1000]}), 0.05, 0.05)
        self.assertAlmostEqual(x.excess[0], 10)
        half = 1.645 * np.hypot(0.05 * 150, 0.05 * 140)
        self.assertAlmostEqual(x.hi[0] - x.excess[0], half, 2)
        self.assertLess(x.hi[1], 0)
        self.assertLess(x.lo[1], -140)

    def test_relative_error_recovers_a_known_spread(self):
        g = np.random.default_rng(1)
        a, b = 100 * np.exp(g.normal(0, .05, (2, 20000)))
        self.assertAlmostEqual(r.relative_error(a, b), .05, 2)


class Simulate(unittest.TestCase):
    def setUp(self):
        self.d = pd.date_range("2004-10-01", "2024-09-30")
        g = np.random.default_rng(3)
        self.q = pd.Series(np.exp(8 + np.sin(2 * np.pi * self.d.dayofyear / 365.25) + g.normal(0, .3, len(self.d))), self.d)
        i = np.sort(g.choice(len(self.d), 300, replace=False))
        y = np.exp(3 - .4 * (np.log(self.q.values[i]) - 8) + g.normal(0, .2, 300))
        self.s = pd.DataFrame({"date": self.d[i], "low": y, "high": y, "detected": True, "limit": 1.0})

    def test_truth_is_exact_and_series_is_repeatable(self):
        for pct in (0, 25, -25):
            f = r.true_factor(pd.to_datetime(["2006-04-01", "2024-04-01"]), pct)
            self.assertAlmostEqual(f[1] / f[0], 1 + pct / 100, 4)
        f = r.true_factor(pd.to_datetime(["2008-04-01", "2024-04-01"]), 25, 2008)
        self.assertAlmostEqual(f[1] / f[0], 1.25, 4)
        a, b = (r.simulate(self.s, self.q, 25, (20, 1, 1)) for _ in range(2))
        pd.testing.assert_frame_equal(a, b)
        self.assertFalse(np.allclose(a.high, self.s.high))

    def test_values_below_the_limit_are_censored(self):
        s = self.s.assign(limit=1e6)
        a = r.simulate(s, self.q, 0, (20, 0, 0))
        self.assertFalse(a.detected.any())
        self.assertTrue((a.low == 0).all() and (a.high == 1e6).all())

    def test_error_is_correlated_over_days_not_years(self):
        g = np.random.default_rng(0)
        t = np.arange(0, 40000, 1.0)
        e = r.correlated_error(t, g)
        self.assertAlmostEqual(np.corrcoef(e[:-30], e[30:])[0, 1], np.exp(-1), 1)
        self.assertAlmostEqual(e.std(), 1, 1)


class Limits(unittest.TestCase):
    def test_detected_sample_takes_agency_median_for_the_year(self):
        a = pd.DataFrame([rec(date="2010-01-01", lim="4", limunit="mg/L"), rec(date="2010-02-01", lim="4", limunit="mg/L"),
                          rec(date="2010-03-01", lim="50", limunit="mg/L"), rec(date="2012-03-01", lim="1", limunit="mg/L")])
        got = r.limits_in_force(r.clean(a.assign(site="S1")), a)
        self.assertEqual(list(got), [4, 4, 4, 1])


class Scores(unittest.TestCase):
    def test_a(self):
        t = pd.DataFrame({"pub": [10.0] * 10, "pub_lo": [5.0] * 10, "pub_hi": [15.0] * 10,
                          "est": [12.0] * 9 + [-3.0], "lo": [0.0] * 9 + [-9.0], "hi": [20.0] * 9 + [5.0]})
        s = r.score_a(t)
        self.assertEqual(s["pass"], [True, True, True])
        self.assertEqual((s["inside"], s["median_diff"], s["direction"]), (.9, 2, .9))
        self.assertFalse(r.score_a(t.assign(est=-1.0))["pass"][2])

    def test_b(self):
        t = pd.DataFrame({"true": [0] * 14 + [25] * 14 + [-25] * 14})
        t = t.assign(est=t.true + 1.0, lo=t.true - 5.0, hi=t.true + 5.0)
        self.assertEqual(r.score_b(t)["pass"], [True, True, True])
        t.loc[:4, ["lo", "hi"]] = (1.0, 9.0)
        s = r.score_b(t)
        self.assertEqual((s["held"], s["false_alarms"], s["pass"]), (37, 5, [True, False, True]))

    def test_c(self):
        g = np.random.default_rng(0)
        a, b = g.normal(5, 4, 100), g.normal(0, 4, 100)
        s = r.score_c(5, 0, a, b)
        self.assertEqual(s["pass"], [True, True])
        self.assertFalse(r.score_c(50, 0, a + 45, b)["pass"][1])

    def test_missing_runs_are_incomplete_not_a_pass(self):
        t = pd.DataFrame({"true": [0.0] * 42, "est": [0.0] * 41 + [np.nan], "lo": -1.0, "hi": 1.0})
        with self.assertRaises(r.Stop) as c:
            r.score_b(t)
        self.assertEqual(c.exception.code, 5)


class Tier(unittest.TestCase):
    def test_unscored_or_failed_prints_unvalidated(self):
        for v in ({}, {"A": True}, {"A": False, "B": True, "C": True}, {"A": True, "B": False, "C": True}):
            self.assertIn("UNVALIDATED", r.tier("USGS-07373420", v, 0))
        ok = {"A": True, "B": True, "C": True}
        self.assertIn("published method", r.tier("USGS-07373420", ok, 0))
        self.assertIn("published method", r.tier("LADEQWPD_WQX-0055", ok, 0))
        self.assertIn("exploratory", r.tier("LADEQWPD_WQX-0033", ok, 37))
        self.assertIn("UNVALIDATED", r.tier("LADEQWPD_WQX-0055", {**ok, "C": False}, 0))
        self.assertIn("published method", r.tier("USGS-07373420", {**ok, "C": False}, 0))
        self.assertIn("exploratory", r.tier("USGS-99", ok, 0))



class Fetch(unittest.TestCase):
    def test_usgs_sites_also_read_the_newer_service(self):
        got, keep = [], r.curl
        r.curl = lambda url, out: got.append((url, out))
        try:
            for site, n in (("USGS-07374525", 2), ("LADEQWPD_WQX-0051", 1)):
                got.clear()
                r.fetch_samples(site, Path("d"))
                want = [p for c in ("Sulfate", "Chloride") for p in r.sample_files(site, c, Path("d"))]
                self.assertEqual([o for _, o in got], want)
                self.assertEqual(len(want), 2 * n)
                self.assertEqual(sum("/wqx3/" in u for u, _ in got), 2 * (n - 1))
        finally:
            r.curl = keep


if __name__ == "__main__":
    unittest.main()
