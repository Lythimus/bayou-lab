"""Offline tests on made-up records. Run through uv with the pins in SKILL.md: python -I test_vrisk.py"""
import csv
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vrisk as v  # noqa: E402

ROWS = {
    "ICIS_FACILITIES": [{"NPDES_ID": "LA0000001", "FACILITY_NAME": "A", "GEOCODE_LATITUDE": "30", "GEOCODE_LONGITUDE": "-91"},
                        {"NPDES_ID": "TX0000001", "FACILITY_NAME": "T"}],
    "ICIS_PERMITS": [
        {"EXTERNAL_PERMIT_NMBR": "LA0000001", "PERMIT_TYPE_CODE": "NPD", "MAJOR_MINOR_STATUS_FLAG": "N", "EFFECTIVE_DATE": "01/01/2010", "EXPIRATION_DATE": "01/01/2015", "ORIGINAL_ISSUE_DATE": "01/01/2010"},
        {"EXTERNAL_PERMIT_NMBR": "LA0000001", "PERMIT_TYPE_CODE": "NPD", "MAJOR_MINOR_STATUS_FLAG": "M", "EFFECTIVE_DATE": "01/01/2016", "EXPIRATION_DATE": "01/01/2021", "ORIGINAL_ISSUE_DATE": "01/01/2010"},
        {"EXTERNAL_PERMIT_NMBR": "LAG530001", "PERMIT_TYPE_CODE": "GPC", "EFFECTIVE_DATE": "01/01/2012", "TERMINATION_DATE": "01/01/2014"},
        {"EXTERNAL_PERMIT_NMBR": "LAU000001", "PERMIT_TYPE_CODE": "UFT", "EFFECTIVE_DATE": "01/01/2012"},
        {"EXTERNAL_PERMIT_NMBR": "TX0000001", "PERMIT_TYPE_CODE": "NPD", "EFFECTIVE_DATE": "01/01/2012"}],
    "NPDES_SICS": [{"NPDES_ID": "LA0000001", "SIC_CODE": "2911", "PRIMARY_INDICATOR_FLAG": "Y"}],
    "NPDES_INSPECTIONS": [
        {"NPDES_ID": "LA0000001", "ACTUAL_BEGIN_DATE": "03/01/2017", "ACTUAL_END_DATE": "03/02/2017"},
        {"NPDES_ID": "LA0000001", "ACTUAL_BEGIN_DATE": "03/01/2017", "ACTUAL_END_DATE": "03/02/2017"},
        {"NPDES_ID": "LA0000001", "ACTUAL_BEGIN_DATE": "03/01/2018", "ACTUAL_END_DATE": "03/01/2018"},
        {"NPDES_ID": "LAU000001", "ACTUAL_BEGIN_DATE": "03/01/2018", "ACTUAL_END_DATE": "03/01/2018"}],
    "NPDES_SE_VIOLATIONS": [{"NPDES_ID": "LA0000001", "SINGLE_EVENT_VIOLATION_DATE": "03/01/2017"}],
    "NPDES_FORMAL_ENFORCEMENT_ACTIONS": [], "NPDES_INFORMAL_ENFORCEMENT_ACTIONS": [],
    "NPDES_QNCR_HISTORY": [{"NPDES_ID": "LA0000001", "YEARQTR": "20181", "NUME90Q": "3"}],
}


class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name) / "echo"
        d.mkdir()
        for t, (idc, cols) in v.TABLES.items():
            with open(d / f"{t}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, [idc, *cols.split()])
                w.writeheader()
                w.writerows(ROWS[t])
        cls.s = v.State(cls.tmp.name, "LA")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def x(self, date, n="LA0000001"):
        return self.s.features([self.s.ids.get_loc(n)], [v.day(date)]).iloc[0]

    def test_other_states_and_unpermitted_records_are_dropped(self):
        self.assertEqual(sorted(self.s.ids), ["LA0000001", "LAG530001"])

    def test_one_inspection_per_day_and_violation_on_either_date(self):
        self.assertEqual(self.s.insp.fail.tolist(), [True, False])

    def test_an_inspection_never_sees_its_own_outcome(self):
        first = self.s.insp.d.iloc[0]
        self.assertEqual(first, v.day("2017-03-01"))               # a two-day visit is scored on its first day
        self.assertEqual(self.x("2017-03-01").fail_5y, 0)
        self.assertEqual(self.x("2017-03-01").insp_5y, 0)
        self.assertEqual(self.x("2017-03-03").fail_5y, 1)
        self.assertEqual(self.x("2018-03-01").insp_since, 364)

    def test_late_entry_is_hidden_until_entered(self):
        n = [f"36{k:08d}" for k in range(1000)]
        d = np.arange(1000.0) + 15000
        d[700] = 15001                                             # an old violation entered among 2012 ones
        e = v.entered(n, d)
        self.assertGreater(e[700], 15600)
        self.assertLess(abs(e[300] - 15300), 200)
        self.assertTrue((e >= d).all())

    def test_training_labels_stop_at_the_cutoff(self):
        i, _ = self.s.training(v.day("2019-06-01"))
        self.assertEqual(i.d.tolist(), [v.day("2017-03-01")])      # the 2018 visit is within two years
        self.assertEqual(i.fail.tolist(), [True])

    def test_same_day_violation_is_hidden(self):
        self.assertEqual(self.x("2017-03-01").sev_5y, 0)

    def test_quarter_is_known_45_days_after_it_ends(self):
        self.assertEqual(self.x("2018-02-14").NUME90Q_1y, 0)      # quarter ended 2017-12-31
        self.assertEqual(self.x("2018-02-15").NUME90Q_1y, 3)

    def test_permit_version_in_force(self):
        self.assertEqual(self.x("2012-06-01").major, 0)
        self.assertEqual(self.x("2016-06-01").major, 1)

    def test_active(self):
        on = lambda d: set(self.s.ids[self.s.active(v.day(d))])
        self.assertEqual(on("2013-01-01"), {"LA0000001", "LAG530001"})
        self.assertEqual(on("2015-06-01"), {"LA0000001"})          # expired but renewed later; the other ended
        self.assertEqual(on("2022-01-01"), set())

    def test_no_demographic_or_location_feature(self):
        for c in self.s.features([0], [v.day("2018-01-01")]).columns:
            for bad in ("minor", "poc", "race", "income", "lat", "lon", "county", "parish"):
                self.assertNotIn(bad, c)

    def test_fiscal_quarter(self):
        self.assertEqual(v.quarter_end("20241"), v.day("2023-12-31"))
        self.assertEqual(v.quarter_end("20244"), v.day("2024-09-30"))

    def test_auc(self):
        self.assertEqual(v.auc([0, 0, 1, 1], [1, 2, 3, 4]), 1)
        self.assertEqual(v.auc([0, 1, 0, 1], [1, 1, 1, 1]), 0.5)

    def test_around_uses_nearest_when_none_is_within_reach(self):
        b = pd.DataFrame({"LATITUDE": [30, 30.005, 31], "LONGITUDE": [-91, -91, -91], "pop": [100, 300, 50], "poc": [100, 0, 25],
                          "pov_n": [100, 300, 50], "low": [50, 0, 50]})
        poc, low, pop = v.around([30, 32], [-91, -91], b)
        np.testing.assert_allclose(poc, [0.25, 0.5])
        np.testing.assert_allclose(pop, [400, 50])

    def test_logit_recovers_coefficients(self):
        r = np.random.default_rng(1)
        x = np.column_stack([np.ones(40000), r.normal(size=40000)])
        y = (r.random(40000) < 1 / (1 + np.exp(1 - 0.5 * x[:, 1]))).astype(float)
        np.testing.assert_allclose(v.logit(x, y), [-1, 0.5], atol=0.05)

    def test_reallocations(self):
        f = pd.DataFrame({"state": ["A"] * 100 + ["B"] * 100, "major": [False] * 200,
                          "score": np.r_[np.linspace(1, .5, 100), np.linspace(.4, 0, 100)]})
        f["rate"] = f.score
        f.attrs["budget"] = {"A": 5, "B": 5}
        o = v.reallocate(f, np.random.default_rng(0))
        self.assertAlmostEqual(o["R1 national"], f.rate[:10].mean())
        self.assertAlmostEqual(o["R2 state budgets"], (f.rate[:5].sum() + f.rate[100:105].sum()) / 10)
        self.assertLess(o["R4 state, majors, random minimum"], o["R2 state budgets"])

    def test_banner(self):
        old = v.VALIDATED
        try:
            v.VALIDATED = False
            self.assertTrue(v.banner().startswith("UNVALIDATED"))
            v.VALIDATED = True
            self.assertTrue(v.banner("TX").startswith("EXPLORATORY"))
        finally:
            v.VALIDATED = old


if __name__ == "__main__":
    unittest.main()
