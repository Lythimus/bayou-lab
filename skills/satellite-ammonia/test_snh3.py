#!/usr/bin/env python3
"""Offline tests on made-up maps: python3 -I test_snh3.py"""
import math
import os
import struct
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import snh3 as s  # noqa: E402

LAT, LON = 30.1, -90.9


def window(tonnes=0.0, bg=1e-4, lat=LAT, lon=LON, hole=False, slope=0.0):
    """A map with `tonnes` of ammonia in the model's plume shape at the site, on a sloping background."""
    prof = s.plume(s.DECAY_KM)

    def load(ym):
        col, num = [], []
        for k in range(w.w * w.h):
            a, o = w.center(k)
            d = s.km(lat, lon, a, o)
            n, q = divmod(min(d, 180) / 4, 1)
            g = (prof[int(n)] * (1 - q) + prof[int(n) + 1] * q) / 1e6 if d < 180 else 0
            col.append(math.nan if hole and d < 40 else bg + slope * (a - lat) + tonnes * 1e6 / s.G_PER_MOL * g)
            num.append(10.0)
        return col, num
    w = s.Window.__new__(s.Window)
    s.Window.__init__(w, (LAT - 5.5, LAT + 5.5, LON - 6.5, LON + 6.5), [2010], load)
    return w


class T(unittest.TestCase):
    def test_mass_recovered(self):
        for lat, lon in ((LAT, LON), (LAT + 0.07, LON - 0.06)):     # on and off the grid
            w = window(4.4, lat=lat, lon=lon, slope=2e-5)
            self.assertAlmostEqual(s.plume_tonnes(w.mean(), s.cells(w, lat, lon)), 4.4, delta=0.01)

    def test_flat_map_is_zero(self):
        w = window()
        self.assertAlmostEqual(s.plume_tonnes(w.mean(), s.cells(w, LAT, LON)), 0, places=6)
        self.assertGreater(len(s.placebo(w, w.mean(), LAT, LON)), 20)

    def test_plume_holds_one_unit(self):
        p = s.plume(s.DECAY_KM)
        self.assertAlmostEqual(sum(2 * math.pi * 4 * i * 4 * v for i, v in enumerate(p)), 1, delta=0.03)

    def test_missing_cells_refused(self):
        w = window(4.4, hole=True)
        self.assertIsNone(s.plume_tonnes(w.mean(), s.cells(w, LAT, LON)))
        self.assertEqual(s.cells(w, LAT + 5.4, LON), [])

    def test_rate(self):
        self.assertAlmostEqual(s.kt_per_year(4.4, 2.5), 15.4, delta=0.05)

    def test_dap(self):
        body = b"Dataset {\n} x;\n\nData:\n" + struct.pack(">II3f", 3, 3, 1, 2.5, math.nan)
        self.assertEqual(list(s.dap_floats(body, 3))[:2], [1, 2.5])
        with self.assertRaises(s.SourceError):
            s.dap_floats(b"<html>403</html>", 3)

    def test_negative_counts_as_miss(self):
        r = s.score([{"est": -5, "kt": 5}, {"est": 5, "kt": 5}, {"est": 6, "kt": 6}])
        self.assertAlmostEqual(r["factor2"], 2 / 3)

    def test_judge(self):
        good = {"sites": 35, "median": 1.1, "rho": 0.7, "factor2": 0.7}
        self.assertTrue(all(s.judge(good).values()))
        self.assertFalse(s.judge({**good, "median": 0.6})["median"])
        self.assertFalse(s.judge({**good, "sites": 24})["sites"])

    def test_seen_sites_stay_out_of_the_test(self):
        for region, lat, lon, seen in (("North_America", 30, -91, True), ("Europe_wide", 50, 20, True), ("Europe_wide", 53, 56, False), ("China", 35, 111, False)):
            self.assertEqual(s.was_seen({"region": region, "lat": lat, "lon": lon}), seen)

    def test_isolated(self):
        a, b, c = ({"region": "X", "lat": 30 + d, "lon": -90} for d in (0, 0.2, 3))
        self.assertEqual(s.isolated([a, b, c]), [c])


if __name__ == "__main__":
    unittest.main()
