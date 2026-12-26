"""Offline tests with made-up plumes (no Carbon Mapper data ships). Run: python -I test_sco2.py"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sco2  # noqa: E402

FAC = {"2023": [[1, "Alone", "LA", 30.0, -91.0], [2, "Pair A", "TX", 31.0, -95.0], [3, "Pair B", "TX", 31.02, -95.0]]}


def plume(lat, lon, kg, scene="s1", t="2023-07-01T18:30:00Z", sector="1A1", inst="tan"):
    return {"sector": sector, "scene_timestamp": t, "geometry_json": {"coordinates": [lon, lat]},
            "emission_auto": kg, "scene_id": scene, "instrument": inst}


class T(unittest.TestCase):
    def test_match_sums_within_scene_and_takes_median_over_scenes(self):
        d, = sco2.match([plume(30, -91, 100e3), plume(30.001, -91, 50e3), plume(30, -91, 250e3, "s2")], FAC)
        r = sco2.plant_day(d, {12: 200.0})          # 18:30 UTC is hour 12 CST, not CDT
        self.assertAlmostEqual(r["sat_tph"], 200)
        self.assertAlmostEqual(r["ratio"], 1)

    def test_exclusions(self):
        self.assertEqual(sco2.match([plume(31, -95, 1e5)], FAC), [])                 # second plant 2 km off
        self.assertEqual(sco2.match([plume(30.02, -91, 1e5)], FAC), [])              # over 1 km away
        self.assertEqual(sco2.match([plume(30, -91, 1e5, sector="1B2")], FAC), [])
        self.assertEqual(sco2.match([plume(30, -91, None)], FAC), [])                # rate hidden
        d, = sco2.match([plume(30, -91, 1e5), plume(30, -91, None)], FAC)
        self.assertTrue(d["hidden"])

    def test_floor_uses_stack_value(self):
        d, = sco2.match([plume(30, -91, 500e3)], FAC)
        self.assertIsNone(sco2.plant_day(d, {12: 99.0}))
        self.assertIsNone(sco2.plant_day(d, {}))
        self.assertIsNotNone(sco2.plant_day(d, {12: 100.0}))
        self.assertIsNone(sco2.plant_day(d, {12: 100.0}, sco2.AIR))

    def test_local_day_crosses_midnight(self):
        self.assertEqual(sco2.local_time("2023-07-02T03:00:00Z", "LA", -91).isoformat(), "2023-07-01T21:00:00")
        self.assertEqual(sco2.std_offset("AZ", -111), -7)
        self.assertEqual(sco2.std_offset("KY", -88), -6)

    def test_statistics(self):
        self.assertAlmostEqual(sco2.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1)
        self.assertAlmostEqual(sco2.spearman([1, 2, 2, 3], [1, 2, 3, 4]), 0.9486833, 6)
        rows = [{"id": i % 50, "ratio": 1.0, "sat_tph": i + 1.0, "stack_tph": i + 1.0} for i in range(150)]
        self.assertTrue(all(sco2.judge_a(sco2.summary(rows)).values()))
        for r in rows:
            r["ratio"] = 1.3
        self.assertFalse(sco2.judge_a(sco2.summary(rows))["median"])
        self.assertFalse(sco2.judge_b(sco2.summary(rows[:14], boot=False))["sample"])


if __name__ == "__main__":
    unittest.main()
