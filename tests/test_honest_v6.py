import unittest
import honest_v6 as v


class TestMonitoring(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(v.stop([8]*10, "certain"), 10)
        self.assertEqual(v.stop([9]*10, "certain"), 9)
        self.assertEqual(v.stop([8]*10, 40), 3)
        self.assertEqual(v.stop([8]*3+[0]*7, 40), 3)

    def test_rejection(self):
        a = v.evaluate([[8]*10, [10]*10], 40)
        self.assertEqual(a["lost_bits"], 1611)
        self.assertEqual(a["retained_bits"], 0)

    def test_reproducible(self):
        rows = list(v.experiment(10, 100))
        self.assertEqual(rows, list(v.experiment(10, 100)))
        for r in rows:
            self.assertEqual(r["lost_bits"]+r["retained_bits"], r["eligible"]*1611)
            if r["method"] == "certain":
                self.assertEqual(r["lost_bits"], 0)
