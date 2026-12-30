#!/usr/bin/env python3
"""Hand-checkable tests for the estimators in analysis/.

Kaplan-Meier example (5 subjects):
  times  = [1, 2, 3, 4, 5], events = [1, 1, 0, 1, 0]
  S(1) = 1 - 1/5 = 0.8
  S(2) = 0.8 * (1 - 1/4) = 0.6
  t=3 is censored (no step)
  S(4) = 0.6 * (1 - 1/2) = 0.3   (2 at risk: t=4, t=5)
  median = 4 (first t with S <= 0.5)

Fleiss' kappa example (4 subjects, 3 raters each, categories A/B):
  assignments A-counts per subject: [3, 0, 2, 1] (B takes the rest)
  totals: A = 3+0+2+1 = 6, B = 6, ratings = 12
  p_A = p_B = 0.5 -> Pe = 0.5
  P_i = [1, 1, 1/3, 1/3] -> Pbar = 2/3
  kappa = (2/3 - 0.5) / (1 - 0.5) = 1/3 = 0.3333...
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "analysis"))
from survival import kaplan_meier          # noqa: E402
from agreement import fleiss_kappa, cohens_kappa  # noqa: E402


class TestKaplanMeier(unittest.TestCase):
    def test_known_curve(self):
        curve, median = kaplan_meier([1, 2, 3, 4, 5], [1, 1, 0, 1, 0])
        s = dict(curve)
        self.assertAlmostEqual(s[1], 0.8)
        self.assertAlmostEqual(s[2], 0.6)
        self.assertNotIn(3, s)  # censored time produces no step
        self.assertAlmostEqual(s[4], 0.3)
        self.assertEqual(median, 4)

    def test_no_events(self):
        curve, median = kaplan_meier([1, 2, 3], [0, 0, 0])
        self.assertEqual(curve, [])
        self.assertIsNone(median)


class TestFleissKappa(unittest.TestCase):
    def test_known_value(self):
        subjects = [{"A": 3}, {"B": 3}, {"A": 2, "B": 1}, {"A": 1, "B": 2}]
        kappa, pbar, pe = fleiss_kappa(subjects, ["A", "B"])
        self.assertAlmostEqual(pe, 0.5)
        self.assertAlmostEqual(pbar, 2.0 / 3.0)
        self.assertAlmostEqual(kappa, 1.0 / 3.0)

    def test_perfect_agreement(self):
        subjects = [{"A": 3}, {"A": 2}, {"B": 4}]
        kappa, _, _ = fleiss_kappa(subjects, ["A", "B"])
        self.assertAlmostEqual(kappa, 1.0)


class TestCohensKappa(unittest.TestCase):
    def test_perfect_and_chance(self):
        k, agree = cohens_kappa([("A", "A"), ("B", "B"), ("A", "A")], ["A", "B"])
        self.assertAlmostEqual(k, 1.0)
        self.assertAlmostEqual(agree, 1.0)


if __name__ == "__main__":
    unittest.main()
