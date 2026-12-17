import unittest
from summarize_seeds import exact_paired_pvalue


class ExactPermutationTests(unittest.TestCase):
    def test_three_positive_pairs(self):
        self.assertEqual(exact_paired_pvalue([1, 2, 3]), .25)

    def test_no_difference(self):
        self.assertEqual(exact_paired_pvalue([0, 0, 0]), 1.0)

    def test_direction_invariance(self):
        self.assertEqual(exact_paired_pvalue([1, -2, 3]), exact_paired_pvalue([-1, 2, -3]))
