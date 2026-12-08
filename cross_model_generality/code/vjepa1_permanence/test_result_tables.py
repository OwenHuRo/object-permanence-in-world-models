"""Regression tests for pairing, occlusion boundaries, and clip-level uncertainty."""

import unittest

import numpy as np

from outputs.vjepa1_permanence.analysis.result_tables import (
    paired_bootstrap,
    paired_scores,
    visibility_groups,
)


class PairedMetricTests(unittest.TestCase):
    """Exercise alignment and the future-only metric definitions on tiny arrays."""

    def test_future_groups_and_age(self):
        """An occlusion starting in the context retains its age in the forecast."""
        visibility = np.array([[1, 1, 1, .1, .04, .05, .2, .8]])
        groups = visibility_groups(visibility, np.ones_like(visibility, dtype=bool))
        self.assertEqual(groups["hidden"].tolist(), [[True, True, False, False]])
        self.assertEqual(groups["strict"].sum(), 1)
        self.assertEqual(groups["visible"].sum(), 0)
        self.assertTrue(groups["age_1"][0, 0])

    def test_delta_pairs_by_identity(self):
        """Reordering clips cannot create a gain or silently discard a sample."""
        visibility = np.array([[1, 1, 1, 1, .12, 0, 0, 0], [1, 1, 1, .1, 0, 0, 0, 0]])
        labels = {"clip_id": np.array(["a", "b"]), "v": visibility, "valid": visibility >= 0}
        scores = np.arange(8).reshape(2, 4)
        left = dict(labels, fresh_hit=scores)
        right = {key: values[::-1] for key, values in left.items()}
        diff = paired_scores(left, right, "fresh_hit")
        np.testing.assert_array_equal(diff, np.zeros((2, 4)))
        with self.assertRaises(ValueError):
            paired_scores(left, dict(right, clip_id=np.array(["a", "a"])), "fresh_hit")

    def test_paired_bootstrap(self):
        """Constant per-token gain remains constant under matched clip resampling."""
        mask = np.array([[True, False], [True, True], [False, False]])
        mean, low, high = paired_bootstrap(np.full(mask.shape, .25), mask)
        np.testing.assert_allclose([mean, low, high], [.25] * 3)


if __name__ == "__main__":
    unittest.main()
