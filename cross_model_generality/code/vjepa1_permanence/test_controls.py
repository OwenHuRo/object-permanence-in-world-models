"""Tests for frozen input and label controls."""

import unittest

import numpy as np

from vjepa1_permanence.controls import label_controls


class LabelControlTests(unittest.TestCase):
    """Verify the label access and occupancy rules inherited from Aman."""

    def test_copy_forward_tracks_last_valid_visible_token(self):
        """A partially hidden target cannot replace the last visible reference mask."""
        occupancy = np.zeros((1, 8, 16, 16))
        occupancy[0, :2, 0, 0] = 1
        occupancy[0, 2:, 1, 1] = 1
        labels = {"y16": occupancy, "y64": occupancy > .5,
                  "v": np.array([[1, .1, .1, 1, .03, .1, 0, .9]]),
                  "valid": np.ones((1, 8), bool)}
        result = label_controls(labels)
        self.assertEqual(result["copy_hit"][0].tolist(), [1, 1, 0, 1, 1, 1, 1, 1])
        self.assertEqual(result["copy_iou"][0, 2], 0)
        self.assertEqual(result["chance_hit"][0, 4], 1 / 256)


if __name__ == "__main__":
    unittest.main()
