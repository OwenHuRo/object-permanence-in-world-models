"""Check the public clip boundary and native time-major mask convention."""

import unittest

import torch


class InputContractTests(unittest.TestCase):
    """Check shape, dtype and the exact first-generation token index convention."""

    def test_half_masks_are_disjoint_time_major_partitions(self):
        """Native 14 by 14 spatial positions occupy consecutive temporal slabs."""
        from vjepa1_permanence.model import time_indices

        context = time_indices(2, 0, 4, "cpu")
        target = time_indices(2, 4, 8, "cpu")
        self.assertEqual(tuple(context.shape), (2, 784))
        self.assertEqual(tuple(target.shape), (2, 784))
        torch.testing.assert_close(torch.cat((context, target), 1), torch.arange(1568).expand(2, -1))

    def test_context_preprocessing_refuses_full_clip(self):
        """The context entry point accepts exactly eight uint8 RGB frames."""
        from vjepa1_permanence.model import prepare_pixels

        with self.assertRaises(ValueError):
            prepare_pixels(torch.empty(1, 16, 256, 256, 3, dtype=torch.uint8), 8, "cpu")
        with self.assertRaises(TypeError):
            prepare_pixels(torch.empty(1, 8, 256, 256, 3), 8, "cpu")


if __name__ == "__main__":
    unittest.main()
