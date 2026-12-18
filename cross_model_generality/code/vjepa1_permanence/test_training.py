"""CPU protocol checks for predictor training and the paired probe readouts."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch


class SmallForecast(torch.nn.Module):
    """A differentiable CPU forecaster for exercising the complete loss and readout protocols."""

    def __init__(self):
        """Use four channels so paired optimizer steps fit in a fast CPU test."""
        super().__init__()
        self.predictor = torch.nn.Linear(4, 4)

    def forecast(self, context):
        """Apply the trainable patch map to observed temporal features only."""
        return self.predictor(context)


class TrainingProtocolTests(unittest.TestCase):
    """Check numerical invariants without loading the pretrained model."""

    def test_microbatch_preserves_logical_pair_denominator(self):
        """A one-token clip and a three-token clip contribute per selected token."""
        from vjepa1_permanence.training import partial_objective

        latent = torch.ones(2, 4)
        permanence = torch.tensor([[3., 7., 8., 9.], [2., 1., 6., 5.]], requires_grad=True)
        selected = torch.tensor([[1, 0, 0, 0], [1, 1, 0, 1]], dtype=torch.bool)
        loss = sum(partial_objective(latent[s:s+1], permanence[s:s+1], selected[s:s+1], 4)
                   for s in range(2))
        self.assertAlmostEqual(float(loss.detach()), (1 + 11 / 4) / 4)
        loss.backward()
        torch.testing.assert_close(permanence.grad, selected.float() / 16)

    def test_full_precision_targets_drive_training_and_evaluation(self):
        """Both latent objectives must use the separate target without a second layer normalization."""
        from vjepa1_permanence.features import forecast_cache
        from vjepa1_permanence.training import microbatch_loss

        model = SmallForecast()
        with torch.no_grad():
            model.predictor.weight.zero_()
            model.predictor.bias.zero_()
        context = np.zeros((1, 4, 14, 14, 4), np.float16)
        cache = {"context": context, "full": np.zeros((1, 8, 14, 14, 4), np.float16),
                 "target_fp32": np.full(context.shape, 1.625, np.float32)}
        loss = microbatch_loss(model, None, cache, [0], None, 0, "vanilla", torch.device("cpu"))
        self.assertEqual(loss.item(), 1.625 / 8)
        with tempfile.TemporaryDirectory() as temporary:
            _, scores = forecast_cache(model, cache, Path(temporary), batch_size=1, device="cpu")
            np.testing.assert_array_equal(scores, [[1.625] * 4])

    def test_common_grid_hit_uses_independent_team_labels(self):
        """A native target and an empty common-grid label give different hits."""
        from vjepa1_permanence.probes import spatial_metrics

        scores = torch.full((1, 1, 14, 14), -2.)
        scores[0, 0, 0, 0] = 2.
        native = (scores > 0).float()
        shared = torch.zeros(1, 1, 16, 16)
        dense = torch.zeros(1, 1, 64, 64, dtype=torch.bool)
        outputs = spatial_metrics(scores, native, shared, dense)
        self.assertEqual(outputs["hit"].item(), 0.)
        self.assertEqual(outputs["hit_native"].item(), 1.)
        self.assertEqual(outputs["iou"].item(), 0.)

    def test_epoch_order_is_paired_and_drops_only_the_tail(self):
        """Each seed repeats its ordering across arms including discarded clips."""
        from vjepa1_permanence.training import epoch_orders

        samples = epoch_orders(19, 4, 1)
        np.testing.assert_array_equal(samples, epoch_orders(19, 4, 1))
        self.assertFalse(np.array_equal(samples, epoch_orders(19, 4, 2)))
        for epoch in samples:
            np.testing.assert_array_equal(np.sort(epoch), np.arange(19))

    def test_calibration_never_uses_hidden_labels(self):
        """Changing hidden labels leaves the fitted probe and decision level intact."""
        from vjepa1_permanence.probes import fit_probe

        rng = np.random.default_rng(13)
        features = rng.normal(size=(4, 8, 14, 14, 8)).astype(np.float16)
        occupancy = np.zeros((4, 8, 14, 14), np.float32)
        occupancy[:, :, :3, :3] = 1.
        labels = {"y": occupancy, "y64": np.zeros((4, 8, 64, 64), bool),
                  "valid": np.ones((4, 8), bool), "v": np.ones((4, 8), np.float32)}
        labels["y64"][:, :, :14, :14] = True
        labels["v"][:, 4:] = 0.
        first, _ = fit_probe(features, labels, epochs=1, seed=3, device="cpu", batch_size=4)
        labels["y"][:, 4:] = 1. - labels["y"][:, 4:]
        labels["y64"][:, 4:] = ~labels["y64"][:, 4:]
        second, _ = fit_probe(features, labels, epochs=1, seed=3, device="cpu", batch_size=4)
        for name, weight in first.state_dict().items():
            torch.testing.assert_close(weight, second.state_dict()[name], atol=0, rtol=0)

    def test_cached_forecast_to_readouts_and_resume(self):
        """Forecast, train, reload, refit, and score on CPU while varying the physical microbatch."""
        from vjepa1_permanence.probes import QueryProbe
        from vjepa1_permanence.training import (
            epoch_orders, evaluate_split, readout_after_training, state_digest, train_predictor,
        )

        rng = np.random.default_rng(17)
        full = rng.normal(size=(8, 8, 14, 14, 4)).astype(np.float16)
        mask = np.zeros((8, 8, 14, 14), dtype=np.float32)
        mask[:, :, :3, :3] = 1.
        visibility = np.ones((8, 8), dtype=np.float32)
        visibility[::2, 4] = 0.
        visibility[1::2, 4:7] = 0.
        cache = {"context": full[:, :4] + 1., "full": full, "labels": {
            "y": mask, "v": visibility, "valid": np.ones_like(visibility, dtype=bool),
            "y16": np.ones((8, 8, 16, 16), np.float32), "y64": np.ones((8, 8, 64, 64), bool),
            "clip_id": np.array([f"clip-{index}" for index in range(8)]),
        }}
        device = torch.device("cpu")
        torch.manual_seed(5)
        teacher = QueryProbe(4).requires_grad_(False)
        teacher_before = state_digest(teacher)
        orders = epoch_orders(8, 2, 0)
        weights = []
        for microbatch in (1, 2):
            torch.manual_seed(6)
            model = SmallForecast()
            settings = {"mode": "perm", "seed": 0, "microbatch": microbatch, "probe_epochs": 1}
            before = state_digest(model.predictor)
            with tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary)
                trained = train_predictor(model, teacher, cache, directory, settings, orders, device)
                self.assertNotEqual(before, trained["predictor_sha256"])
                self.assertEqual(trained["steps"], 2)
                weights.append(model.predictor.weight.detach().clone())
                restored = SmallForecast()
                self.assertEqual(train_predictor(restored, teacher, cache, directory, settings, orders, device), trained)
                torch.testing.assert_close(restored.predictor.weight, model.predictor.weight)
                fresh, _ = readout_after_training(restored, teacher, cache, directory, settings, device)
                fitted, _ = readout_after_training(restored, teacher, cache, directory, settings, device)
                self.assertEqual(state_digest(fresh), state_digest(fitted))
                summary = evaluate_split(restored, teacher, fresh, cache, directory, "val", microbatch, device)
                self.assertEqual(summary["hidden"]["count"], 16)
                with np.load(directory / "tokens.npz", allow_pickle=False) as tokens:
                    self.assertEqual(tokens["l1_future"].shape, (8, 4))
                    np.testing.assert_array_equal(tokens["clip_id"], cache["labels"]["clip_id"])
                    np.testing.assert_array_equal(tokens["fresh_hit"], np.ones((8, 8)))
        torch.testing.assert_close(weights[0], weights[1], rtol=1e-5, atol=1e-7)
        self.assertEqual(state_digest(teacher), teacher_before)


if __name__ == "__main__":
    unittest.main()
