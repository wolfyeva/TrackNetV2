"""Check both dataset layouts with the actual convolutional model on CPU."""
import unittest

import torch

from model import TrackNetV2
from utils import WeightedBinaryCrossEntropy


class ModelLayoutTests(unittest.TestCase):
    def test_explicit_frame_axis_matches_rgb_stacking_and_supports_training(self):
        model = TrackNetV2(in_dim=6, out_dim=2).eval()
        frames = torch.rand(1, 2, 3, 16, 24)
        with torch.no_grad():
            stacked = model(frames.flatten(1, 2))
        separate = model(frames.transpose(1, 2).contiguous())
        self.assertEqual(tuple(separate.shape), (1, 1, 2, 16, 24))
        torch.testing.assert_close(separate[:, 0], stacked)
        loss = WeightedBinaryCrossEntropy(torch.zeros_like(separate), separate)
        loss.backward()
        self.assertTrue(torch.isfinite(model.predictor.weight.grad).all())
