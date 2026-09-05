"""Regression tests for detached encoder and predictor reward/termination heads."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

import torch


REPO_ROOT = Path(__file__).resolve().parents[2]


def load_module(name: str, path: Path):
    module_dir = str(path.parent)
    if module_dir not in sys.path:
        sys.path.insert(0, module_dir)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class DetachedDualHeadTest(unittest.TestCase):
    def _assert_two_heads_are_detached(self, head_class, feature_shape):
        predictor_features = torch.randn(*feature_shape, requires_grad=True)
        encoder_features = torch.randn(*feature_shape, requires_grad=True)
        predictor_head = head_class(feature_shape[-1], hidden_dim=16)
        encoder_head = head_class(feature_shape[-1], hidden_dim=16)

        predictor = predictor_head(predictor_features)
        encoder = encoder_head(encoder_features)
        loss = sum(value.square().mean() for value in predictor.values())
        loss = loss + sum(value.square().mean() for value in encoder.values())
        loss.backward()

        self.assertIsNone(predictor_features.grad)
        self.assertIsNone(encoder_features.grad)
        for head in (predictor_head, encoder_head):
            trainable_grads = [
                parameter.grad
                for parameter in head.parameters()
                if parameter.requires_grad
            ]
            self.assertTrue(trainable_grads)
            self.assertTrue(all(gradient is not None for gradient in trainable_grads))
            self.assertGreater(
                sum(float(gradient.abs().sum()) for gradient in trainable_grads),
                0.0,
            )

    def test_nfwm_heads_are_detached(self):
        module = load_module("nfwm_detach_test", REPO_ROOT / "nfwm" / "nfwm.py")
        self._assert_two_heads_are_detached(
            module.DetachedRewardTerminationHead, (2, 3, 5, 8)
        )

    def test_lewm_heads_are_detached(self):
        module = load_module(
            "lewm_detach_test", REPO_ROOT / "models" / "lewm" / "module.py"
        )
        self._assert_two_heads_are_detached(
            module.DetachedRewardTerminationHead, (2, 3, 8)
        )

    def test_smwm_heads_are_detached(self):
        module = load_module(
            "smwm_detach_test", REPO_ROOT / "models" / "smwm" / "module.py"
        )
        self._assert_two_heads_are_detached(
            module.DetachedRewardTerminationHead, (2, 3, 8)
        )


if __name__ == "__main__":
    unittest.main()
