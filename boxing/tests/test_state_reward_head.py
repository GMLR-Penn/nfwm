from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch


BOXING_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOXING_ROOT))

from model_adapters import state_head_predictions  # noqa: E402
from state_reward_head import (  # noqa: E402
    StateRewardTerminationHead,
    load_state_reward_head,
)


class StateRewardHeadTest(unittest.TestCase):
    def test_vector_state_shape_and_gradient_boundary(self) -> None:
        head = StateRewardTerminationHead(input_dim=8, hidden_dim=16)
        state = torch.randn(4, 8, requires_grad=True)

        prediction = head(state)
        self.assertEqual(prediction["reward"].shape, (4,))
        self.assertEqual(prediction["termination_logit"].shape, (4,))

        sum(value.sum() for value in prediction.values()).backward()
        self.assertIsNone(state.grad)
        self.assertTrue(
            all(parameter.grad is not None for parameter in head.parameters())
        )

    def test_token_state_uses_mean_of_token_predictions(self) -> None:
        head = StateRewardTerminationHead(input_dim=8, hidden_dim=16).eval()
        state = torch.randn(3, 5, 8)

        prediction = head(state)
        expected = head.net(state).mean(dim=1)
        torch.testing.assert_close(prediction["reward"], expected[:, 0])
        torch.testing.assert_close(
            prediction["termination_logit"], expected[:, 1]
        )

    def test_vector_rollout_state_shape_is_preserved(self) -> None:
        head = StateRewardTerminationHead(input_dim=8, hidden_dim=16)
        prediction = state_head_predictions(head, torch.randn(2, 3, 4, 8))
        self.assertEqual(prediction["reward"].shape, (2, 3, 4))
        self.assertEqual(prediction["termination_logit"].shape, (2, 3, 4))

    def test_token_rollout_state_shape_is_preserved(self) -> None:
        head = StateRewardTerminationHead(input_dim=8, hidden_dim=16)
        prediction = state_head_predictions(head, torch.randn(2, 3, 4, 5, 8))
        self.assertEqual(prediction["reward"].shape, (2, 3, 4))
        self.assertEqual(prediction["termination_logit"].shape, (2, 3, 4))

    def test_checkpoint_is_bound_to_model_name_and_world_hash(self) -> None:
        head = StateRewardTerminationHead(input_dim=8, hidden_dim=16)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "state_head.pt"
            torch.save(
                {
                    "schema_version": "frozen-boxing-wm-state-reward-head-v1",
                    "model_name": "nfwm",
                    "world_model_checkpoint_sha256": "expected-hash",
                    "head_config": head.configuration(),
                    "head_state_dict": head.state_dict(),
                },
                checkpoint,
            )

            loaded, _ = load_state_reward_head(
                checkpoint,
                device=torch.device("cpu"),
                expected_model="nfwm",
                expected_world_model_sha256="expected-hash",
            )
            self.assertFalse(loaded.training)
            self.assertTrue(
                all(not parameter.requires_grad for parameter in loaded.parameters())
            )

            with self.assertRaisesRegex(
                ValueError, "different world-model checkpoint"
            ):
                load_state_reward_head(
                    checkpoint,
                    device=torch.device("cpu"),
                    expected_world_model_sha256="wrong-hash",
                )


if __name__ == "__main__":
    unittest.main()
