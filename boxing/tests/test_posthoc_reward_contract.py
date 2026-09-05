"""Test the supplied-data reward alignment and separate checkpoint contract."""

from pathlib import Path
import sys
import tempfile
import unittest

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_action_ranking import rollout_candidates
from frozen_dual_reward_heads import SCHEMA_VERSION, load_frozen_dual_reward_heads
from model_adapters import current_rollout_states
from state_reward_head import StateRewardTerminationHead
from train_state_reward_head import StateRewardTransitionDataset


class FakeRollout:
    def __init__(self, token_state=False):
        self.token_state = token_state

    def rollout(self, info, actions, **kwargs):
        b, s, horizon = actions.shape
        shape = (b, s, horizon + 1, 2, 4) if self.token_state else (b, s, horizon + 1, 4)
        states = torch.empty(shape)
        for t in range(horizon + 1):
            states[:, :, t] = 10 * t + 1
        return {
            "predicted_emb": states,
            "predicted_reward": torch.full((b, s, horizon), 99.0),
            "predicted_termination_logit": torch.zeros(b, s, horizon),
        }

    def predict_encoder_auxiliary(self, states):
        reward = states.mean(dim=tuple(range(1, states.ndim)))
        return {"reward": reward, "termination_logit": torch.zeros_like(reward)}


class PostHocRewardContractTest(unittest.TestCase):
    def test_encoder_scores_current_state_and_predictor_uses_hidden_head(self):
        for name in ("nfwm", "lewm", "smwm"):
            with self.subTest(model=name):
                model = FakeRollout(token_state=name == "nfwm")
                args = (
                    model, name, np.zeros((2, 2, 3), dtype=np.uint8),
                    np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
                    torch.device("cpu"), 2, 2, None,
                )
                reward, _ = rollout_candidates(*args, reward_head="encoder")
                np.testing.assert_array_equal(reward, np.broadcast_to([1, 11, 21], (3, 2, 3)))
                predictor, _ = rollout_candidates(*args, reward_head="predictor")
                np.testing.assert_array_equal(predictor, np.full((3, 2, 3), 99.0))

    def test_alignment_rejects_rollout_without_initial_state(self):
        with self.assertRaisesRegex(ValueError, "initial"):
            current_rollout_states(torch.zeros(1, 1, 3, 4), 3)

    def test_real_dataset_pairs_current_frame_and_excludes_truncation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tiny.h5"
            with h5py.File(path, "w") as h5:
                h5.attrs.update(schema_version="boxing-rgb-episodes-v1", split="train", frameskip=5)
                episodes = h5.create_group("episodes")
                for i in range(2):
                    group = episodes.create_group(f"episode_{i}")
                    pixels = np.zeros((3, 2, 2, 3), dtype=np.uint8)
                    pixels[0], pixels[1], pixels[2] = 11, 22, 33
                    group.create_dataset("observations", data=pixels)
                    group.create_dataset("actions", data=[2, 3])
                    group.create_dataset("rewards", data=[1.0, 2.0])
                    group.create_dataset("terminated", data=[False, i == 1])
                    group.create_dataset("truncated", data=[False, i == 0])
            dataset = StateRewardTransitionDataset(path, "train")
            try:
                batch = dataset.__getitems__([0, 1, 2, 3])
                for index, sample in enumerate(batch):
                    torch.testing.assert_close(sample["pixels"], dataset[index]["pixels"])
                    self.assertTrue(torch.all(sample["pixels"] == (11 if index % 2 == 0 else 22)))
                    self.assertEqual(float(sample["termination"]), float(index == 3))
                self.assertEqual(dataset.terminal_indices(), [3])
            finally:
                dataset._file().close()

    def test_dual_head_overlay_checks_provenance_and_preserves_backbone(self):
        model = torch.nn.Module()
        model.backbone = torch.nn.Linear(4, 4)
        model.encoder_auxiliary_head = StateRewardTerminationHead(4, 8)
        model.predictor = torch.nn.Module()
        model.predictor.auxiliary_head = StateRewardTerminationHead(4, 8)
        encoder = StateRewardTerminationHead(4, 8)
        predictor = StateRewardTerminationHead(4, 8)
        before = {k: v.clone() for k, v in model.backbone.state_dict().items()}
        payload = {
            "schema_version": SCHEMA_VERSION,
            "model_name": "nfwm",
            "world_model_checkpoint_sha256": "source-hash",
            "encoder_input_contract": "z[t] only; no action and no z[t+1]",
            "encoder_head_state_dict": encoder.state_dict(),
            "predictor_head_state_dict": predictor.state_dict(),
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "heads.pt"
            torch.save(payload, path)
            load_frozen_dual_reward_heads(path, model=model, expected_model="nfwm", expected_world_model_sha256="source-hash")
            for key, value in before.items():
                torch.testing.assert_close(value, model.backbone.state_dict()[key])
            for key, value in encoder.state_dict().items():
                torch.testing.assert_close(value, model.encoder_auxiliary_head.state_dict()[key])
            for key, value in predictor.state_dict().items():
                torch.testing.assert_close(value, model.predictor.auxiliary_head.state_dict()[key])
            with self.assertRaisesRegex(ValueError, "different world-model"):
                load_frozen_dual_reward_heads(path, model=model, expected_model="nfwm", expected_world_model_sha256="wrong-hash")
            payload["encoder_input_contract"] = "z[t+1]"
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, r"z\[t\]-only"):
                load_frozen_dual_reward_heads(path, model=model, expected_model="nfwm", expected_world_model_sha256="source-hash")


if __name__ == "__main__":
    unittest.main()
