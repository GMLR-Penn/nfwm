#!/usr/bin/env python3
"""Build a fixed-candidate counterfactual action-ranking benchmark.

Every candidate for a reference is executed from exactly the same ALE system
state.  Candidate zero is the recorded behavior-policy action sequence and is
checked step-by-step against the source HDF5 episode before the result is
written.  Rewards are the original, unclipped Gymnasium/ALE transition rewards.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from boxing_dataset import ENV_ID, FRAME_SKIP, REPEAT_ACTION_PROBABILITY
from boxing_dataset.envs import make_collection_env, resize_dataset_observation
from boxing_dataset.storage import episode_names


SCHEMA_VERSION = "boxing-counterfactual-action-ranking-v1"


@dataclass(frozen=True)
class Reference:
    reference_id: int
    selection_kind: str
    episode_key: str
    episode_id: int
    checkpoint_id: int
    policy_train_step: int
    episode_seed: int
    timestep: int
    episode_length: int
    selection_event_timestep: int | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("datasets/boxing_rgb96_seed1_test.h5"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("datasets/boxing_action_ranking_dev_v1.h5"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("datasets/boxing_action_ranking_dev_v1.json"),
    )
    parser.add_argument("--num-references", type=int, default=50)
    parser.add_argument("--num-candidates", type=int, default=64)
    parser.add_argument("--horizons", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument(
        "--fixed-mutation-distance",
        type=int,
        default=None,
        help=(
            "If set, every non-reference candidate replaces exactly this many "
            "action positions. The default retains the v1 distances 1, 2, 4, 8."
        ),
    )
    parser.add_argument("--seed", type=int, default=20260821)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> tuple[int, ...]:
    if args.num_references != 50:
        raise ValueError(
            "v1 uses exactly 50 references (5 from each of 10 PPO checkpoints); "
            f"got {args.num_references}"
        )
    if args.num_candidates < 2:
        raise ValueError("num_candidates must include one reference and at least one mutation")
    horizons = tuple(sorted(set(int(h) for h in args.horizons)))
    if not horizons or horizons[0] <= 0:
        raise ValueError(f"horizons must be positive, got {horizons}")
    if args.fixed_mutation_distance is not None:
        distance = int(args.fixed_mutation_distance)
        if distance <= 0:
            raise ValueError("fixed mutation distance must be positive")
        if distance > min(horizons):
            raise ValueError(
                f"fixed mutation distance {distance} exceeds the shortest horizon "
                f"{min(horizons)}"
            )
    if args.output.resolve() == args.source.resolve():
        raise ValueError("source and output must differ")
    if args.output.suffix != ".h5":
        raise ValueError("output must end in .h5")
    return horizons


def action_distribution(h5: h5py.File) -> tuple[int, np.ndarray, np.ndarray]:
    counts: Counter[int] = Counter()
    for name in episode_names(h5):
        counts.update(int(x) for x in h5["episodes"][name]["actions"][:])
    if not counts:
        raise ValueError("source contains no actions")
    num_actions = max(counts) + 1
    count_array = np.asarray([counts.get(i, 0) for i in range(num_actions)], dtype=np.int64)
    if np.any(count_array == 0):
        raise ValueError(f"not every action is represented: counts={count_array.tolist()}")
    probabilities = count_array.astype(np.float64) / float(count_array.sum())
    return num_actions, count_array, probabilities


def event_anchor(
    rewards: np.ndarray,
    episode_length: int,
    max_horizon: int,
    rng: np.random.Generator,
) -> tuple[int, int]:
    latest_start = episode_length - max_horizon
    event_steps = np.flatnonzero(rewards != 0)
    eligible_events: list[tuple[int, int, int]] = []
    for event_step in event_steps:
        low = max(0, int(event_step) - max_horizon + 1)
        high = min(int(event_step), latest_start)
        if low <= high:
            eligible_events.append((int(event_step), low, high))
    if not eligible_events:
        raise ValueError("episode has no reward event that can fit in the maximum horizon")
    event_step, low, high = eligible_events[int(rng.integers(len(eligible_events)))]
    return int(rng.integers(low, high + 1)), event_step


def select_references(
    h5: h5py.File,
    max_horizon: int,
    seed: int,
) -> list[Reference]:
    by_checkpoint: dict[int, list[str]] = defaultdict(list)
    for name in episode_names(h5):
        group = h5["episodes"][name]
        if int(group.attrs["episode_length"]) >= max_horizon:
            by_checkpoint[int(group.attrs["checkpoint_id"])].append(name)
    checkpoint_ids = sorted(by_checkpoint)
    if checkpoint_ids != list(range(10)):
        raise ValueError(f"v1 expects PPO checkpoint ids 0..9, got {checkpoint_ids}")

    rng = np.random.default_rng(seed)
    pending: list[dict[str, Any]] = []
    for checkpoint_id in checkpoint_ids:
        names = sorted(by_checkpoint[checkpoint_id])
        if len(names) < 5:
            raise ValueError(f"checkpoint {checkpoint_id} has only {len(names)} eligible episodes")
        selected = [names[i] for i in rng.choice(len(names), size=5, replace=False)]
        # Alternating 2/3 and 3/2 yields exactly 25 uniform and 25 event-focused
        # references while retaining exactly five independent episodes per checkpoint.
        uniform_count = 2 if checkpoint_id % 2 == 0 else 3
        for local_index, name in enumerate(selected):
            group = h5["episodes"][name]
            length = int(group.attrs["episode_length"])
            if local_index < uniform_count:
                timestep = int(rng.integers(0, length - max_horizon + 1))
                kind = "uniform"
                selected_event = None
            else:
                timestep, selected_event = event_anchor(
                    group["rewards"][:], length, max_horizon, rng
                )
                kind = "reward_event"
            pending.append(
                {
                    "selection_kind": kind,
                    "episode_key": name,
                    "episode_id": int(group.attrs["episode_id"]),
                    "checkpoint_id": checkpoint_id,
                    "policy_train_step": int(group.attrs["policy_train_step"]),
                    "episode_seed": int(group.attrs["seed"]),
                    "timestep": timestep,
                    "episode_length": length,
                    "selection_event_timestep": selected_event,
                }
            )

    # Do not group output ordering by selection type or checkpoint.  The shuffle
    # is deterministic and the attributes retain all stratification information.
    order = rng.permutation(len(pending))
    references = [Reference(reference_id=i, **pending[int(j)]) for i, j in enumerate(order)]
    assert len(references) == 50
    assert Counter(r.selection_kind for r in references) == {"uniform": 25, "reward_event": 25}
    assert Counter(r.checkpoint_id for r in references) == {i: 5 for i in range(10)}
    assert len({r.episode_key for r in references}) == 50
    return references


def mutation_distances(horizon: int) -> tuple[int, ...]:
    distances = [distance for distance in (1, 2, 4, 8) if distance <= horizon]
    if len(distances) < 4 and horizon not in distances:
        distances.append(horizon)
    return tuple(sorted(set(distances)))


def sample_replacement(
    original: int,
    action_probabilities: np.ndarray,
    rng: np.random.Generator,
) -> int:
    probabilities = action_probabilities.copy()
    probabilities[original] = 0.0
    probabilities /= probabilities.sum()
    return int(rng.choice(len(probabilities), p=probabilities))


def make_candidates(
    reference_actions: np.ndarray,
    num_candidates: int,
    action_probabilities: np.ndarray,
    seed: int,
    fixed_mutation_distance: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    reference_actions = np.asarray(reference_actions, dtype=np.int16)
    horizon = len(reference_actions)
    distances = (
        (int(fixed_mutation_distance),)
        if fixed_mutation_distance is not None
        else mutation_distances(horizon)
    )
    rng = np.random.default_rng(seed)
    candidates = np.empty((num_candidates, horizon), dtype=np.int16)
    candidates[0] = reference_actions
    desired = np.resize(np.asarray(distances, dtype=np.int16), num_candidates - 1)
    rng.shuffle(desired)
    seen = {reference_actions.tobytes()}
    for candidate_index, distance_scalar in enumerate(desired, start=1):
        distance = int(distance_scalar)
        for _ in range(10_000):
            candidate = reference_actions.copy()
            positions = rng.choice(horizon, size=distance, replace=False)
            for position in positions:
                original = int(reference_actions[position])
                candidate[position] = sample_replacement(original, action_probabilities, rng)
            key = candidate.tobytes()
            if key not in seen:
                seen.add(key)
                candidates[candidate_index] = candidate
                break
        else:
            raise RuntimeError(
                f"could not create unique candidate at horizon={horizon}, distance={distance}"
            )
    mutation_mask = candidates != reference_actions[None, :]
    hamming_distance = mutation_mask.sum(axis=1, dtype=np.int16)
    assert int(hamming_distance[0]) == 0
    assert np.array_equal(np.sort(hamming_distance[1:]), np.sort(desired))
    assert len({row.tobytes() for row in candidates}) == num_candidates
    return candidates, mutation_mask, hamming_distance


def verify_transition(
    tap,
    group: h5py.Group,
    transition_index: int,
    reward: float,
    terminated: bool,
    truncated: bool,
) -> None:
    expected_observation = group["observations"][transition_index + 1]
    actual_observation = resize_dataset_observation(tap.last_observation)
    if not np.array_equal(actual_observation, expected_observation):
        max_difference = int(
            np.abs(actual_observation.astype(np.int16) - expected_observation.astype(np.int16)).max()
        )
        raise AssertionError(
            f"replay observation mismatch at transition {transition_index}; "
            f"max pixel difference={max_difference}"
        )
    if float(reward) != float(group["rewards"][transition_index]):
        raise AssertionError(f"replay reward mismatch at transition {transition_index}")
    if bool(terminated) != bool(group["terminated"][transition_index]):
        raise AssertionError(f"replay terminated mismatch at transition {transition_index}")
    if bool(truncated) != bool(group["truncated"][transition_index]):
        raise AssertionError(f"replay truncated mismatch at transition {transition_index}")


def restore_and_roll_out(
    env,
    tap,
    system_state,
    candidates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    num_candidates, horizon = candidates.shape
    rewards = np.zeros((num_candidates, horizon), dtype=np.float32)
    terminated = np.zeros((num_candidates, horizon), dtype=np.bool_)
    truncated = np.zeros((num_candidates, horizon), dtype=np.bool_)
    valid_steps = np.zeros(num_candidates, dtype=np.int16)
    for candidate_index, actions in enumerate(candidates):
        env.unwrapped.ale.restoreSystemState(system_state)
        for step, action in enumerate(actions):
            _, reward, term, trunc, _ = env.step(int(action))
            rewards[candidate_index, step] = float(reward)
            terminated[candidate_index, step] = bool(term)
            truncated[candidate_index, step] = bool(trunc)
            valid_steps[candidate_index] = step + 1
            if term or trunc:
                break
    return rewards, terminated, truncated, valid_steps


def write_array(group: h5py.Group, name: str, value: np.ndarray) -> None:
    value = np.asarray(value)
    kwargs: dict[str, Any] = {"data": value}
    if value.size:
        kwargs.update(compression="lzf", shuffle=True)
    group.create_dataset(name, **kwargs)


def summarize_output(path: Path) -> dict[str, Any]:
    by_horizon: dict[str, dict[str, Any]] = {}
    with h5py.File(path, "r") as h5:
        references = [h5["references"][name] for name in sorted(h5["references"])]
        for horizon in json.loads(h5.attrs["horizons_json"]):
            key = f"horizon_{int(horizon):04d}"
            informative = Counter()
            unique_counts: list[int] = []
            return_ranges: list[float] = []
            for reference in references:
                values = reference[key]["true_returns"][:]
                kind = str(reference.attrs["selection_kind"])
                unique_count = int(len(np.unique(values)))
                informative[kind] += int(unique_count > 1)
                unique_counts.append(unique_count)
                return_ranges.append(float(values.max() - values.min()))
            by_horizon[str(horizon)] = {
                "informative_references": int(sum(informative.values())),
                "informative_uniform": int(informative["uniform"]),
                "informative_reward_event": int(informative["reward_event"]),
                "mean_unique_true_returns": float(np.mean(unique_counts)),
                "mean_true_return_range": float(np.mean(return_ranges)),
            }
        return {
            "schema_version": str(h5.attrs["schema_version"]),
            "path": str(path),
            "references": int(h5.attrs["num_references"]),
            "candidates_per_reference": int(h5.attrs["num_candidates"]),
            "horizons": json.loads(h5.attrs["horizons_json"]),
            "selection_counts": dict(
                Counter(str(reference.attrs["selection_kind"]) for reference in references)
            ),
            "checkpoint_counts": dict(
                sorted(
                    Counter(int(reference.attrs["checkpoint_id"]) for reference in references).items()
                )
            ),
            "horizon_statistics": by_horizon,
        }


def build(args: argparse.Namespace, horizons: tuple[int, ...]) -> dict[str, Any]:
    source_path = args.source.resolve()
    output_path = args.output.resolve()
    manifest_path = args.manifest.resolve()
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    for path in (output_path, manifest_path):
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"output exists: {path}; pass --overwrite to replace it")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    if temporary_path.exists():
        if not args.overwrite:
            raise FileExistsError(f"temporary output exists: {temporary_path}")
        temporary_path.unlink()

    started = time.time()
    with h5py.File(source_path, "r") as source:
        if str(source.attrs["environment"]) != ENV_ID:
            raise ValueError(f"unexpected environment: {source.attrs['environment']}")
        if int(source.attrs["frameskip"]) != FRAME_SKIP:
            raise ValueError(f"unexpected frameskip: {source.attrs['frameskip']}")
        if float(source.attrs["repeat_action_probability"]) != REPEAT_ACTION_PROBABILITY:
            raise ValueError("source sticky-action setting differs from the configured environment")
        num_actions, action_counts, probabilities = action_distribution(source)
        references = select_references(source, max(horizons), args.seed)

        env, tap = make_collection_env(args.seed)
        try:
            if int(env.action_space.n) != num_actions:
                raise ValueError(
                    f"source has {num_actions} actions but environment has {env.action_space.n}"
                )
            with h5py.File(temporary_path, "w", libver="latest") as output:
                output.attrs.update(
                    schema_version=SCHEMA_VERSION,
                    created_unix=time.time(),
                    source_dataset=str(source_path),
                    source_split=str(source.attrs.get("split", "unknown")),
                    environment=ENV_ID,
                    frameskip=FRAME_SKIP,
                    repeat_action_probability=REPEAT_ACTION_PROBABILITY,
                    observation_shape=np.asarray((96, 96, 3), dtype=np.int16),
                    observation_dtype="uint8",
                    num_actions=num_actions,
                    num_references=len(references),
                    num_candidates=args.num_candidates,
                    horizons_json=json.dumps(horizons),
                    generation_seed=args.seed,
                    candidate_zero="recorded reference action sequence",
                    candidate_mutation_design=(
                        f"all non-reference candidates have Hamming distance "
                        f"{int(args.fixed_mutation_distance)}"
                        if args.fixed_mutation_distance is not None
                        else "v1 balanced Hamming distances from 1, 2, 4, 8 where valid"
                    ),
                    replacement_distribution="empirical source-test action frequencies, conditioned on replacement differing from the reference action",
                    reward_semantics="sum of immediate original unclipped ALE rewards over executed transitions; zero padded after done",
                    selection_design="25 uniform and 25 reward-event references; 5 independent episodes per PPO checkpoint",
                    test_status="development: source test split was also used for model validation",
                )
                write_array(output, "action_counts", action_counts)
                write_array(output, "action_probabilities", probabilities)
                reference_root = output.create_group("references", track_order=True)

                for completed, reference in enumerate(references, start=1):
                    source_group = source["episodes"][reference.episode_key]
                    observations = source_group["observations"]
                    actions = source_group["actions"][:]
                    env.reset(seed=reference.episode_seed)
                    initial_replay_observation = resize_dataset_observation(tap.last_observation)
                    if not np.array_equal(initial_replay_observation, observations[0]):
                        raise AssertionError(f"reset mismatch for {reference.episode_key}")
                    for transition_index in range(reference.timestep):
                        _, reward, term, trunc, _ = env.step(int(actions[transition_index]))
                        verify_transition(
                            tap, source_group, transition_index, reward, term, trunc
                        )
                        if term or trunc:
                            raise AssertionError("source episode ended before selected reference timestep")
                    system_state = env.unwrapped.ale.cloneSystemState()
                    initial_observation = observations[reference.timestep]
                    current_replay_observation = resize_dataset_observation(tap.last_observation)
                    if not np.array_equal(current_replay_observation, initial_observation):
                        raise AssertionError(f"anchor mismatch for {reference.episode_key}")

                    group = reference_root.create_group(f"reference_{reference.reference_id:04d}")
                    attrs = asdict(reference)
                    attrs["selection_event_timestep"] = (
                        -1 if reference.selection_event_timestep is None
                        else reference.selection_event_timestep
                    )
                    group.attrs.update(attrs)
                    write_array(group, "initial_observation", initial_observation)
                    write_array(group, "replay_prefix_actions", actions[: reference.timestep])

                    for horizon in horizons:
                        horizon_group = group.create_group(f"horizon_{horizon:04d}")
                        reference_actions = actions[
                            reference.timestep : reference.timestep + horizon
                        ].astype(np.int16, copy=True)
                        candidate_seed = (
                            int(args.seed)
                            + 1_000_003 * int(reference.reference_id)
                            + 10_007 * int(horizon)
                        )
                        candidates, mask, distances = make_candidates(
                            reference_actions,
                            args.num_candidates,
                            probabilities,
                            candidate_seed,
                            fixed_mutation_distance=args.fixed_mutation_distance,
                        )
                        rewards, terminated, truncated, valid_steps = restore_and_roll_out(
                            env, tap, system_state, candidates
                        )
                        # Candidate zero must reproduce the recorded source segment exactly.
                        expected_rewards = source_group["rewards"][
                            reference.timestep : reference.timestep + horizon
                        ]
                        expected_terminated = source_group["terminated"][
                            reference.timestep : reference.timestep + horizon
                        ]
                        expected_truncated = source_group["truncated"][
                            reference.timestep : reference.timestep + horizon
                        ]
                        if not np.array_equal(rewards[0], expected_rewards):
                            raise AssertionError("reference candidate reward replay mismatch")
                        if not np.array_equal(terminated[0], expected_terminated):
                            raise AssertionError("reference candidate termination replay mismatch")
                        if not np.array_equal(truncated[0], expected_truncated):
                            raise AssertionError("reference candidate truncation replay mismatch")

                        horizon_group.attrs.update(
                            horizon_actions=horizon,
                            horizon_ale_frames=horizon * FRAME_SKIP,
                            candidate_seed=candidate_seed,
                            mutation_distances_json=json.dumps(
                                [int(args.fixed_mutation_distance)]
                                if args.fixed_mutation_distance is not None
                                else mutation_distances(horizon)
                            ),
                        )
                        write_array(horizon_group, "reference_actions", reference_actions)
                        write_array(horizon_group, "candidate_actions", candidates)
                        write_array(horizon_group, "mutation_mask", mask)
                        write_array(horizon_group, "hamming_distance", distances)
                        write_array(horizon_group, "true_rewards", rewards)
                        write_array(horizon_group, "true_terminated", terminated)
                        write_array(horizon_group, "true_truncated", truncated)
                        write_array(horizon_group, "valid_steps", valid_steps)
                        write_array(
                            horizon_group,
                            "true_returns",
                            rewards.sum(axis=1, dtype=np.float32),
                        )
                    output.flush()
                    print(
                        f"[{completed:02d}/{len(references)}] {reference.selection_kind:12s} "
                        f"checkpoint={reference.checkpoint_id} episode={reference.episode_id} "
                        f"t={reference.timestep}",
                        flush=True,
                    )
                output.attrs["completed_unix"] = time.time()
                output.attrs["elapsed_seconds"] = time.time() - started
                output.flush()
        finally:
            env.close()

    os.replace(temporary_path, output_path)
    summary = summarize_output(output_path)
    summary["source_dataset"] = str(source_path)
    summary["generation_seed"] = int(args.seed)
    summary["elapsed_seconds"] = time.time() - started
    manifest_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def main() -> None:
    args = parse_args()
    horizons = validate_args(args)
    summary = build(args, horizons)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
