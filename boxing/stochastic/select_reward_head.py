"""Reward-first predictor checkpoint selection, then independent termination audit.

Candidate ranking uses natural reward SmoothL1 only. The termination gate uses
two episode-disjoint cross-fit folds within the selection half of validation.
The other half is used once, after selection, to audit the fitted calibration.
An audit failure stops this run; it never triggers another checkpoint search.
"""
import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from boxing.model_adapters import load_model
from boxing.stochastic.train_reward_head import (
    BoxingDataset, atomic_json, atomic_torch_save, autocast_context,
    frozen_latents, predict_heads, sha256, validate_dataset,
)
from boxing.stochastic.reward_heads import load_predictor_head
from boxing.stochastic.validation_partition import split_episodes, verify_selection_partition
from boxing.stochastic.termination_calibration import (
    SCHEMA, calibrated_logits, fit_platt, probability_metrics,
)

DEFAULT_GATE = {
    "fold_seed": 20261009, "minimum_positives_per_fold": 10,
    "nll_ratio_to_constant_max": 1.25, "brier_ratio_to_constant_max": 1.25,
    "mean_probability_prevalence_ratio_min": 0.25,
    "mean_probability_prevalence_ratio_max": 4.0,
}


def collect(model_name, model, dataset, names, device, batch_size, workers, seed):
    indices, membership, offset = [], [], 0
    for name, count in zip(dataset.episode_names, dataset.clip_counts):
        if name in set(names):
            indices.extend(range(offset, offset + int(count)))
            membership.extend([name] * int(count))
        offset += int(count)
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size,
                        shuffle=False, num_workers=workers)
    rows = {key: [] for key in ("logits", "targets", "rewards", "reward_targets")}
    torch.manual_seed(seed)
    with torch.no_grad():
        for batch in loader:
            z, a = frozen_latents(model_name, model, batch, device, 3, float(model_name == "nfwm"))
            with autocast_context(device):
                pred = predict_heads(model_name, model, z, a)["predictor"]
            rows["logits"].append(pred["termination_logit"][:, 2].float().cpu())
            rows["targets"].append(batch["termination"][:, 2].float())
            rows["rewards"].append(pred["reward"][:, 2].float().cpu())
            rows["reward_targets"].append(batch["reward"][:, 2].float())
    return {k: torch.cat(v) for k, v in rows.items()} | {"episode_ids": np.asarray(membership)}


def cross_fit_gate(logits, targets, episode_ids, folds, pos_weight, rule):
    if not torch.isfinite(logits).all():
        return {"passed": False, "reason": "nonfinite termination logits"}
    if len(folds) != 2 or folds[0] & folds[1] or set(episode_ids) != folds[0] | folds[1]:
        raise ValueError("Cross-fit folds must partition selection episodes")
    oof, constant, reports = torch.empty_like(logits), torch.empty_like(logits), []
    for held_names in folds:
        held = torch.from_numpy(np.isin(episode_ids, list(held_names)))
        fit = ~held
        if min(int(targets[fit].sum()), int(targets[held].sum())) < rule["minimum_positives_per_fold"]:
            return {"passed": False, "reason": "too few positive transitions per fold"}
        params = fit_platt(logits[fit], targets[fit], pos_weight)
        oof[held] = calibrated_logits(logits[held], params)
        constant[held] = torch.logit(targets[fit].double().mean().clamp(1e-8, 1 - 1e-8)).float()
        reports.append({"held_episodes": sorted(held_names), "parameters": params})
    metrics, baseline = probability_metrics(oof, targets), probability_metrics(constant, targets)
    ratio = metrics["probability_mean"] / metrics["prevalence"]
    checks = {
        "finite": bool(torch.isfinite(oof).all()),
        "nll": metrics["nll"] <= rule["nll_ratio_to_constant_max"] * baseline["nll"],
        "brier": metrics["brier"] <= rule["brier_ratio_to_constant_max"] * baseline["brier"],
        "mean_rate": rule["mean_probability_prevalence_ratio_min"] <= ratio <= rule["mean_probability_prevalence_ratio_max"],
    }
    return {"passed": all(checks.values()), "checks": checks, "cross_fit": metrics,
            "constant_baseline": baseline, "probability_prevalence_ratio": ratio, "folds": reports}


def ranked_candidates(rows, epochs):
    if [r["epoch"] for r in rows] != list(range(1, epochs + 1)):
        raise ValueError("Need all completed head epochs before selection")
    for row in rows:
        loss = row["natural_predictor_reward_smooth_l1"]
        if row["world_model_gradients"] != 0 or not math.isfinite(loss) or loss < 0:
            raise ValueError("Invalid reward loss or unfrozen world model")
    return sorted(rows, key=lambda r: (r["natural_predictor_reward_smooth_l1"], r["epoch"]))


def select(args):
    directory = args.head_run.resolve()
    output = directory / "selection"
    if output.exists():
        raise FileExistsError("Selection already attempted; inspect its audit rather than silently reselecting")
    config = json.loads((directory / "config.json").read_text())
    complete = json.loads((directory / "COMPLETE").read_text())
    if complete["epoch"] != args.epochs or complete["model_name"] != args.model:
        raise ValueError("Head training is not complete for the requested model/budget")
    world_path, validation_path = args.world_model_checkpoint.resolve(), args.validation_dataset.resolve()
    validate_dataset(validation_path, "test")
    world_hash = sha256(world_path)
    if world_hash != complete["world_model_checkpoint_sha256"]:
        raise ValueError("World model differs from head training")
    dataset = BoxingDataset(validation_path, frameskip=5, num_steps=4)
    partition = config["validation_partition"]
    fit_names, audit_names = split_episodes(dataset.episode_names, partition["seed"])
    verify_selection_partition(config, fit_names, audit_names, partition["seed"])
    if min(len(fit_names), len(audit_names)) < 20:
        raise ValueError("At least 20 episodes per selection/audit partition are required")
    rule = DEFAULT_GATE.copy()
    shuffled = np.random.default_rng(rule["fold_seed"]).permutation(fit_names)
    folds = [set(shuffled[:len(shuffled) // 2]), set(shuffled[len(shuffled) // 2:])]
    metrics = [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines() if line.strip()]
    candidates = ranked_candidates(metrics, args.epochs)
    device = torch.device(args.device)
    model, _ = load_model(args.model, world_path, device)
    model.eval().requires_grad_(False)
    output.mkdir()
    checks = []
    selected_payload = None
    for row in candidates:
        path = directory / f'checkpoints/heads_epoch_{row["epoch"]:03d}.pt'
        payload = load_predictor_head(path, model=model, expected_model=args.model,
                                      expected_world_model_sha256=world_hash)
        if payload.get("validation_partition") != partition:
            raise ValueError("Candidate uses a different validation partition")
        if args.model == "nfwm" and payload["args"]["nfwm_noisy_frame_probability"] != 1.0:
            raise ValueError("NFWM predictor head must use matched noisy real encodings")
        weight = float(payload["args"]["termination_pos_weight"])
        fit = collect(args.model, model, dataset, fit_names, device, args.batch_size,
                      args.num_workers, partition["seed"] + 1)
        gate = cross_fit_gate(fit["logits"], fit["targets"], fit["episode_ids"], folds, weight, rule)
        if not torch.isfinite(fit["rewards"]).all():
            gate = gate | {"passed": False, "reason": "nonfinite reward outputs"}
        checks.append({"epoch": row["epoch"], "reward_loss": row["natural_predictor_reward_smooth_l1"], **gate})
        atomic_json(output / "candidate_checks.json", {"gate": rule, "checks": checks})
        if gate["passed"]:
            selected_payload = payload
            break
    if selected_payload is None:
        atomic_json(output / "FAILED.json", {"reason": "No termination-eligible checkpoint"})
        raise RuntimeError("All termination candidates failed; policy must not start")
    excluded = {"optimizer_state_dict", "scheduler_state_dict", "torch_rng_state", "cuda_rng_state",
                "loader_rng_state", "encoder_head_state_dict"}
    inference = {k: v for k, v in selected_payload.items() if k not in excluded}
    inference.update(resumable=False, training_completed_epoch=args.epochs,
                     selected_epochs={"predictor": row["epoch"]})
    selected = output / "selected.pt"
    atomic_torch_save(selected, inference)
    selected_hash = sha256(selected)
    atomic_json(output / "selection.json", {
        "rule": "Minimum natural reward SmoothL1 among cross-fit termination-eligible checkpoints",
        "epoch": row["epoch"], "reward_loss": row["natural_predictor_reward_smooth_l1"],
        "selected_checkpoint_sha256": selected_hash, "validation_partition": partition,
        "policy_returns_used": False, "audit_used_for_selection": False,
        "gate": rule, "candidate_checks": checks,
    })
    params = fit_platt(fit["logits"], fit["targets"], weight)
    audit = collect(args.model, model, dataset, audit_names, device, args.batch_size,
                    args.num_workers, partition["seed"] + 2)
    raw = probability_metrics(audit["logits"], audit["targets"])
    analytic = probability_metrics(audit["logits"] - math.log(weight), audit["targets"])
    calibrated = probability_metrics(calibrated_logits(audit["logits"], params), audit["targets"])
    passed = (calibrated["positives"] >= 20 and calibrated["nll"] <= raw["nll"] + 1e-6
              and calibrated["brier"] <= raw["brier"] + 1e-6
              and torch.isfinite(audit["rewards"]).all().item())
    calibration = {
        "schema_version": SCHEMA, "model_name": args.model,
        "world_model_checkpoint_sha256": world_hash, "auxiliary_head_checkpoint_sha256": selected_hash,
        "fit_episodes": fit_names, "audit_episodes": audit_names, "seed": partition["seed"],
        "pos_weight": weight, "nfwm_encode_noise": args.model == "nfwm", "audit_passed": bool(passed),
        "method": "Monotone Platt mapping initialized by analytic -log(pos_weight) correction",
        "heads": {"predictor": {"parameters": params, "audit": {
            "raw": raw, "analytic_only": analytic, "calibrated": calibrated,
            "prevalence_warning": not 0.25 <= calibrated["probability_mean"] / calibrated["prevalence"] <= 4.0,
        }}},
    }
    atomic_json(output / "termination_calibration.json", calibration)
    if not passed:
        atomic_json(output / "FAILED.json", {"reason": "Independent calibration audit failed; no reselection"})
        raise RuntimeError("Independent audit failed; review before policy training")
    atomic_json(output / "COMPLETE", {"epoch": row["epoch"], "head_sha256": selected_hash})
    print(json.dumps({"selected_epoch": row["epoch"], "output": str(output)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("nfwm", "lewm", "smwm"), required=True)
    parser.add_argument("--head-run", type=Path, required=True)
    parser.add_argument("--world-model-checkpoint", type=Path, required=True)
    parser.add_argument("--validation-dataset", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    select(parser.parse_args())


if __name__ == "__main__":
    main()
