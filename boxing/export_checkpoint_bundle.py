#!/usr/bin/env python3
"""Prepare a relocatable WM + dual reward heads + two-policy release directory."""
import argparse
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from boxing.checkpoint_bundle import export_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('nfwm', 'lewm', 'smwm'), required=True)
    parser.add_argument('--world-model-checkpoint', type=Path, required=True)
    parser.add_argument('--reward-head-checkpoint', type=Path, required=True)
    parser.add_argument('--encoder-policy', type=Path, required=True)
    parser.add_argument('--predictor-policy', type=Path, required=True)
    parser.add_argument('--environment', choices=('ordinary', 'stochastic'), required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    result = export_bundle(args.model, args.world_model_checkpoint, args.reward_head_checkpoint,
                           {'encoder': args.encoder_policy, 'predictor': args.predictor_policy},
                           args.output_dir, args.environment)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
