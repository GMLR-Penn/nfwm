#!/usr/bin/env python3
"""Select on real-environment DEV returns, then evaluate once on held-out seeds."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('nfwm', 'lewm', 'smwm'), required=True)
    parser.add_argument('--world-model-checkpoint', type=Path, required=True)
    parser.add_argument('--actor-run-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--environment', choices=('ordinary', 'stochastic'), required=True)
    parser.add_argument('--checkpoint-spec', default='all')
    parser.add_argument('--dev-episodes', type=int, default=30)
    parser.add_argument('--heldout-episodes', type=int, default=50)
    parser.add_argument('--dev-seed-start', type=int, default=310001)
    parser.add_argument('--heldout-seed-start', type=int, default=510001)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--rom-opponent-rom-path', type=Path)
    args = parser.parse_args()
    dev_seeds = set(range(args.dev_seed_start, args.dev_seed_start + args.dev_episodes))
    heldout_seeds = set(range(args.heldout_seed_start, args.heldout_seed_start + args.heldout_episodes))
    if not dev_seeds or not heldout_seeds or dev_seeds & heldout_seeds:
        parser.error('DEV and held-out seed sets must be nonempty and disjoint')
    output = args.output_dir.expanduser().resolve()
    if output.exists():
        parser.error('Use a new output directory to preserve previous results')
    command = [sys.executable, str(Path(__file__).with_name('evaluate_boxing_closed_loop.py')),
               '--model', args.model, '--world-model-checkpoint', str(args.world_model_checkpoint.resolve()),
               '--device', args.device, '--episode-batch-size', '10', '--bootstrap-samples', '5000']
    if args.environment == 'stochastic':
        command += ['--rom-opponent-noise-epsilon', '0.25']
    if args.rom_opponent_rom_path:
        command += ['--rom-opponent-rom-path', str(args.rom_opponent_rom_path.resolve())]
    subprocess.run(command + ['--actor-run-dir', str(args.actor_run_dir.resolve()),
                             '--checkpoint-spec', args.checkpoint_spec, '--output-dir', str(output / 'dev'),
                             '--num-episodes', str(args.dev_episodes), '--seed-start', str(args.dev_seed_start)], check=True)
    selected = json.loads((output / 'dev/results.json').read_text())['selected']
    subprocess.run(command + ['--actor-checkpoint', selected['actor_checkpoint'],
                             '--output-dir', str(output / 'heldout'),
                             '--num-episodes', str(args.heldout_episodes), '--seed-start', str(args.heldout_seed_start)], check=True)
    result = {'selected_update': selected['actor_update'], 'selected_checkpoint': selected['actor_checkpoint'],
              'selection_metric': 'dev_mean_real_return', 'heldout_used_for_selection': False,
              'dev': selected, 'heldout': json.loads((output / 'heldout/results.json').read_text())['selected']}
    (output / 'selection.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
