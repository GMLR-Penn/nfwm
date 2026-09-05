"""Portable, checksummed Boxing inference bundles (no dataset or ROM inside)."""
from pathlib import Path
import hashlib
import json
import shutil

import torch

SCHEMA = 'boxing-policy-bundle-v1'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def bundle_file(directory, relative):
    directory = Path(directory).expanduser().resolve()
    path = (directory / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(directory):
        raise ValueError('Bundle paths must stay inside the bundle directory')
    return path


def load_bundle(directory):
    directory = Path(directory).expanduser().resolve()
    manifest = json.loads((directory / 'bundle.json').read_text())
    if manifest.get('schema_version') != SCHEMA:
        raise ValueError('Unsupported checkpoint bundle schema')
    if manifest.get('model') not in {'nfwm', 'lewm', 'smwm'}:
        raise ValueError('Unsupported bundle model')
    if set(manifest.get('policies', {})) != {'encoder', 'predictor'}:
        raise ValueError('Bundle must contain both encoder and predictor policies')
    environment = manifest.get('environment', {})
    variant = environment.get('variant')
    expected_noise = 0.25 if variant == 'stochastic' else None
    if (variant not in {'ordinary', 'stochastic'}
            or environment.get('game') != 'boxing'
            or environment.get('frameskip') != 5
            or environment.get('rom_opponent_noise_epsilon') != expected_noise):
        raise ValueError('Unsupported bundle environment contract')
    for relative, expected in manifest['sha256'].items():
        if sha256(bundle_file(directory, relative)) != expected:
            raise ValueError(f'Bundle checksum mismatch: {relative}')
    required = [manifest['world_model_checkpoint'], manifest['world_model_config'],
                manifest['reward_heads_checkpoint'], *manifest['policies'].values()]
    for relative in required:
        if relative not in manifest['sha256']:
            raise ValueError(f'Unverified bundle file: {relative}')
        bundle_file(directory, relative)
    return manifest


def export_bundle(model, world_checkpoint, head_checkpoint, policies, output_dir, environment):
    """Copy trusted checkpoints unchanged, retaining their original hash links."""
    world_checkpoint = Path(world_checkpoint).expanduser().resolve()
    head_checkpoint = Path(head_checkpoint).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f'Use a new bundle directory: {output}')
    if model not in {'nfwm', 'lewm', 'smwm'} or environment not in {'ordinary', 'stochastic'}:
        raise ValueError('Unsupported model/environment')
    config = (world_checkpoint.parent.parent if model == 'smwm' else world_checkpoint.parent) / 'config.yaml'
    if not config.is_file():
        raise FileNotFoundError(f'Missing world-model architecture configuration: {config}')
    world_hash, head_hash = sha256(world_checkpoint), sha256(head_checkpoint)
    heads = torch.load(head_checkpoint, map_location='cpu', weights_only=False)
    if (heads.get('schema_version') != 'frozen-boxing-world-model-dual-reward-heads-v1'
            or heads.get('model_name') != model
            or heads.get('world_model_checkpoint_sha256') != world_hash
            or heads.get('encoder_input_contract') != 'z[t] only; no action and no z[t+1]'):
        raise ValueError('Reward-head checkpoint does not match this WM/current-state contract')
    if set(policies) != {'encoder', 'predictor'}:
        raise ValueError('Provide both separately trained policies')
    updates = {}
    for reward_head, path in policies.items():
        actor = torch.load(Path(path), map_location='cpu', weights_only=False)
        if (actor.get('schema_version') != 'frozen-world-model-latent-actor-critic-v1'
                or actor.get('model_name') != model
                or actor.get('world_model_checkpoint_sha256') != world_hash
                or actor.get('auxiliary_head_checkpoint_sha256') != head_hash
                or actor['config'].get('reward_head') != reward_head
                or actor['config'].get('training_mode', 'actor_critic') != 'actor_critic'):
            raise ValueError(f'{reward_head} policy does not match the model/head checkpoints')
        updates[reward_head] = int(actor['update'])
    world_name = 'world_model/checkpoints/model.ckpt' if model == 'smwm' else 'world_model/checkpoints/model.pt'
    config_name = 'world_model/config.yaml' if model == 'smwm' else 'world_model/checkpoints/config.yaml'
    entries = {world_name: world_checkpoint, config_name: config,
               'reward_heads/last.pt': head_checkpoint,
               **{f'policies/{head}.pt': Path(path) for head, path in policies.items()}}
    for name, source in entries.items():
        destination = output / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    manifest = {'schema_version': SCHEMA, 'model': model,
                'world_model_checkpoint': world_name, 'world_model_config': config_name,
                'reward_heads_checkpoint': 'reward_heads/last.pt',
                'policies': {head: f'policies/{head}.pt' for head in policies},
                'policy_updates': updates,
                'environment': {'game': 'boxing', 'variant': environment, 'frameskip': 5,
                                'rom_opponent_noise_epsilon': 0.25 if environment == 'stochastic' else None},
                'sha256': {name: sha256(output / name) for name in entries}}
    (output / 'bundle.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    return manifest
