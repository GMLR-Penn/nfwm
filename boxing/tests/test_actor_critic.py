"""CPU contract tests; no datasets, ROMs or downloaded checkpoints needed."""
import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from actor_critic.latent_actor_critic import LatentActorCritic
from actor_critic import evaluate_and_select
from boxing.checkpoint_bundle import export_bundle, load_bundle, sha256, bundle_file
from boxing import model_adapters


@pytest.mark.parametrize('tokens', [1, 152])
def test_actor_shape_gradients_and_state_dict(tokens):
    actor = LatentActorCritic(state_dim=192)
    assert sum(p.numel() for p in actor.parameters()) == 1844755
    states = [torch.randn(2, tokens, 192) for _ in range(3)]
    actions = [torch.tensor([0, 17]), torch.tensor([1, 3])]
    logits, value = actor(states, actions)
    assert logits.shape == (2, 18) and value.shape == (2,)
    assert actor._source_tokens(states, actions).shape == (2, 3 * tokens + 2, 256)
    (logits.square().mean() + value.square().mean()).backward()
    assert all(p.grad is not None for p in actor.parameters())
    assert not any(state.requires_grad for state in states)
    with pytest.raises(ValueError, match='action_history'):
        actor(states, actions + [actions[0]])
    clone = LatentActorCritic(state_dim=192)
    clone.load_state_dict(actor.state_dict(), strict=True)
    torch.testing.assert_close(clone(states, actions)[0], logits)


def test_model_loader_restores_working_directory(tmp_path, monkeypatch):
    checkpoint = tmp_path / 'weights.pt'
    checkpoint.touch()
    original = Path.cwd()
    def failing_loader(*args):
        import os
        os.chdir(tmp_path)
        raise RuntimeError('intentional')
    monkeypatch.setattr(model_adapters, 'load_nfwm', failing_loader)
    with pytest.raises(RuntimeError, match='intentional'):
        model_adapters.load_model('nfwm', checkpoint, torch.device('cpu'))
    assert Path.cwd() == original


def fake_bundle_inputs(tmp_path, model):
    checkpoint = tmp_path / 'original/checkpoints/model.pt'
    checkpoint.parent.mkdir(parents=True)
    torch.save({'weight': torch.ones(1)}, checkpoint)
    config = checkpoint.parent.parent / 'config.yaml' if model == 'smwm' else checkpoint.parent / 'config.yaml'
    config.write_text('model: {}\n')
    head = tmp_path / 'heads.pt'
    torch.save({'schema_version': 'frozen-boxing-world-model-dual-reward-heads-v1',
                'model_name': model, 'world_model_checkpoint_sha256': sha256(checkpoint),
                'encoder_input_contract': 'z[t] only; no action and no z[t+1]'}, head)
    policies = {}
    for reward in ['encoder', 'predictor']:
        path = tmp_path / f'{reward}.pt'
        torch.save({'schema_version': 'frozen-world-model-latent-actor-critic-v1',
                    'model_name': model, 'update': 2000,
                    'world_model_checkpoint_sha256': sha256(checkpoint),
                    'auxiliary_head_checkpoint_sha256': sha256(head),
                    'config': {'reward_head': reward}}, path)
        policies[reward] = path
    return checkpoint, head, policies


@pytest.mark.parametrize('model', ['nfwm', 'lewm', 'smwm'])
def test_bundle_relocation_and_tampering(tmp_path, model):
    checkpoint, head, policies = fake_bundle_inputs(tmp_path, model)
    output = tmp_path / 'export'
    exported = export_bundle(model, checkpoint, head, policies, output, 'stochastic')
    relocated = tmp_path / 'download_elsewhere'
    output.rename(relocated)
    loaded = load_bundle(relocated)
    assert loaded == exported and loaded['environment']['rom_opponent_noise_epsilon'] == 0.25
    assert all(not Path(p).is_absolute() for p in loaded['sha256'])
    with pytest.raises(ValueError, match='inside'):
        bundle_file(relocated, '../secret')
    (relocated / loaded['policies']['encoder']).write_bytes(b'corrupted')
    with pytest.raises(ValueError, match='checksum'):
        load_bundle(relocated)


def test_bundle_rejects_wrong_head_and_overwrite(tmp_path):
    checkpoint, head, policies = fake_bundle_inputs(tmp_path, 'nfwm')
    output = tmp_path / 'export'
    with pytest.raises(ValueError, match='policy'):
        export_bundle('nfwm', checkpoint, head,
                      {'encoder': policies['predictor'], 'predictor': policies['encoder']}, output, 'ordinary')
    assert not output.exists()
    export_bundle('nfwm', checkpoint, head, policies, output, 'ordinary')
    with pytest.raises(FileExistsError):
        export_bundle('nfwm', checkpoint, head, policies, output, 'ordinary')


def test_bundle_rejects_wrong_environment_and_missing_policy(tmp_path):
    checkpoint, head, policies = fake_bundle_inputs(tmp_path, 'nfwm')
    output = tmp_path / 'export'
    manifest = export_bundle('nfwm', checkpoint, head, policies, output, 'stochastic')
    manifest['environment']['frameskip'] = 4
    (output / 'bundle.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='environment'):
        load_bundle(output)
    manifest['environment']['frameskip'] = 5
    del manifest['policies']['encoder']
    (output / 'bundle.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='both'):
        load_bundle(output)


def test_selection_uses_only_dev_winner_on_disjoint_heldout(tmp_path, monkeypatch):
    output = tmp_path / 'evaluation'
    winner = str(tmp_path / 'selected_actor.pt')
    arguments = ['evaluate_and_select', '--model', 'nfwm',
                 '--world-model-checkpoint', str(tmp_path / 'world.pt'),
                 '--actor-run-dir', str(tmp_path / 'actors'), '--output-dir', str(output),
                 '--environment', 'stochastic', '--device', 'cpu']
    calls = []

    def fake_run(command, *, check):
        assert check
        calls.append(command)
        destination = Path(command[command.index('--output-dir') + 1])
        destination.mkdir(parents=True)
        selected = {'actor_checkpoint': winner, 'actor_update': 3000, 'mean_return': 10.0}
        (destination / 'results.json').write_text(json.dumps({'selected': selected}))

    monkeypatch.setattr(sys, 'argv', arguments)
    monkeypatch.setattr(evaluate_and_select.subprocess, 'run', fake_run)
    evaluate_and_select.main()
    assert len(calls) == 2
    dev, heldout = calls
    assert '--actor-run-dir' in dev and '--actor-checkpoint' not in dev
    assert '--actor-run-dir' not in heldout
    assert heldout[heldout.index('--actor-checkpoint') + 1] == winner
    assert dev[dev.index('--seed-start') + 1] == '310001'
    assert heldout[heldout.index('--seed-start') + 1] == '510001'
    assert heldout[heldout.index('--num-episodes') + 1] == '50'
    assert all(c[c.index('--rom-opponent-noise-epsilon') + 1] == '0.25' for c in calls)
    result = json.loads((output / 'selection.json').read_text())
    assert result['heldout_used_for_selection'] is False
    assert result['selected_checkpoint'] == winner
    with pytest.raises(SystemExit):
        evaluate_and_select.main()  # Never overwrite existing evaluation results.
    monkeypatch.setattr(sys, 'argv', arguments + ['--heldout-seed-start', '310001'])
    with pytest.raises(SystemExit):
        evaluate_and_select.main()  # Never reuse DEV seeds as held-out seeds.
    assert len(calls) == 2
