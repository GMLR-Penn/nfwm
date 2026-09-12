"""Paired random streams and observational (non-updating) gradient diagnostics."""
import contextlib
import hashlib
import torch

RNG_VERSION = 'boxing-bc-paired-streams-v1'


def stream_seed(seed, update, stream):
    key = f'{RNG_VERSION}:{seed}:{update}:{stream}'.encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], 'little') % (2**63 - 1)


@contextlib.contextmanager
def encoding_rng(device, seed, update):
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(stream_seed(seed, update, 'real_encoder'))
        if device.type == 'cuda':
            torch.cuda.default_generators[devices[0]].manual_seed(stream_seed(seed, update, 'real_encoder'))
        yield


def tensor_digest(tensors):
    digest = hashlib.sha256()
    for name, tensor in tensors:
        value = tensor.detach().cpu().contiguous()
        digest.update(str(name).encode())
        digest.update(str((tuple(value.shape), str(value.dtype))).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def gradient_diagnostics(terms, parameters):
    """Weighted component gradients before total-gradient clipping; never writes .grad."""
    parameters = tuple(p for p in parameters if p.requires_grad)
    gradients, squared_norms = {}, {}
    result = {}
    for name, term in terms.items():
        gradients[name] = (torch.autograd.grad(term, parameters, retain_graph=True, allow_unused=True)
                           if term.requires_grad else (None,) * len(parameters))
        squares = [g.detach().float().square().sum() for g in gradients[name] if g is not None]
        norm2 = float(torch.stack(squares).sum()) if squares else 0.0
        squared_norms[name] = norm2
        result[f'gradient_norm_{name}'] = norm2**0.5
    if 'bc' in terms and 'policy' in terms:
        dot_terms = [(a.detach().float() * b.detach().float()).sum()
                     for a, b in zip(gradients['bc'], gradients['policy'])
                     if a is not None and b is not None]
        dot = float(torch.stack(dot_terms).sum()) if dot_terms else 0.0
        denom = (squared_norms['bc'] * squared_norms['policy'])**0.5
        result['gradient_cosine_bc_policy'] = dot / denom if denom > 0 else None
        result['gradient_ratio_bc_policy'] = ((squared_norms['bc'] / squared_norms['policy'])**0.5
                                              if squared_norms['policy'] > 0 else None)
    return result


def check_resume_protocol(saved, current):
    # Output location, logging cadence, diagnostics and target update may change.
    # Earlier checkpoints predate the flag and used sampled policy inputs.
    if saved.get('imagined_policy_input', 'sample') != current.get('imagined_policy_input', 'sample'):
        raise ValueError('Resume protocol mismatch for imagined_policy_input')
    for key, default in {'bc_initialization_sha256': None, 'bc_reference_sha256': None,
                         'bc_reference_kl_coefficient': 0.0, 'critic_warmup_updates': 0,
                         'scratch_bc_run_id': None}.items():
        if saved.get(key, default) != current.get(key, default):
            raise ValueError('Resume protocol mismatch for ' + key)
    keys = ['model', 'dataset', 'seed', 'paired_rng_version', 'actor_initial_sha256',
            'training_mode', 'reward_head', 'nfwm_encode_noise', 'batch_size',
            'episodes_per_batch', 'horizon', 'context_size', 'num_actions',
            'hidden_dim', 'attention_layers', 'attention_heads', 'attention_mlp_dim',
            'action_embedding_dim', 'max_state_tokens', 'dropout', 'learning_rate',
            'weight_decay', 'gamma', 'lambda_return', 'entropy_coefficient',
            'advantage_normalization', 'value_coefficient', 'behavior_cloning_coefficient',
            'action_prior_kl_coefficient', 'max_grad_norm', 'return_range_ema_rate',
            'return_range_low_percentile', 'return_range_high_percentile', 'return_range_min_scale']
    for key in keys:
        if str(saved.get(key)) != str(current.get(key)):
            raise ValueError(f'Resume protocol mismatch for {key}: {saved.get(key)!r} != {current.get(key)!r}')
