"""BC initialization and state-conditioned, frozen-reference KL.

The reference sees exactly the same latent history as the current actor; it
never samples its own trajectory and never receives optimizer updates.
"""
import copy
from pathlib import Path

import torch
import torch.nn.functional as F

from boxing.stochastic.policy_support import tensor_digest


def conditional_kl(logits, reference_logits, weights):
    log_p = F.log_softmax(logits.float(), dim=-1)
    log_q = F.log_softmax(reference_logits.detach().float(), dim=-1)
    per_state = (log_p.exp() * (log_p - log_q)).sum(-1)
    return (weights.detach() * per_state).sum() / weights.detach().sum().clamp_min(1.0)


def actor_digest(actor):
    # Critic warmup may change ONLY critic_head, not queries or shared features.
    return tensor_digest([(k, v) for k, v in sorted(actor.state_dict().items())
                          if not k.startswith('critic_head.')])


def setup_bc_reference(actor, args, world_hash, state_shape, digest_file):
    args.bc_initialization_sha256 = None
    args.bc_reference_sha256 = None
    if not args.initialize_from_bc:
        if args.bc_reference_checkpoint or args.bc_reference_kl_coefficient or args.critic_warmup_updates:
            raise ValueError('Reference KL / critic warmup requires BC initialization')
        return None
    if args.training_mode != 'actor_critic':
        raise ValueError('BC initialization is distinct from resuming BC training')
    if args.behavior_cloning_coefficient != 0 or args.action_prior_kl_coefficient != 0:
        raise ValueError('This BC-init protocol excludes ongoing BC and global action-prior KL')
    if args.dropout != 0:
        raise ValueError('Exact frozen-reference protocol requires zero dropout')
    paths = [args.initialize_from_bc, args.bc_reference_checkpoint or args.initialize_from_bc]
    payloads = []
    for path in paths:
        p = torch.load(Path(path), map_location='cpu', weights_only=False)
        cfg = p['config']
        if not cfg.get('scratch_bc_run_id') or cfg.get('initialize_from_bc'):
            raise ValueError('Expected a scratch-trained BC reference, not an RL checkpoint')
        if (p['model_name'] != args.model or p['world_model_checkpoint_sha256'] != world_hash
                or cfg['training_mode'] != 'bc_only' or list(p['state_shape']) != list(state_shape)):
            raise ValueError('BC checkpoint model / world / training mode / latent shape mismatch')
        for key in ('context_size', 'num_actions', 'hidden_dim', 'attention_layers',
                    'attention_heads', 'attention_mlp_dim', 'action_embedding_dim',
                    'max_state_tokens', 'dropout'):
            if cfg[key] != getattr(args, key):
                raise ValueError('BC architecture mismatch: ' + key)
        if cfg.get('dataset_sha256') and cfg['dataset_sha256'] != args.dataset_sha256:
            raise ValueError('BC dataset content mismatch')
        if args.model == 'nfwm' and cfg.get('nfwm_encode_noise') != args.nfwm_encode_noise:
            raise ValueError('BC real-latent noise mismatch')
        payloads.append(p)
    args.initialize_from_bc = str(Path(paths[0]).resolve())
    args.bc_reference_checkpoint = str(Path(paths[1]).resolve())
    args.bc_initialization_sha256 = digest_file(Path(paths[0]))
    args.bc_reference_sha256 = digest_file(Path(paths[1]))
    if args.bc_initialization_sha256 != args.bc_reference_sha256:
        raise ValueError('Policy initialization must equal its exact frozen BC reference')
    actor.load_state_dict(payloads[0]['actor_critic_state_dict'], strict=True)
    reference = copy.deepcopy(actor).eval().requires_grad_(False)
    return reference


def set_critic_warmup(actor, warmup):
    actor.requires_grad_(not warmup)
    if warmup:
        actor.critic_head.requires_grad_(True)
