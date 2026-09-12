"""Independent per-head validation selection, with an untouched calibration audit."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

PARTITION_SEED = 20260908


def split_episodes(names, seed=PARTITION_SEED):
    names = sorted(names)
    if len(names) != len(set(names)) or len(names) < 2:
        raise ValueError('Need unique validation episodes for two disjoint partitions')
    order = np.random.default_rng(seed).permutation(len(names))
    half = len(names) // 2
    return sorted(names[i] for i in order[:half]), sorted(names[i] for i in order[half:])


def restrict_validation(dataset, seed=PARTITION_SEED):
    """Restrict a fresh BoxingDataset in memory; never modify the HDF5."""
    if dataset.h5_file is not None:
        raise ValueError('Partition validation before opening loaders')
    fit, audit = split_episodes(dataset.episode_names, seed)
    indices = [i for i, name in enumerate(dataset.episode_names) if name in set(fit)]
    dataset.episode_names = [dataset.episode_names[i] for i in indices]
    dataset.transition_lengths = dataset.transition_lengths[indices]
    dataset.clip_counts = dataset.clip_counts[indices]
    dataset.cumulative_counts = np.cumsum(dataset.clip_counts)
    if len(dataset) == 0:
        raise ValueError('No validation clips in head-selection partition')
    return {'seed': seed, 'selection_episodes': fit, 'audit_episodes': audit,
            'role': 'head selection and calibration fitting only; other half audit-only'}


def verify_selection_partition(selection, fit, audit, seed):
    partition = selection['validation_partition']
    if (partition['seed'] != seed or partition['selection_episodes'] != sorted(fit)
            or partition['audit_episodes'] != sorted(audit) or set(fit) & set(audit)):
        raise ValueError('Head selection must use only calibration-fit episodes, never audit episodes')
