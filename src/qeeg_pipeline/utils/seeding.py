"""Global seeding so every run is reproducible.

Call ``set_seed(cfg["random_seed"])`` once at the start of every script, and pass
``seed_worker`` / a seeded ``torch.Generator`` to every PyTorch DataLoader.
"""
from __future__ import annotations

import logging
import os
import random

import numpy as np
import torch

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch, and request deterministic kernels."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    logger.info("Seeded all RNGs with %d", seed)


def seed_worker(worker_id: int) -> None:
    """DataLoader ``worker_init_fn``: derive each worker's seed from torch's base seed."""
    worker_seed = torch.initial_seed() % 2**32  # not-a-channel-count
    np.random.seed(worker_seed)
    random.seed(worker_seed)
