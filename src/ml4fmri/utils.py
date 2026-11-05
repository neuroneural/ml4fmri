"""
Shared types and helpers.
"""

import random

import numpy as np
import torch


# -----------------------------
# Reproducibility helpers
# -----------------------------

def _seed_everything(seed: int):
    """
    Seed the global RNGs (python, numpy, torch: CPU, CUDA, MPS).
    """
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # seeds both the CPU and (if present) all CUDA generators
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)  # MPS has its own generator; not covered above
        # TODO should we maybe add accelerate here? or maybe we only need it in the trainer as a function? where is it used in the code, do we need it?
