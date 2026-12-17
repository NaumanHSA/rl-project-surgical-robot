"""This module implements a running mean/std normaliser for observations and goals (implemented from scratch).

Inputs are clipped to +-clip_obs before the statistics are updated, then normalised as:
    x_norm = clip((x - mean) / std, -clip_range, clip_range)
following the multi-goal robotics set-up of Plappert et al. (2018).
"""

import numpy as np
import torch


class Normalizer:
    # initialise the normaliser with the given size, epsilon for numerical stability, clipping range for normalised values, 
    # and clipping range for raw observations
    def __init__(self, size: int, eps: float = 1e-2, clip_range: float = 5.0, clip_obs: float = 200.0):
        self.size, self.eps, self.clip_range, self.clip_obs = size, eps, clip_range, clip_obs
        self.sum = np.zeros(size, np.float64)
        self.sumsq = np.zeros(size, np.float64)
        self.count = 0
        self.mean = np.zeros(size, np.float32)
        self.std = np.ones(size, np.float32)

    def update(self, x: np.ndarray):
        """Here we update the running mean and std with a new batch of observations or goals. The input x is clipped to +-clip_obs before updating."""
        x = np.clip(np.asarray(x, np.float64).reshape(-1, self.size), -self.clip_obs, self.clip_obs)
        self.sum += x.sum(0)
        self.sumsq += (x ** 2).sum(0)
        self.count += x.shape[0]
        self.mean = (self.sum / self.count).astype(np.float32)
        var = np.maximum(self.eps ** 2, self.sumsq / self.count - (self.sum / self.count) ** 2)
        self.std = np.sqrt(var).astype(np.float32)

    def normalize(self, x):
        """Normalise a NumPy array or a torch tensor (returns the same type)."""
        if isinstance(x, torch.Tensor):
            mean = torch.as_tensor(self.mean, device=x.device)
            std = torch.as_tensor(self.std, device=x.device)
            x = torch.clamp(x, -self.clip_obs, self.clip_obs)
            return torch.clamp((x - mean) / std, -self.clip_range, self.clip_range)
        x = np.clip(x, -self.clip_obs, self.clip_obs)
        return np.clip((x - self.mean) / self.std, -self.clip_range, self.clip_range).astype(np.float32)

    def state_dict(self):
        return dict(sum=self.sum, sumsq=self.sumsq, count=self.count, mean=self.mean, std=self.std)

    def load_state_dict(self, d):
        for k, v in d.items():
            setattr(self, k, v)
