"""Running mean/std normaliser for observations and goals (implemented from scratch).

Inputs are clipped to +-clip_obs before the statistics are updated, then normalised as::

    x_norm = clip((x - mean) / std, -clip_range, clip_range)

following the multi-goal robotics set-up of Plappert et al. (2018).
"""

import numpy as np
import torch


class Normalizer:
    """Keeps running sums of x and x**2 and rescales inputs to roughly zero mean and unit spread.

    Args:
        size: Length of the vectors to normalise.
        eps: Smallest standard deviation allowed, so a feature that never changes is not divided by 0.
        clip_range: Normalised values are clipped to [-clip_range, clip_range].
        clip_obs: Raw values are clipped to [-clip_obs, clip_obs] before anything else.

    Attributes:
        sum (np.ndarray): Running sum of the inputs, float64.
        sumsq (np.ndarray): Running sum of the squared inputs, float64.
        count (int): Number of vectors seen so far.
        mean (np.ndarray): Current mean, float32.
        std (np.ndarray): Current standard deviation, float32.
    """

    def __init__(self, size: int, eps: float = 1e-2, clip_range: float = 5.0, clip_obs: float = 200.0):
        """Start with mean 0 and standard deviation 1 (the arguments are described above)."""
        self.size, self.eps, self.clip_range, self.clip_obs = size, eps, clip_range, clip_obs
        self.sum = np.zeros(size, np.float64)
        self.sumsq = np.zeros(size, np.float64)
        self.count = 0
        self.mean = np.zeros(size, np.float32)
        self.std = np.ones(size, np.float32)

    def update(self, x: np.ndarray) -> None:
        """Add a batch of vectors to the running statistics.

        Args:
            x: Array whose last dimension is ``size`` (any leading shape). It is clipped to +-clip_obs first.
        """
        x = np.clip(np.asarray(x, np.float64).reshape(-1, self.size), -self.clip_obs, self.clip_obs)
        self.sum += x.sum(0)
        self.sumsq += (x**2).sum(0)
        self.count += x.shape[0]
        self.mean = (self.sum / self.count).astype(np.float32)
        var = np.maximum(self.eps**2, self.sumsq / self.count - (self.sum / self.count) ** 2)
        self.std = np.sqrt(var).astype(np.float32)

    def normalize(self, x):
        """Normalise a NumPy array or a torch tensor.

        Args:
            x: ``np.ndarray`` or ``torch.Tensor`` whose last dimension is ``size``.

        Returns:
            The normalised values, of the same type as ``x`` (a float32 array for NumPy input; a tensor on the same
            device for torch input).
        """
        if isinstance(x, torch.Tensor):
            mean = torch.as_tensor(self.mean, device=x.device)
            std = torch.as_tensor(self.std, device=x.device)
            x = torch.clamp(x, -self.clip_obs, self.clip_obs)
            return torch.clamp((x - mean) / std, -self.clip_range, self.clip_range)
        x = np.clip(x, -self.clip_obs, self.clip_obs)
        return np.clip((x - self.mean) / self.std, -self.clip_range, self.clip_range).astype(np.float32)

    def state_dict(self) -> dict:
        """Return the statistics, to be saved inside a checkpoint.

        Returns:
            A dict with keys sum, sumsq, count, mean and std.
        """
        return dict(sum=self.sum, sumsq=self.sumsq, count=self.count, mean=self.mean, std=self.std)

    def load_state_dict(self, d: dict) -> None:
        """Restore the statistics saved by :meth:`state_dict`.

        Args:
            d: The dict returned by :meth:`state_dict`.
        """
        for k, v in d.items():
            setattr(self, k, v)
