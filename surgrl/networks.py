"""Goal-conditioned actor and twin critic networks (PyTorch, written from scratch).

Inputs are the normalised observation concatenated with the normalised goal (Schaul et al.'s universal value
function idea, as used by HER). Three hidden layers of 256 ReLU units follow Plappert et al. (2018).
"""

import torch
import torch.nn as nn


def mlp(inp: int, out: int, hidden=(256, 256, 256), out_act=None) -> nn.Sequential:
    """Build a multi-layer perceptron (MLP) with ReLU hidden layers.

    Args:
        inp: Size of the input vector.
        out: Size of the output vector.
        hidden: Width of each hidden layer, in order.
        out_act: Optional activation module put after the last linear layer (e.g. ``nn.Tanh()``).

    Returns:
        The network as an ``nn.Sequential``.
    """
    layers, d = [], inp
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, out))
    if out_act is not None:
        layers.append(out_act)
    return nn.Sequential(*layers)


class Actor(nn.Module):
    """Deterministic policy mu(s, g), giving an action in [-1, 1]^act_dim.

    Args:
        obs_dim: Size of the observation vector.
        goal_dim: Size of the goal vector.
        act_dim: Size of the action vector.
        hidden: Width of each hidden layer.

    Attributes:
        net (nn.Sequential): The MLP, with a tanh at the end to keep actions in [-1, 1].
    """

    def __init__(self, obs_dim: int, goal_dim: int, act_dim: int, hidden=(256, 256, 256)):
        """Create the layers (the arguments are described above)."""
        super().__init__()
        self.net = mlp(obs_dim + goal_dim, act_dim, hidden, nn.Tanh())

    def forward(self, obs_goal: torch.Tensor) -> torch.Tensor:
        """Return the action for a batch of inputs.

        Args:
            obs_goal: Normalised observation and goal, concatenated, shape (batch, obs_dim + goal_dim).

        Returns:
            Actions, shape (batch, act_dim), each value in [-1, 1].
        """
        return self.net(obs_goal)


class Critic(nn.Module):
    """Two independent Q-heads Q1(s, g, a) and Q2(s, g, a).

    DDPG uses only Q1. TD3 uses min(Q1, Q2) in its targets, so the over-optimism of one head is cut by the other.

    Args:
        obs_dim: Size of the observation vector.
        goal_dim: Size of the goal vector.
        act_dim: Size of the action vector.
        hidden: Width of each hidden layer (both heads).

    Attributes:
        q1 (nn.Sequential): First Q-head.
        q2 (nn.Sequential): Second Q-head, same shape, its own weights.
    """

    def __init__(self, obs_dim: int, goal_dim: int, act_dim: int, hidden=(256, 256, 256)):
        """Create the two heads (the arguments are described above)."""
        super().__init__()
        self.q1 = mlp(obs_dim + goal_dim + act_dim, 1, hidden)
        self.q2 = mlp(obs_dim + goal_dim + act_dim, 1, hidden)

    def forward(self, obs_goal: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return both Q-values.

        Args:
            obs_goal: Normalised observation and goal, shape (batch, obs_dim + goal_dim).
            act: Actions, shape (batch, act_dim).

        Returns:
            A tuple (q1, q2), each of shape (batch, 1).
        """
        x = torch.cat([obs_goal, act], dim=-1)
        return self.q1(x), self.q2(x)

    def q1_only(self, obs_goal: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Return Q1 only, which is what the actor loss needs.

        Args:
            obs_goal: Normalised observation and goal, shape (batch, obs_dim + goal_dim).
            act: Actions, shape (batch, act_dim).

        Returns:
            Q1 values, shape (batch, 1).
        """
        return self.q1(torch.cat([obs_goal, act], dim=-1))
