"""
RL Project - Surgical Robot Environment
-----------------------------------------------


This module implements Goal-conditioned actor and twin critic networks (PyTorch, written from scratch).

Inputs are the normalised observation concatenated with the normalised goal (Schaul et al.'s universal value function idea, as used by HER). 
Three hidden layers of 256 ReLU units follow Plappert et al. (2018).
"""
import torch
import torch.nn as nn


# create a reusable multi-layer perceptron (MLP) with the given input and output dimensions, hidden layers, and optional output activation function
def mlp(inp: int, out: int, hidden=(256, 256, 256), out_act=None):
    layers, d = [], inp
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, out))
    if out_act is not None:
        layers.append(out_act)
    return nn.Sequential(*layers)


class Actor(nn.Module):
    """Deterministic policy mu(s, g) -> a in [-1, 1]^act_dim."""

    def __init__(self, obs_dim, goal_dim, act_dim, hidden=(256, 256, 256)):
        super().__init__()
        self.net = mlp(obs_dim + goal_dim, act_dim, hidden, nn.Tanh())

    def forward(self, obs_goal):
        return self.net(obs_goal)


class Critic(nn.Module):
    """Two independent Q-heads Q1(s, g, a), Q2(s, g, a). DDPG uses only Q1; TD3 uses min(Q1, Q2) in targets."""

    def __init__(self, obs_dim, goal_dim, act_dim, hidden=(256, 256, 256)):
        super().__init__()
        self.q1 = mlp(obs_dim + goal_dim + act_dim, 1, hidden)
        self.q2 = mlp(obs_dim + goal_dim + act_dim, 1, hidden)

    def forward(self, obs_goal, act):
        x = torch.cat([obs_goal, act], dim=-1)
        return self.q1(x), self.q2(x)

    def q1_only(self, obs_goal, act):
        return self.q1(torch.cat([obs_goal, act], dim=-1))
