"""This module contains the QFilterAgent and TD3BCAgent classes, which implement alternative actor losses for learning 
from expert demonstrations in reinforcement learning tasks. 

These agents extend the GoalActorCritic class and modify the actor_loss method to incorporate demonstration data in different ways.
"""

import torch

from surgrl.agent import GoalActorCritic


class QFilterAgent(GoalActorCritic):
    """An agent that uses a Q-filter to selectively apply behavioral cloning loss on demonstration data."""
    log_fields = ('bc_loss', 'qfilter_frac')

    def __init__(self, dims, lambda_bc=8.0, **kwargs):
        super().__init__(dims, **kwargs)
        self.lambda_bc = lambda_bc

    def actor_loss(self, x, a, n_demo):
        if self.base_actor is not None or n_demo == 0:
            return super().actor_loss(x, a, n_demo)
        loss, pi, q_pi = self._q_actor_loss(x)
        pi_d, a_d, x_d = pi[-n_demo:], a[-n_demo:], x[-n_demo:]
        with torch.no_grad():
            q_demo = self.critic.q1_only(x_d, a_d)
            mask = (q_demo > q_pi[-n_demo:].detach()).float()
        bc = (mask * ((pi_d - a_d) ** 2).sum(-1, keepdim=True)).sum() / n_demo
        return loss + self.lambda_bc * bc, dict(bc_loss=bc.item(), qfilter_frac=float(mask.mean()))


class TD3BCAgent(GoalActorCritic):
    """We implement an agent that combines TD3 actor loss with behavioral cloning loss on demonstration data."""
    log_fields = ('bc_loss', 'qfilter_frac')

    def actor_loss(self, x, a, n_demo):
        if self.base_actor is not None or n_demo == 0:
            return super().actor_loss(x, a, n_demo)
        _, pi, q_pi = self._q_actor_loss(x)
        lam = self.q_scale / q_pi.abs().mean().detach().clamp(min=1e-3)
        bc = ((pi[-n_demo:] - a[-n_demo:]) ** 2).sum(-1).mean()
        # no action-L2 term: with Q rescaled to ~alpha it would visibly shrink the cloned actions
        return -lam * q_pi.mean() + bc, dict(bc_loss=bc.item(), qfilter_frac=1.0, q_weight=float(lam))
