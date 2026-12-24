"""QFilterAgent and TD3BCAgent: other actor losses for learning from expert demonstrations.

Both extend GoalActorCritic and change only its actor_loss method, so the demonstrations are used in different ways.
"""

import torch

from surgrl.agent import GoalActorCritic


class QFilterAgent(GoalActorCritic):
    """An agent that uses a Q-filter to selectively apply the behaviour cloning loss on demonstration data.

    The actor copies the expert's action only where the critic rates it above the actor's own (Nair et al., 2018).

    Args:
        dims: Sizes of the spaces, a dict with keys 'obs', 'goal' and 'act'.
        lambda_bc: Weight of the filtered copying term.
        **kwargs: Passed on to GoalActorCritic.

    Attributes:
        lambda_bc (float): Weight of the filtered copying term.
    """

    log_fields = ('bc_loss', 'qfilter_frac')

    def __init__(self, dims, lambda_bc=8.0, **kwargs):
        """Build the agent (the arguments are described above)."""
        super().__init__(dims, **kwargs)
        self.lambda_bc = lambda_bc

    def actor_loss(self, x, a, n_demo):
        """TD3 actor loss plus lambda_bc times the Q-filtered copying loss on the demo rows.

        Args:
            x: Normalised observation and goal, the last n_demo rows from the demonstrations.
            a: Actions taken, same rows.
            n_demo: Number of demonstration rows at the end of the batch.

        Returns:
            A tuple (loss, dict with bc_loss and qfilter_frac, the share of demo actions that passed the filter).
        """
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
    """An agent that combines the TD3 actor loss with an always-on copying loss (Fujimoto and Gu, 2021).

    The Q term is rescaled by alpha / mean|Q| (alpha is ``q_scale``) so the two terms stay of similar size.
    """

    log_fields = ('bc_loss', 'qfilter_frac')

    def actor_loss(self, x, a, n_demo):
        """Rescaled Q term plus the copying loss on the demo rows.

        Args:
            x: Normalised observation and goal, the last n_demo rows from the demonstrations.
            a: Actions taken, same rows.
            n_demo: Number of demonstration rows at the end of the batch.

        Returns:
            A tuple (loss, dict with bc_loss, qfilter_frac (always 1) and q_weight).
        """
        if self.base_actor is not None or n_demo == 0:
            return super().actor_loss(x, a, n_demo)
        _, pi, q_pi = self._q_actor_loss(x)
        lam = self.q_scale / q_pi.abs().mean().detach().clamp(min=1e-3)
        bc = ((pi[-n_demo:] - a[-n_demo:]) ** 2).sum(-1).mean()
        # no action-L2 term: with Q rescaled to ~alpha it would visibly shrink the cloned actions
        return -lam * q_pi.mean() + bc, dict(bc_loss=bc.item(), qfilter_frac=1.0, q_weight=float(lam))
