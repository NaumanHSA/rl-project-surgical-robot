"""
Reinforcement Learning Project - Surgical Robot Manipulation
##############################################################

Goal-conditioned off-policy actor-critic agent (implemented from scratch).

This agent.py contains a single class that covers the learning agents of the project. The class implements the actor-critic 
architecture with a goal-conditioned policy and value function. It supports multiple algorithms which can be specified by the parameter `algo`, 
as well as residual learning modes for fine-tuning pre-trained policies.

  algo='ddpg'   Lillicrap et al. (2016): single critic, actor updated every step, no target smoothing.
  algo='td3'    Fujimoto et al. (2018): twin critics with clipped double-Q targets, target-policy smoothing noise, and delayed actor/target updates.

Critic target (all variants):
    y = r + gamma * Q'(s', g, a'),   a' = pi'(s', g) [+ clipped noise for TD3]
    with Q' = min(Q1', Q2') for TD3, clipped to the feasible return range [-1/(1-gamma), 0].
Actor loss (actor_loss):
    normal mode:    L = -mean Q1(s, g, mu(s,g)) + lambda_a * mean(mu^2)
    residual mode:  L = -(alpha / mean|Q1|) * mean Q1(s, g, pi(s,g)) + mean(r^2),
                    pi(s,g) = clip(pi_base(s,g) + beta * r(s,g), -1, 1)

Other actor losses we tried (Q-filtered copying, TD3+BC) are subclasses in surgrl/experiments/agents.py.
"""

# Packages imports
import copy

import numpy as np
import torch
import torch.nn.functional as F

from surgrl.networks import Actor, Critic
from surgrl.normalizer import Normalizer


class GoalActorCritic:
    """Implementation of the Goal-conditioned off-policy actor-critic agent (DDPG or TD3)."""
    log_fields = ()  # extra diagnostics from actor_loss that training writes to progress.csv

    def __init__(
        self, 
        dims,  # dictionary of observation, goal, and action dimensions
        algo='td3', 
        gamma=0.98,
        lr_actor=1e-3,
        lr_critic=1e-3,
        tau=0.005,
        policy_delay=2,
        target_noise=0.2,
        noise_clip=0.5,
        action_l2=1.0,
        q_scale=2.5,
        hidden=(256, 256, 256),
        device='cpu'
    ):
        """Initialises the GoalActorCritic agent with the specified parameters."""

        assert algo in ('ddpg', 'td3') # check that the algorithm is either DDPG or TD3
        # setting the initial values for the residual learning parameters and the base actor
        self.residual_beta = 0.0
        self.base_actor = None
        self.res_l2 = 1.0
        self.dims = dims
        self.algo = algo
        self.gamma = gamma
        self.tau = tau

        self.policy_delay = policy_delay if algo == 'td3' else 1
        self.target_noise = target_noise
        self.noise_clip = noise_clip
        self.action_l2 = action_l2
        self.q_scale = q_scale  # alpha in the residual actor loss

        # the device the networks run on (the CPU in all our runs)
        self.device = torch.device(device)

        # Initialising the actor and critic networks, as well as their target networks
        o, g, a = dims['obs'], dims['goal'], dims['act']
        self.actor = Actor(o, g, a, hidden).to(self.device)
        self.critic = Critic(o, g, a, hidden).to(self.device)
        self.actor_targ = copy.deepcopy(self.actor)
        self.critic_targ = copy.deepcopy(self.critic)

        # We are disabling gradient computation for the target networks to save memory and computation
        for net in (self.actor_targ, self.critic_targ):
            for prm in net.parameters():
                prm.requires_grad_(False)

        # Setting up the optimisers for the actor and critic networks
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr_critic)
        self.o_norm, self.g_norm = Normalizer(o), Normalizer(g)
        self.clip_return = 1.0 / (1.0 - gamma)  # sparse rewards in {-1, 0}: returns lie in [-1/(1-gamma), 0]
        self.n_updates = 0

    # Agent action and value functions
    def _input(self, obs, goal):
        """Normalise and concatenate observation and goal into one network input."""
        if isinstance(obs, torch.Tensor):
            return torch.cat([self.o_norm.normalize(obs), self.g_norm.normalize(goal)], dim=-1)
        x = np.concatenate([self.o_norm.normalize(obs), self.g_norm.normalize(goal)], axis=-1)
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)

    def _policy(self, x, target=False):
        """The agent's executed policy. In Normal mode we have mu(s,g) while in Residual mode from (Silver et al., 2018; Johannink et al., 2019),
        we do -> clip(pi_base(s,g) + beta * r(s,g), -1, 1)
        with pi_base the frozen warm-up (BC) policy and r the RL actor."""
        net = self.actor_targ if target else self.actor
        if self.base_actor is None:
            return net(x)
        with torch.no_grad():
            base = self.base_actor(x)
        return (base + self.residual_beta * net(x)).clamp(-1.0, 1.0)

    def enable_residual(self, beta=0.1, res_l2=1.0, lr=1e-3):
        """Freeze the current (behaviour-cloned) actor as the base controller and start a fresh residual actor
        whose output layer is zero-initialised, so the combined policy starts exactly at the base policy."""
        # We copy the current actor to serve as the base actor and freeze its parameters to prevent further updates during training.
        self.base_actor = copy.deepcopy(self.actor)
        for prm in self.base_actor.parameters():
            prm.requires_grad_(False)
        dims = self.dims
        # initialising a new actor network for the residual learning, with its output layer weights and biases set to zero.
        self.actor = Actor(dims['obs'], dims['goal'], dims['act']).to(self.device)
        last = [m for m in self.actor.net if isinstance(m, torch.nn.Linear)][-1]
        torch.nn.init.zeros_(last.weight)
        torch.nn.init.zeros_(last.bias)
        self.actor_targ = copy.deepcopy(self.actor)
        for prm in self.actor_targ.parameters():
            prm.requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.residual_beta = beta
        self.res_l2 = res_l2

    @torch.no_grad()
    def act(self, obs, goal, noise_std=0.0, random_eps=0.0, rng=None):
        """Behaviour policy: mu(s,g) + Gaussian noise, replaced by a uniform action with prob. random_eps."""
        # We compute the action by passing the normalized observation and goal through the policy network
        a = self._policy(self._input(obs[None], goal[None]))[0].cpu().numpy()
        if rng is not None and noise_std > 0:
            a = np.clip(a + noise_std * rng.standard_normal(a.shape), -1.0, 1.0)
        if rng is not None and random_eps > 0 and rng.random() < random_eps:
            a = rng.uniform(-1.0, 1.0, a.shape)
        return a.astype(np.float32)

    @torch.no_grad()
    def q_value(self, obs, goal, act=None):
        """Q1(s, g, a) for a batch; a defaults to the actor's own action (giving V(s, g))."""
        x = self._input(np.asarray(obs, np.float32), np.asarray(goal, np.float32))
        a = self._policy(x) if act is None else torch.as_tensor(act, dtype=torch.float32, device=self.device)
        return self.critic.q1_only(x, a).squeeze(-1).cpu().numpy()

    # Agent's training methods
    def update_normalizers(self, obs, goals):
        self.o_norm.update(obs)
        self.g_norm.update(goals)

    def _tensors(self, b):
        """Convert a batch of transitions (dict) into torch tensors on the agent's device."""
        t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=self.device)  # noqa: E731
        return (
            self._input(t(b['obs']), t(b['g'])), 
            self._input(t(b['obs_next']), t(b['g'])),
            t(b['actions']), 
            t(b['rewards']).unsqueeze(-1)
        )

    def update(self, batch, demo_batch=None):
        """This is the main training step for the agent where one gradient step on the critic and (every policy_delay steps) on the actor.

        The critic is updated using the TD target computed from the next state and the target networks, 
        while the actor is updated to maximise the expected Q-value of its actions.
        Returns a dictionary with the critic loss, actor loss (if updated), and the mean Q-value for logging purposes.
        """
        # Convert the batch of transitions into tensors for processing
        x, x_next, a, r = self._tensors(batch)

        # If a demonstration batch is provided, we concatenate it with the current batch for training.
        n_demo = 0
        if demo_batch is not None:
            xd, xd_next, ad, rd = self._tensors(demo_batch)
            n_demo = xd.shape[0]
            x, x_next = torch.cat([x, xd]), torch.cat([x_next, xd_next])
            a, r = torch.cat([a, ad]), torch.cat([r, rd])

        # Critic update happens here. We compute the TD target and update the critic networks
        with torch.no_grad():
            a_next = self._policy(x_next, target=True)
            if self.algo == 'td3':
                noise = (torch.randn_like(a_next) * self.target_noise).clamp(-self.noise_clip, self.noise_clip)
                a_next = (a_next + noise).clamp(-1.0, 1.0)
                q1_t, q2_t = self.critic_targ(x_next, a_next) # compute the target Q-values using the target critic networks
                q_next = torch.min(q1_t, q2_t)
            else:
                q_next = self.critic_targ.q1_only(x_next, a_next)
            # Compute the TD target for the critic update, clamping it to the feasible return range
            y = (r + self.gamma * q_next).clamp(-self.clip_return, 0.0)

        # Compute the current Q-values using the critic networks
        q1, q2 = self.critic(x, a)
        # Compute the critic loss as the mean squared error between the predicted Q-values and the TD target and do backpropagation to update the critic networks.
        critic_loss = F.mse_loss(q1, y) + (F.mse_loss(q2, y) if self.algo == 'td3' else 0.0)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()
        self.n_updates += 1
        info = dict(critic_loss=critic_loss.item(), q_mean=q1.mean().item())

        # Actor update happens every policy_delay steps. We compute the actor loss and update the actor network accordingly
        if self.n_updates % self.policy_delay == 0:
            actor_loss, extra = self.actor_loss(x, a, n_demo)
            info.update(extra)
            self.actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_opt.step()
            info['actor_loss'] = actor_loss.item()
            self._soft_update()
        return info

    def actor_loss(self, x, a, n_demo):
        """This method computes the actor loss for a mini-batch of transitions. It can operate in two modes; normal mode and residual mode. 
        In normal mode, the loss is computed as the negative mean Q-value of the actions taken by the actor, plus an L2 regularization term on the actions. In residual mode, the loss is computed as a scaled negative mean Q-value of the combined policy (base actor + residual actor), 
        plus an L2 penalty on the residual actions to keep them small unless the critic indicates otherwise.
        """
        if self.base_actor is not None:
            return self._residual_actor_loss(x)
        loss, _, _ = self._q_actor_loss(x)
        return loss, {}

    def _q_actor_loss(self, x):
        """Normal mode: -mean Q1(s, g, mu(s,g)) + lambda_a * mean(mu^2). Also returns mu and Q1."""
        pi = self.actor(x)
        q_pi = self.critic.q1_only(x, pi)
        return -q_pi.mean() + self.action_l2 * (pi ** 2).mean(), pi, q_pi

    def _residual_actor_loss(self, x):
        """Residual mode to improve the base controller with a bounded correction. The Q term is scaled by
        alpha / mean|Q| (scale-free, as in TD3+BC); an L2 penalty keeps the residual small unless the critic insists."""
        res = self.actor(x)
        with torch.no_grad():
            base = self.base_actor(x)
        pi = (base + self.residual_beta * res).clamp(-1.0, 1.0)
        q_pi = self.critic.q1_only(x, pi)
        lam = self.q_scale / q_pi.abs().mean().detach().clamp(min=1e-3)
        loss = -lam * q_pi.mean() + self.res_l2 * (res ** 2).mean()
        return loss, dict(residual_norm=res.abs().mean().item(), q_weight=float(lam))

    def pretrain_update(self, demo_batch):
        """This is a special update step used for pretraining the agent on demonstration data before any practice. 
        It performs one offline warm-up step on the demonstrations only.

        Critic: The usual TD update on (HER-relabelled) demo transitions, so that RL starts with a critic that has already 
        seen what the expert's actions lead to.
        Actor: Plain behaviour cloning, i.e. supervised regression onto the expert's action (cf. DAPG's BC pretraining, Rajeswaran et al., 2018).
        In the final method this copying actor then becomes the frozen base policy (enable_residual).
        """
        x, x_next, a, r = self._tensors(demo_batch)
        # Critic update where we compute the TD target and update the critic networks using the demonstration data.
        with torch.no_grad():
            a_next = self.actor_targ(x_next)
            if self.algo == 'td3':
                noise = (torch.randn_like(a_next) * self.target_noise).clamp(-self.noise_clip, self.noise_clip)
                q1_t, q2_t = self.critic_targ(x_next, (a_next + noise).clamp(-1.0, 1.0))
                q_next = torch.min(q1_t, q2_t)
            else:
                q_next = self.critic_targ.q1_only(x_next, a_next)
            y = (r + self.gamma * q_next).clamp(-self.clip_return, 0.0)

        # Compute the current Q-values using the critic networks
        q1, q2 = self.critic(x, a)
        critic_loss = F.mse_loss(q1, y) + (F.mse_loss(q2, y) if self.algo == 'td3' else 0.0)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()

        # Actor update: behaviour cloning 
        pi = self.actor(x)
        bc = ((pi - a) ** 2).sum(-1).mean()  # no action-L2 term here: pure imitation of the expert
        self.actor_opt.zero_grad(set_to_none=True)
        bc.backward()
        self.actor_opt.step()
        self._soft_update()
        return dict(critic_loss=critic_loss.item(), bc_loss=bc.item(), q_mean=q1.mean().item())

    @torch.no_grad()
    def _soft_update(self):
        """Polyak averaging: theta' <- tau * theta + (1 - tau) * theta'."""
        for net, targ in ((self.actor, self.actor_targ), (self.critic, self.critic_targ)):
            for p, pt in zip(net.parameters(), targ.parameters()):
                pt.mul_(1.0 - self.tau).add_(self.tau * p)

    # State dict methods for saving and loading the agent's parameters
    def state_dict(self):
        d = dict(
            actor=self.actor.state_dict(), 
            critic=self.critic.state_dict(),
            o_norm=self.o_norm.state_dict(), 
            g_norm=self.g_norm.state_dict(),
            dims=self.dims, 
            algo=self.algo, 
            residual_beta=self.residual_beta
        )
        if self.base_actor is not None:
            d['base_actor'] = self.base_actor.state_dict()
        return d

    def load_state_dict(self, d):
        if 'base_actor' in d:
            self.enable_residual(d.get('residual_beta', 0.1))
            self.base_actor.load_state_dict(d['base_actor'])
        self.actor.load_state_dict(d['actor'])
        self.critic.load_state_dict(d['critic'])
        self.o_norm.load_state_dict(d['o_norm'])
        self.g_norm.load_state_dict(d['g_norm'])

######################################################################################