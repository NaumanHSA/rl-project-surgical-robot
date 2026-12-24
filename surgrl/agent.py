"""Goal-conditioned off-policy actor-critic agent (DDPG or TD3), written from scratch.

This module holds the one agent class that every learning method in the project uses. It is an actor-critic
with a goal-conditioned policy and value function, and it can switch into a residual mode that fine-tunes a
frozen pre-trained policy.

    algo='ddpg'   Lillicrap et al. (2016): one critic, actor updated every step, no target smoothing.
    algo='td3'    Fujimoto et al. (2018): twin critics with clipped double-Q targets, target-policy smoothing
                  noise, and delayed actor and target updates.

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
    """Goal-conditioned off-policy actor-critic agent (DDPG or TD3).

    The actor maps a normalised (observation, goal) pair to an action in [-1, 1]^n. The critic, or the twin
    critics for TD3, estimate Q(s, g, a). After enable_residual() the agent acts with a frozen base policy plus
    a small learned correction.

    Attributes:
        log_fields (tuple[str, ...]): Extra diagnostics returned by actor_loss that training writes to
            progress.csv. Empty here, subclasses in surgrl/experiments/agents.py add their own.
        residual_beta (float): Size of the residual correction (beta). 0 until enable_residual() is called.
        base_actor (Actor or None): The frozen base policy in residual mode, otherwise None.
        clip_return (float): 1 / (1 - gamma), the largest possible negative return with rewards in {-1, 0}.
        n_updates (int): Number of critic updates so far, used for the TD3 policy delay.
    """

    log_fields = ()

    def __init__(
        self,
        dims,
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
        device='cpu',
    ):
        """Build the networks, their targets, the optimisers and the input normalisers.

        Args:
            dims (dict): Sizes of the 'obs', 'goal' and 'act' vectors, as returned by surgrl.envs.env_dims.
            algo (str): 'td3' or 'ddpg'.
            gamma (float): Discount factor.
            lr_actor (float): Adam learning rate of the actor.
            lr_critic (float): Adam learning rate of the critic(s).
            tau (float): Polyak averaging rate of the target networks.
            policy_delay (int): TD3 only, the actor and targets are updated once every policy_delay critic
                updates. DDPG always uses 1.
            target_noise (float): TD3 only, std of the Gaussian noise added to the target action.
            noise_clip (float): TD3 only, the target noise is clipped to [-noise_clip, noise_clip].
            action_l2 (float): Weight lambda_a of the action penalty in the normal actor loss.
            q_scale (float): alpha in the residual actor loss.
            hidden (tuple[int, ...]): Hidden layer sizes of every network.
            device (str): Torch device, 'cpu' in all our runs.

        Raises:
            ValueError: If algo is not 'td3' or 'ddpg'.
        """
        if algo not in ('ddpg', 'td3'):
            raise ValueError(f"algo must be 'ddpg' or 'td3', got {algo!r}")
        # setting the initial values for the residual learning parameters and the base actor
        self.residual_beta = 0.0
        self.base_actor = None
        self.res_l2 = 1.0
        self.dims = dims
        self.algo = algo
        self.gamma = gamma
        self.tau = tau
        self.hidden = tuple(hidden)

        self.policy_delay = policy_delay if algo == 'td3' else 1
        self.target_noise = target_noise
        self.noise_clip = noise_clip
        self.action_l2 = action_l2
        self.q_scale = q_scale  # alpha in the residual actor loss

        # the device the networks run on (the CPU in all our runs)
        self.device = torch.device(device)

        # Initialising the actor and critic networks, as well as their target networks
        o, g, a = dims['obs'], dims['goal'], dims['act']
        self.actor = Actor(o, g, a, self.hidden).to(self.device)
        self.critic = Critic(o, g, a, self.hidden).to(self.device)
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
        """Normalise and concatenate observation and goal into one network input.

        Args:
            obs (np.ndarray or torch.Tensor): Observations, shape (batch, obs_dim).
            goal (np.ndarray or torch.Tensor): Goals, shape (batch, goal_dim).

        Returns:
            torch.Tensor: Network input of shape (batch, obs_dim + goal_dim) on the agent's device.
        """
        if isinstance(obs, torch.Tensor):
            return torch.cat([self.o_norm.normalize(obs), self.g_norm.normalize(goal)], dim=-1)
        x = np.concatenate([self.o_norm.normalize(obs), self.g_norm.normalize(goal)], axis=-1)
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)

    def _policy(self, x, target=False):
        """Return the action the agent actually executes.

        In normal mode this is mu(s, g). In residual mode (Silver et al., 2018, Johannink et al., 2019) it is
        clip(pi_base(s, g) + beta * r(s, g), -1, 1), with pi_base the frozen warm-up (BC) policy and r the RL
        actor.

        Args:
            x (torch.Tensor): Normalised network input from _input.
            target (bool): Use the target actor in place of the online one.

        Returns:
            torch.Tensor: Actions in [-1, 1], shape (batch, act_dim).
        """
        net = self.actor_targ if target else self.actor
        if self.base_actor is None:
            return net(x)
        with torch.no_grad():
            base = self.base_actor(x)
        return (base + self.residual_beta * net(x)).clamp(-1.0, 1.0)

    def enable_residual(self, beta=0.1, res_l2=1.0, lr=1e-3):
        """Freeze the current actor as the base policy and start a fresh residual actor on top of it.

        The residual actor's output layer starts at zero, so straight after this call the combined policy is
        exactly the base policy, and RL can only move away from it as fast as the critic allows.

        Args:
            beta (float): Size of the residual correction. Training can change it later (the ramp).
            res_l2 (float): Weight of the L2 penalty on the residual output.
            lr (float): Adam learning rate of the new residual actor.
        """
        # We copy the current actor to serve as the base actor and freeze its parameters, so training cannot change it.
        self.base_actor = copy.deepcopy(self.actor)
        for prm in self.base_actor.parameters():
            prm.requires_grad_(False)
        dims = self.dims
        # a new actor network for the residual, with its output layer weights and biases set to zero
        self.actor = Actor(dims['obs'], dims['goal'], dims['act'], self.hidden).to(self.device)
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
        """Pick an action for one observation, with optional exploration.

        The behaviour policy is mu(s, g) plus Gaussian noise, replaced by a uniform random action with
        probability random_eps. Without an rng the action is greedy.

        Args:
            obs (np.ndarray): One observation, shape (obs_dim,).
            goal (np.ndarray): The desired goal, shape (goal_dim,).
            noise_std (float): Std of the Gaussian exploration noise.
            random_eps (float): Probability of a uniform random action.
            rng (np.random.Generator or None): Random generator for the noise, None for a greedy action.

        Returns:
            np.ndarray: Action in [-1, 1], shape (act_dim,), dtype float32.
        """
        # We compute the action by passing the normalized observation and goal through the policy network
        a = self._policy(self._input(obs[None], goal[None]))[0].cpu().numpy()
        if rng is not None and noise_std > 0:
            a = np.clip(a + noise_std * rng.standard_normal(a.shape), -1.0, 1.0)
        if rng is not None and random_eps > 0 and rng.random() < random_eps:
            a = rng.uniform(-1.0, 1.0, a.shape)
        return a.astype(np.float32)

    @torch.no_grad()
    def q_value(self, obs, goal, act=None):
        """Evaluate Q1(s, g, a) for a batch.

        Args:
            obs (np.ndarray): Observations, shape (batch, obs_dim).
            goal (np.ndarray): Goals, shape (batch, goal_dim).
            act (np.ndarray or None): Actions, shape (batch, act_dim). None uses the agent's own action,
                which gives V(s, g).

        Returns:
            np.ndarray: Q-values, shape (batch,).
        """
        x = self._input(np.asarray(obs, np.float32), np.asarray(goal, np.float32))
        a = self._policy(x) if act is None else torch.as_tensor(act, dtype=torch.float32, device=self.device)
        return self.critic.q1_only(x, a).squeeze(-1).cpu().numpy()

    # Agent's training methods
    def update_normalizers(self, obs, goals):
        """Add a batch of observations and goals to the running input statistics.

        Args:
            obs (np.ndarray): Observations, shape (batch, obs_dim).
            goals (np.ndarray): Goals, shape (batch, goal_dim).
        """
        self.o_norm.update(obs)
        self.g_norm.update(goals)

    def _tensors(self, b):
        """Convert a batch of transitions into torch tensors on the agent's device.

        Args:
            b (dict): Batch from HERBuffer.sample with keys 'obs', 'obs_next', 'g', 'actions' and 'rewards'.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: Input x, next input x_next,
            actions a and rewards r with shape (batch, 1).
        """

        def t(x):
            return torch.as_tensor(x, dtype=torch.float32, device=self.device)

        return (
            self._input(t(b['obs']), t(b['g'])),
            self._input(t(b['obs_next']), t(b['g'])),
            t(b['actions']),
            t(b['rewards']).unsqueeze(-1),
        )

    def update(self, batch, demo_batch=None):
        """Do one gradient step on the critic and, every policy_delay steps, one on the actor.

        The critic regresses onto the clipped TD target
        y = clip(r + gamma * min_i Q_i'(s', g, a'), -1/(1-gamma), 0), where a' comes from the target actor
        (plus clipped noise for TD3). The actor then follows actor_loss, and the targets move by Polyak
        averaging.

        Args:
            batch (dict): The agent's own transitions, from HERBuffer.sample.
            demo_batch (dict or None): Demonstration transitions with the same keys. They are appended to
                batch, so both the critic and the actor see them.

        Returns:
            dict: 'critic_loss' and 'q_mean' every call, plus 'actor_loss' and any actor_loss extras when the
            actor was updated.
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
                q1_t, q2_t = self.critic_targ(x_next, a_next)  # target Q-values from the target critics
                q_next = torch.min(q1_t, q2_t)
            else:
                q_next = self.critic_targ.q1_only(x_next, a_next)
            # Compute the TD target for the critic update, clamping it to the feasible return range
            y = (r + self.gamma * q_next).clamp(-self.clip_return, 0.0)

        # Compute the current Q-values using the critic networks
        q1, q2 = self.critic(x, a)
        # The critic loss is the mean squared error between the predicted Q-values and the TD target.
        critic_loss = F.mse_loss(q1, y) + (F.mse_loss(q2, y) if self.algo == 'td3' else 0.0)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()
        self.n_updates += 1
        info = dict(critic_loss=critic_loss.item(), q_mean=q1.detach().mean().item())

        # Actor update happens every policy_delay steps: we compute the actor loss and update the actor network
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
        """Compute the actor loss for a mini-batch.

        In normal mode this is the negative mean Q-value of the actor's actions plus an L2 penalty on the
        actions. In residual mode it is a rescaled negative mean Q-value of the combined policy (base plus
        residual) plus an L2 penalty that keeps the residual small unless the critic says otherwise.

        Args:
            x (torch.Tensor): Normalised inputs of the whole batch.
            a (torch.Tensor): The batch's stored actions. Unused here, the subclasses need them.
            n_demo (int): How many of the last rows are demonstrations. Unused here, the subclasses need it.

        Returns:
            tuple[torch.Tensor, dict]: The scalar loss and a dict of extra values to log.
        """
        if self.base_actor is not None:
            return self._residual_actor_loss(x)
        loss, _, _ = self._q_actor_loss(x)
        return loss, {}

    def _q_actor_loss(self, x):
        """Normal-mode actor loss, -mean Q1(s, g, mu(s,g)) + lambda_a * mean(mu^2).

        Args:
            x (torch.Tensor): Normalised inputs.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: The loss, the actions mu(s, g) and Q1 of them.
        """
        pi = self.actor(x)
        q_pi = self.critic.q1_only(x, pi)
        return -q_pi.mean() + self.action_l2 * (pi**2).mean(), pi, q_pi

    def _residual_actor_loss(self, x):
        """Residual-mode actor loss, which improves the base policy with a bounded correction.

        The Q term is divided by its own mean magnitude and multiplied by alpha (q_scale), as in TD3+BC, so
        its weight does not depend on the scale of the returns. An L2 penalty keeps the residual small unless
        the critic insists.

        Args:
            x (torch.Tensor): Normalised inputs.

        Returns:
            tuple[torch.Tensor, dict]: The loss, and the mean residual size and Q weight for logging.
        """
        res = self.actor(x)
        with torch.no_grad():
            base = self.base_actor(x)
        pi = (base + self.residual_beta * res).clamp(-1.0, 1.0)
        q_pi = self.critic.q1_only(x, pi)
        lam = self.q_scale / q_pi.abs().mean().detach().clamp(min=1e-3)
        loss = -lam * q_pi.mean() + self.res_l2 * (res**2).mean()
        return loss, dict(residual_norm=res.detach().abs().mean().item(), q_weight=float(lam))

    def pretrain_update(self, demo_batch):
        """Do one offline warm-up step on demonstrations only, before any practice.

        Critic: the usual TD update on (HER-relabelled) demo transitions, so RL starts with a critic that has
        already seen what the expert's actions lead to. Without this, the critic's first opinions are noise
        and the actor would follow them.
        Actor: plain behaviour cloning, a supervised regression onto the expert's action (cf. DAPG's BC
        pretraining, Rajeswaran et al., 2018). In the final method this copying actor then becomes the frozen
        base policy (enable_residual).

        Args:
            demo_batch (dict): Demonstration transitions from HERBuffer.sample.

        Returns:
            dict: 'critic_loss', 'bc_loss' (summed squared error per action) and 'q_mean'.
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
        return dict(critic_loss=critic_loss.item(), bc_loss=bc.item(), q_mean=q1.detach().mean().item())

    @torch.no_grad()
    def _soft_update(self):
        """Move the target networks towards the online ones, theta' <- tau * theta + (1 - tau) * theta'."""
        for net, targ in ((self.actor, self.actor_targ), (self.critic, self.critic_targ)):
            for p, pt in zip(net.parameters(), targ.parameters(), strict=True):
                pt.mul_(1.0 - self.tau).add_(self.tau * p)

    # State dict methods for saving and loading the agent's parameters
    def state_dict(self):
        """Collect everything needed to rebuild the agent for evaluation.

        Returns:
            dict: Actor, critic and normaliser weights, the dims, the algorithm, beta, and the base actor
            when in residual mode. Optimiser states are not saved.
        """
        d = dict(
            actor=self.actor.state_dict(),
            critic=self.critic.state_dict(),
            o_norm=self.o_norm.state_dict(),
            g_norm=self.g_norm.state_dict(),
            dims=self.dims,
            algo=self.algo,
            residual_beta=self.residual_beta,
        )
        if self.base_actor is not None:
            d['base_actor'] = self.base_actor.state_dict()
        return d

    def load_state_dict(self, d):
        """Load weights saved by state_dict, switching to residual mode first if they need it.

        Args:
            d (dict): A dict from state_dict, usually read with torch.load.
        """
        if 'base_actor' in d:
            self.enable_residual(d.get('residual_beta', 0.1))
            self.base_actor.load_state_dict(d['base_actor'])
        self.actor.load_state_dict(d['actor'])
        self.critic.load_state_dict(d['critic'])
        self.o_norm.load_state_dict(d['o_norm'])
        self.g_norm.load_state_dict(d['g_norm'])
