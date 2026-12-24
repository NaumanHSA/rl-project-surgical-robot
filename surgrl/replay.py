"""Episodic replay buffer with Hindsight Experience Replay, written from scratch.

In the article by Andrychowicz et al. (2017), a failed episode still shows how to reach the goals the agent *did*
achieve. When a transition (s_t, a_t, s_{t+1}, g) is sampled, with probability p_her = 1 - 1/(1 + k) its goal g is
replaced by an achieved goal from later in the same episode (the "future" strategy) and the sparse reward is
recomputed for that new goal. With k = 4, 80% of each mini-batch is relabelled.

Episodes are stored whole, that is obs (T+1, o), ag (T+1, g), g (T, g), actions (T, a). SurRoL episodes end only by
the 50-step time limit, so there are no terminal flags; every transition bootstraps (time limits are not part of the
MDP; Pardo et al., 2018).
"""

import numpy as np


class HERBuffer:
    """Episodic replay buffer with Hindsight Experience Replay (HER).

    The buffer stores whole episodes, and samples transitions uniformly from the stored episodes. With probability
    p_her, the goal is relabelled with a future achieved goal from the same episode. When full, the oldest episode is
    overwritten.

    Args:
        dims: Sizes of the spaces, a dict with keys 'obs', 'goal' and 'act' (see ``surgrl.envs.env_dims``).
        horizon: Number of steps in every episode (T).
        capacity_episodes: Maximum number of episodes kept.
        reward_fn: ``reward_fn(achieved_goal, desired_goal)`` giving the sparse reward for a batch of goals.
        her_k: Hindsight goals per real goal, so p_her = k / (k + 1).
        use_her: If False, goals are never relabelled (p_her = 0).
        rng: Random generator for sampling; a fresh unseeded one if None.

    Attributes:
        T (int): Horizon of each episode.
        size (int): Maximum number of episodes to store in the buffer.
        reward_fn (callable): Function to compute the sparse reward given achieved and desired goals.
        p_her (float): Probability of relabelling a goal with a future achieved goal.
        rng (np.random.Generator): Random number generator for sampling.
        obs (np.ndarray): Array to store observations of shape (size, T+1, obs_dim).
        ag (np.ndarray): Array to store achieved goals of shape (size, T+1, goal_dim).
        g (np.ndarray): Array to store desired goals of shape (size, T, goal_dim).
        actions (np.ndarray): Array to store actions of shape (size, T, act_dim).
        n_stored (int): Number of episodes stored so far (at most ``size``).
        ptr (int): Slot the next episode is written to.
    """

    def __init__(
        self,
        dims: dict,
        horizon: int,
        capacity_episodes: int,
        reward_fn,
        her_k: int = 4,
        use_her: bool = True,
        rng: np.random.Generator = None,
    ):
        """Allocate the arrays for every episode (the arguments are described above)."""
        self.T, self.size = horizon, capacity_episodes
        self.reward_fn = reward_fn
        self.p_her = (1.0 - 1.0 / (1.0 + her_k)) if use_her else 0.0
        self.rng = rng or np.random.default_rng()
        o, g, a = dims['obs'], dims['goal'], dims['act']
        self.obs = np.zeros((self.size, self.T + 1, o), np.float32)
        self.ag = np.zeros((self.size, self.T + 1, g), np.float32)
        self.g = np.zeros((self.size, self.T, g), np.float32)
        self.actions = np.zeros((self.size, self.T, a), np.float32)
        self.n_stored, self.ptr = 0, 0

    def __len__(self) -> int:
        """Return the number of stored episodes."""
        return self.n_stored

    def store_episode(self, ep: dict) -> None:
        """Store one whole episode, overwriting the oldest one when the buffer is full.

        Args:
            ep: Dict with keys obs (T+1, obs_dim), ag (T+1, goal_dim), g (T, goal_dim) and actions (T, act_dim).
        """
        i = self.ptr
        self.obs[i], self.ag[i], self.g[i], self.actions[i] = ep['obs'], ep['ag'], ep['g'], ep['actions']
        self.ptr = (self.ptr + 1) % self.size
        self.n_stored = min(self.n_stored + 1, self.size)

    def sample(self, batch_size: int) -> dict:
        """Sample transitions uniformly, then relabel a p_her fraction of the goals with future achieved goals.

        Args:
            batch_size: Number of transitions.

        Returns:
            A dict of arrays with batch_size rows: obs, obs_next, ag, ag_next, g, actions, rewards (recomputed for the
            possibly relabelled goal) and relabelled (a boolean mask of the rows whose goal was replaced).
        """
        ep = self.rng.integers(0, self.n_stored, batch_size)
        t = self.rng.integers(0, self.T, batch_size)
        batch = dict(
            obs=self.obs[ep, t],
            obs_next=self.obs[ep, t + 1],
            ag=self.ag[ep, t],
            ag_next=self.ag[ep, t + 1],
            g=self.g[ep, t].copy(),
            actions=self.actions[ep, t],
        )
        # Relabel a fraction of the goals with future achieved goals, the Hindsight Experience Replay (HER) step:
        her = self.rng.random(batch_size) < self.p_her
        # future index uniformly in (t, T]  (achieved goal after taking a later action)
        future_t = t + 1 + (self.rng.random(batch_size) * (self.T - t)).astype(int)
        future_t = np.minimum(future_t, self.T)
        batch['g'][her] = self.ag[ep[her], future_t[her]]
        batch['rewards'] = self.reward_fn(batch['ag_next'], batch['g']).astype(np.float32)
        batch['relabelled'] = her
        return batch
