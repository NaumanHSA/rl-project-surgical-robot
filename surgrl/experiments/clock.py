"""ClockObs: the elapsed fraction of the episode added to the observation (Pardo et al., 2018)."""

import gymnasium as gym
import numpy as np


class ClockObs(gym.Wrapper):
    """The Clock is the elapsed fraction of the episode added to the observation (Pardo et al., 2018).

    We append the elapsed fraction of the episode, t / T in [0, 1], to the end of `observation`. The scripted expert
    keeps a hidden checklist which is when it hovers over the needle for several steps and then closes its jaw,
    although what the robot sees barely changes. The same observation is therefore paired with two different actions,
    and a policy that copies the expert can hesitate there for ever.

    Time separates the two cases, and a fixed-length task depends on it anyway.
    (Pardo et al., 2018, "Time Limits in RL")

    Args:
        env: A SurRoL environment with a time limit.

    Attributes:
        observation_space (gym.spaces.Dict): The original space, with one more value (0 to 1) in `observation`.
    """

    def __init__(self, env):
        """Wrap the environment and add the clock to its observation space."""
        super().__init__(env)
        self._t, self._T = 0, env.spec.max_episode_steps
        space = env.observation_space['observation']
        self.observation_space = gym.spaces.Dict(
            {
                **env.observation_space.spaces,
                'observation': gym.spaces.Box(
                    np.append(space.low, 0.0).astype(space.dtype),
                    np.append(space.high, 1.0).astype(space.dtype),
                    dtype=space.dtype,
                ),
            }
        )

    def _add_clock(self, obs):
        o = obs['observation']
        return {**obs, 'observation': np.append(o, self._t / self._T).astype(o.dtype)}

    def reset(self, **kwargs):
        """Reset the environment and the clock.

        Args:
            **kwargs: Passed on to the environment's reset (e.g. seed).

        Returns:
            A tuple (observation dict with the clock at 0, info).
        """
        obs, info = self.env.reset(**kwargs)
        self._t = 0
        return self._add_clock(obs), info

    def step(self, action):
        """Step the environment and add the clock to the observation.

        Args:
            action: The action.

        Returns:
            The usual (obs, reward, terminated, truncated, info), with the clock in obs['observation'].
        """
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._t += 1
        return self._add_clock(obs), reward, terminated, truncated, info
