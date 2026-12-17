"""SurRoL GoalEnv wrapper. PORT: gym -> gymnasium (see surrol_env.py for the full list of changes)."""
from gymnasium import spaces
from surrol.gym.surrol_env import SurRoLEnv


class SurRoLGoalEnv(SurRoLEnv):
    """Goal-conditioned SurRoL env: observations are dicts with observation/achieved_goal/desired_goal."""

    def reset(self, seed=None, options=None):
        if not isinstance(self.observation_space, spaces.Dict):
            raise TypeError('GoalEnv requires an observation space of type spaces.Dict')
        for key in ['observation', 'achieved_goal', 'desired_goal']:
            if key not in self.observation_space.spaces:
                raise KeyError('GoalEnv requires the "{}" key in the observation dictionary.'.format(key))
        return super().reset(seed=seed, options=options)
