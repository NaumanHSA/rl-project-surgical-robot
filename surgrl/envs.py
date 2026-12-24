"""Helpers for constructing SurRoL environments.

The surgical tasks come from our Gymnasium/Python 3.11 port of SurRoL (package `surrol`, see README), the updated
version of the original code that was written for Python 3.7 and Gym 0.17. The SurRoL tasks are built on top of
PyBullet, which is used for physics simulation and rendering.

Here's the link to the SurRoL repository and their website:
https://github.com/med-air/SurRoL.git
https://med-air.github.io/SurRoL/

Every environment is goal-conditioned, and observations are dicts with::

    observation   : robot tip pose + jaw angle (+ object/waypoint state for manipulation tasks)
    achieved_goal : what the agent has achieved (tip position for Reach, needle position for Pick)
    desired_goal  : target 3-D position

and the reward is sparse: 0 if ||achieved - desired_goal|| < threshold (we use 5mm distance in the project), else -1.
"""

import os
import sys
import warnings

import gymnasium as gym

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

warnings.filterwarnings('ignore', category=UserWarning, module='gymnasium')

# import packages that register the SurRoL tasks with gymnasium
import surrol.gym  # noqa: E402,F401  (registers the SurRoL tasks with gymnasium)


def make_env(env_id: str, render_mode=None) -> gym.Env:
    """Create one environment.

    PyBullet is used through its global client, so only one SurRoL env can live in a process at a time.
    Training and evaluation therefore share one environment instance.

    Args:
        env_id: Registered task name, e.g. 'NeedleReach-v0' or 'NeedlePick-v0'.
        render_mode: None for no pictures, or 'rgb_array' to allow ``env.render()``.

    Returns:
        The environment, with the 50-step time limit of its registration.

    Raises:
        KeyError: If ``env_id`` is not a registered task.
    """
    if env_id in gym.registry:
        return gym.make(env_id, render_mode=render_mode, disable_env_checker=True)
    raise KeyError(f'Unknown environment {env_id}')


def env_dims(env: gym.Env) -> dict:
    """Return the sizes of the observation, goal and action vectors.

    Args:
        env: A SurRoL environment. It is reset (seed 0) to read the sizes.

    Returns:
        A dict with keys 'obs', 'goal' and 'act'.
    """
    obs, _ = env.reset(seed=0)
    return dict(obs=obs['observation'].shape[0], goal=obs['desired_goal'].shape[0], act=env.action_space.shape[0])
