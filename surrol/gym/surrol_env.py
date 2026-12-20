"""
SurRoL base environment, ported to Gymnasium / Python 3.11.

Original: SurRoL (Xu et al., 2021), https://github.com/med-air/SurRoL (branch `main`,
commit a903fa6), MIT licence (see surrol/LICENSE_SurRoL).

PORT: changes made for this project (marked `PORT:` below):
  1. `gym` (0.15.6) replaced by `gymnasium`; the class now follows the Gymnasium API:
     reset(seed, options) -> (obs, info) and step(a) -> (obs, r, terminated, truncated, info).
  2. Seeding: the SurRoL tasks draw object/goal positions from the *global* NumPy RNG,
     so reset(seed=...) seeds that RNG to make episodes reproducible.
  3. The EGL renderer plugin is optional (falls back to PyBullet's CPU TinyRenderer),
     so the environment runs headless, without a display or graphics driver.
  4. Rendering returns RGB arrays through the Gymnasium `render_mode` attribute.
The physics, robot, task and reward logic are unchanged.
"""
import importlib.util
import time

import gymnasium as gym
from gymnasium import spaces

import pybullet as p
import pybullet_data
from surrol.utils.pybullet_utils import step
import numpy as np

RENDER_HEIGHT = 480
RENDER_WIDTH = 640


class SurRoLEnv(gym.Env):
    """A Gymnasium Env wrapper for SurRoL."""

    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 5}

    def __init__(self, render_mode: str = None):
        self._render_mode = render_mode
        self.render_mode = render_mode
        self._egl = False
        if render_mode == 'human':
            self.cid = p.connect(p.GUI)
        else:
            self.cid = p.connect(p.DIRECT)
            # PORT: the EGL plugin needs a graphics driver; fall back to TinyRenderer silently.
            spec = importlib.util.find_spec('eglRenderer')
            if spec is not None and render_mode == 'rgb_array':
                try:
                    p.loadPlugin(spec.origin, "_eglRendererPlugin")
                    self._egl = True
                except Exception:
                    self._egl = False
        self._view_matrix = p.computeViewMatrixFromYawPitchRoll(cameraTargetPosition=(0, 0, 0.2),
                                                                distance=1.5, yaw=90, pitch=-36, roll=0,
                                                                upAxisIndex=2)
        self._proj_matrix = p.computeProjectionMatrixFOV(fov=45, aspect=float(RENDER_WIDTH) / RENDER_HEIGHT,
                                                         nearVal=0.1, farVal=20.0)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.configureDebugVisualizer(lightPosition=(10.0, 0.0, 10.0))
        p.setGravity(0, 0, -9.81)
        p.loadURDF("plane.urdf", (0, 0, -0.001))
        self.obj_ids = {'fixed': [], 'rigid': [], 'deformable': []}

        self._env_setup()
        step(0.25)
        self.goal = self._sample_goal()  # tasks are all implicitly goal-based
        self._sample_goal_callback()
        obs = self._get_obs()
        self.action_space = spaces.Box(-1., 1., shape=(self.action_size,), dtype=np.float32)
        if isinstance(obs, np.ndarray):
            self.observation_space = spaces.Box(-np.inf, np.inf, shape=obs.shape, dtype=np.float32)
        elif isinstance(obs, dict):
            self.observation_space = spaces.Dict(dict(
                desired_goal=spaces.Box(-np.inf, np.inf, shape=obs['achieved_goal'].shape, dtype=np.float32),
                achieved_goal=spaces.Box(-np.inf, np.inf, shape=obs['achieved_goal'].shape, dtype=np.float32),
                observation=spaces.Box(-np.inf, np.inf, shape=obs['observation'].shape, dtype=np.float32),
            ))
        else:
            raise NotImplementedError

        self._duration = 0.2  # 0.2 s of simulated time (48 PyBullet sub-steps) per action

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float64)
        if len(action.shape) > 1:
            action = action.squeeze(axis=-1)
        action = np.clip(action, self.action_space.low, self.action_space.high)
        self._set_action(action)
        step(self._duration)
        self._step_callback()
        obs = self._get_obs()

        info = {'is_success': self._is_success(obs['achieved_goal'], self.goal)} \
            if isinstance(obs, dict) else {'achieved_goal': None}
        if isinstance(obs, dict):
            reward = float(self.compute_reward(obs['achieved_goal'], self.goal, info))
        else:
            reward = float(self.compute_reward(obs, self.goal, info))
        # PORT: Gymnasium 5-tuple. SurRoL tasks never terminate early; the 50-step limit
        # is applied by gymnasium's TimeLimit wrapper (truncation).
        return obs, reward, False, False, info

    def reset(self, seed=None, options=None):
        # PORT: seed the global NumPy RNG that the tasks use for object/goal sampling.
        super().reset(seed=seed)
        if seed is not None:
            np.random.seed(seed)
        p.resetSimulation()
        p.setGravity(0, 0, -9.81)
        p.configureDebugVisualizer(lightPosition=(10.0, 0.0, 10.0))
        p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)
        p.loadURDF("plane.urdf", (0, 0, -0.001))
        self._env_setup()
        step(0.25)
        self.goal = self._sample_goal().copy()
        self._sample_goal_callback()
        p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
        obs = self._get_obs()
        return obs, {}

    def close(self):
        if getattr(self, 'cid', -1) >= 0:
            try:
                p.disconnect()
            except Exception:
                pass
            self.cid = -1

    def render(self, width: int = RENDER_WIDTH, height: int = RENDER_HEIGHT):
        """PORT: returns an RGB array (H, W, 3) from the task camera."""
        self._render_callback('rgb_array')
        proj = p.computeProjectionMatrixFOV(fov=45, aspect=float(width) / height, nearVal=0.1, farVal=20.0)
        renderer = p.ER_BULLET_HARDWARE_OPENGL if self._egl else p.ER_TINY_RENDERER
        _, _, px, _, _ = p.getCameraImage(width=width, height=height, viewMatrix=self._view_matrix,
                                          projectionMatrix=proj, shadow=1, lightDirection=(10, 0, 10),
                                          renderer=renderer)
        return np.reshape(np.array(px, dtype=np.uint8), (height, width, 4))[:, :, :3]

    def compute_reward(self, achieved_goal, desired_goal, info):
        raise NotImplementedError

    def _env_setup(self):
        pass

    def _get_obs(self):
        raise NotImplementedError

    def _set_action(self, action):
        raise NotImplementedError

    def _is_success(self, achieved_goal, desired_goal):
        raise NotImplementedError

    def _sample_goal(self):
        raise NotImplementedError()

    def _sample_goal_callback(self):
        pass

    def _render_callback(self, mode):
        pass

    def _step_callback(self):
        pass

    @property
    def action_size(self):
        raise NotImplementedError

    def get_oracle_action(self, obs) -> np.ndarray:
        """Scripted expert defined by each task (used for demonstrations and as a baseline)."""
        raise NotImplementedError

    def __del__(self):
        self.close()
