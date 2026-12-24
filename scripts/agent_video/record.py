
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np
if sys.platform == 'win32':
    import ctypes
    import importlib.util

    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
    _spec = importlib.util.find_spec('torch')
    if _spec and _spec.submodule_search_locations:
        _omp = os.path.join(_spec.submodule_search_locations[0], 'lib', 'libiomp5md.dll')
        if os.path.exists(_omp):
            ctypes.WinDLL(_omp)

import torch

from surgrl.envs import make_env  # noqa: E402
from surgrl.evaluate import make_policy  # noqa: E402
from surgrl.experiments.evaluate import load_run  # noqa: E402


def main(argv) -> None:
    torch.set_num_threads(1)
    task, out, specs, seed0, n = argv[0], argv[1], argv[2], int(argv[3]), int(argv[4])
    width, height = (int(argv[5]), int(argv[6])) if len(argv) > 6 else (640, 480)
    env = make_env(task)
    mm = 1000.0 / env.unwrapped.SCALING  # simulator units -> mm
    res = {}
    for spec in specs.split(','):
        label, path = spec.split('=', 1)
        run, model = path.rsplit(':', 1)
        e, agent, _ = load_run(run, env, model)
        pol = make_policy('agent', e, agent)
        for k in range(n):
            t0 = time.time()
            obs, _ = e.reset(seed=seed0 + k)
            frames = [e.unwrapped.render(width, height)]
            dist = [np.linalg.norm(obs['achieved_goal'] - obs['desired_goal']) * mm]
            z0 = obs['achieved_goal'][2]
            lift, succ = 0.0, []
            for _ in range(e.spec.max_episode_steps):
                obs, _, _, _, info = e.step(pol(obs))
                frames.append(e.unwrapped.render(width, height))
                dist.append(np.linalg.norm(obs['achieved_goal'] - obs['desired_goal']) * mm)
                lift = max(lift, (obs['achieved_goal'][2] - z0) * mm)
                succ.append(float(info['is_success']))
            res[f'{label}_{k}_frames'] = np.stack(frames)
            res[f'{label}_{k}_dist'] = np.array(dist)
            res[f'{label}_{k}_succ'] = np.array(succ)
            res[f'{label}_{k}_lift'] = np.array(lift)
            print(label, k, 'success' if succ[-1] else 'fail', f'{time.time() - t0:.1f}s', flush=True)
    env.close()
    np.savez_compressed(out, **res)


if __name__ == '__main__':
    main(sys.argv[1:])
