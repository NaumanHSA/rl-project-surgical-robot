"""Evaluate trained agents on the SurRoL surgical tasks.

It can run the final test, robustness tests, trajectory collection, and video recording. Run it from the repository
folder, one task per process because PyBullet uses one global client. Some examples:
    python -m surgrl.evaluate final  --env NeedlePick-v0            # 100 test episodes per trained run + baselines
    python -m surgrl.evaluate final  --env NeedlePick-v0 --results results/ablations --tags NoHER --no-baselines
    python -m surgrl.evaluate robust --env NeedlePick-v0 --tags TD3+HER+Demo100+WarmUp+Residual0.2+Ramp
    python -m surgrl.evaluate video  --env NeedlePick-v0 --tag TD3+HER+Demo100+WarmUp+Residual0.2+Ramp
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import torch

from surgrl.agent import GoalActorCritic
from surgrl.envs import env_dims, make_env

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, 'results')
TEST_SEED0 = 20_000  # held-out seeds, disjoint from training-time evaluation (10_000+) and demos (50_000+)


def load_agent(path: str, dims: dict) -> GoalActorCritic:
    """Load a saved agent (networks, optimisers and input normalisers).

    Args:
        path: A model_*.pt file written by surgrl.train.
        dims: Sizes of the spaces, from ``surgrl.envs.env_dims``.

    Returns:
        The agent, ready to act.
    """
    d = torch.load(path, weights_only=False)
    agent = GoalActorCritic(dims, algo=d.get('algo', 'td3'))
    agent.load_state_dict(d)
    return agent


def load_run(d: str, env, model: str = 'model_final.pt'):
    """Load a trained run from its folder.

    Args:
        d: The run folder, holding config.json and the model files.
        env: The environment the agent will act in.
        model: Which checkpoint to load.

    Returns:
        A tuple (env, agent, config dict).

    Raises:
        ValueError: If the run was trained with the clock (use surgrl.experiments.evaluate.load_run).
    """
    with open(os.path.join(d, 'config.json')) as f:
        cfg = json.load(f)
    if cfg.get('clock'):
        raise ValueError(f'{d} was trained with the clock: load it with surgrl.experiments.evaluate.load_run')
    return env, load_agent(os.path.join(d, model), env_dims(env)), cfg


def make_policy(kind: str, env, agent=None, obs_noise: float = 0.0, act_noise: float = 0.0, rng=None):
    """Build a policy function ``policy(obs) -> action``.

    obs_noise is added to what the policy *sees* (sensor noise), act_noise to what it *does* (actuation noise).
    Both are Gaussian standard deviations. Observation noise goes only on the simulator's own readings, never on
    achieved_goal, which the reward uses.

    Args:
        kind: 'random', 'oracle' (the scripted expert) or 'agent'.
        env: The environment.
        agent: The trained agent, for kind 'agent'.
        obs_noise: Standard deviation of the sensor noise, in simulator units.
        act_noise: Standard deviation of the action noise (actions lie in [-1, 1]).
        rng: Random generator for the noise and the random policy; seeded with 0 if None.

    Returns:
        The policy, a function from the observation dict to a float32 action.
    """
    rng = rng or np.random.default_rng(0)
    n_sensor = env.unwrapped.observation_space['observation'].shape[0]

    # noisy(obs) adds Gaussian noise to the observation dict, except for the achieved_goal (which is used for reward
    # computation).
    def noisy(o):
        if obs_noise <= 0:
            return o
        out = {}
        for k, v in o.items():
            if k == 'achieved_goal':
                out[k] = v
                continue
            noise = obs_noise * rng.standard_normal(v.shape)
            if k == 'observation':
                noise[n_sensor:] = 0.0
            out[k] = (v + noise).astype(np.float32)
        return out

    # pol(o) returns an action given an observation dict. It adds observation noise, then computes the
    # action according to the policy kind, and finally adds actuation noise.
    def pol(o):
        o = noisy(o)
        if kind == 'random':
            a = rng.uniform(-1, 1, env.action_space.shape)
        elif kind == 'oracle':
            a = np.clip(env.unwrapped.get_oracle_action(o), -1, 1)
        else:
            a = agent.act(o['observation'], o['desired_goal'])
        if act_noise > 0:
            a = np.clip(a + act_noise * rng.standard_normal(a.shape), -1, 1)
        return np.asarray(a, np.float32)

    return pol


def run_episodes(env, policy, n: int, seed0: int = TEST_SEED0, record_traj: bool = False):
    """Roll out n episodes and measure each one.

    Args:
        env: The environment.
        policy: Function from the observation dict to an action.
        n: Number of episodes.
        seed0: Episode i uses seed seed0 + i (20,000+ is the final test, never used in training).
        record_traj: If True, also keep the whole path of every episode.

    Returns:
        A tuple (table, trajs). table is a DataFrame with one row per episode and columns episode, success, ret,
        final_dist, final_dist_over_thr and steps_to_success (NaN if never within the threshold). trajs is a list of
        dicts with tip, ag, goal, actions, jaw and obs arrays, empty unless record_traj.
    """
    rows = []
    trajs = []
    thr = env.unwrapped.distance_threshold
    for i in range(n):
        obs, _ = env.reset(seed=seed0 + i)
        tip = [obs['observation'][:3].copy()]
        ags = [obs['achieved_goal'].copy()]
        acts = []
        jaws = [obs['observation'][6]]
        obs_hist = [obs['observation'].copy()]
        ret, first_succ, info = 0.0, np.nan, {}
        # run the episode here
        for t in range(env.spec.max_episode_steps):
            a = policy(obs)  # get the action from the policy
            obs, r, _, _, info = env.step(a)
            ret += r
            if np.isnan(first_succ) and info['is_success']:
                first_succ = t + 1
            tip.append(obs['observation'][:3].copy())
            ags.append(obs['achieved_goal'].copy())
            jaws.append(obs['observation'][6])
            obs_hist.append(obs['observation'].copy())
            acts.append(a)
        d = float(np.linalg.norm(obs['achieved_goal'] - obs['desired_goal']))
        rows.append(
            dict(
                episode=i,
                success=float(info['is_success']),
                ret=ret,
                final_dist=d,
                final_dist_over_thr=d / thr,
                steps_to_success=first_succ,
            )
        )
        if record_traj:
            trajs.append(
                dict(
                    tip=np.array(tip),
                    ag=np.array(ags),
                    goal=obs['desired_goal'].copy(),
                    actions=np.array(acts),
                    jaw=np.array(jaws),
                    obs=np.array(obs_hist),
                )
            )
    return pd.DataFrame(rows), trajs


def pick_outcomes(table: pd.DataFrame, trajs: list, lift: float = 0.025) -> pd.Series:
    """NeedlePick: count how far the robot got in each episode of ``run_episodes(..., record_traj=True)``.

    Args:
        table: The table from run_episodes.
        trajs: The trajectories from run_episodes.
        lift: Height in simulator units that counts as lifted (0.025 = 5 mm). A jaw command below 0 closes the jaw.

    Returns:
        Number of episodes in each of four outcomes: success, lifted but not at the ball, jaw closed but not lifted,
        and jaw never closed.
    """
    success = table.success.values == 1
    lifted = np.array([(tr['ag'][:, 2] - tr['ag'][0, 2]).max() > lift for tr in trajs])
    closed = np.array([tr['actions'][:, 4].min() < 0 for tr in trajs])
    return pd.Series(
        {
            'success': success.sum(),
            'lifted, but not at the ball': (lifted & ~success).sum(),
            'jaw closed, but not lifted': (~lifted & ~success & closed).sum(),
            'jaw never closed': (~lifted & ~success & ~closed).sum(),
        }
    )


def run_dirs(env_id: str, tag: str = None, results: str = RESULTS) -> list:
    """List the finished runs of a task.

    Args:
        env_id: The task, e.g. 'NeedlePick-v0'.
        tag: Only this method; every method if None.
        results: The results folder.

    Returns:
        Sorted run folders that hold a model_final.pt.
    """
    pat = os.path.join(results, env_id.replace('-v0', ''), tag or '*', 'seed*')
    return sorted(d for d in glob.glob(pat) if os.path.exists(os.path.join(d, 'model_final.pt')))


def mode_final(a, load_run=load_run) -> None:
    """Final test of the trained agents, plus the random and scripted baselines, written to final_eval.csv.

    Args:
        a: Arguments from :func:`main` (env, episodes, results, tags, no_baselines, out).
        load_run: Function that loads one run folder.
    """
    env = make_env(a.env)
    frames = []
    if not a.no_baselines:
        for kind, label in (('random', 'Random'), ('oracle', 'Scripted expert')):
            df, _ = run_episodes(env, make_policy(kind, env), a.episodes)
            frames.append(df.assign(tag=label, seed=0))
            print(f'{a.env} {label:16s} success {df.success.mean():.2f}', flush=True)

    # run the trained agents for each run directory
    dirs = [d for t in a.tags for d in run_dirs(a.env, t, a.results)] if a.tags else run_dirs(a.env, None, a.results)
    for d in dirs:
        run_env, agent, cfg = load_run(d, env)  # load the trained agent and its config
        df, _ = run_episodes(run_env, make_policy('agent', run_env, agent), a.episodes)
        frames.append(df.assign(tag=cfg['tag'], seed=cfg['seed']))
        print(f'{a.env} {cfg["tag"]:24s} seed {cfg["seed"]} success {df.success.mean():.2f}', flush=True)

    # save the results to a CSV file
    out = a.out or os.path.join(a.results, a.env.replace('-v0', ''), 'final_eval.csv')
    pd.concat(frames).to_csv(out, index=False)
    print('wrote', out)
    env.close()


def mode_robust(a, load_run=load_run) -> None:
    """Robustness tests: add observation noise and action noise to the trained agents and the expert.

    Args:
        a: Arguments from :func:`main` (env, episodes, results, tags, out).
        load_run: Function that loads one run folder.
    """
    env = make_env(a.env)
    thr = env.unwrapped.distance_threshold
    obs_levels = [0.0, 0.25, 0.5, 1.0, 2.0]  # x success threshold (sensor noise std)
    act_levels = [0.0, 0.1, 0.2, 0.4, 0.8]  # action noise std (actions live in [-1, 1])
    rows = []
    policies = [('Scripted expert', 'oracle', env, None)]

    # load the trained agents for each run directory and add them to the policies list
    for tag in a.tags:
        for d in run_dirs(a.env, tag, a.results):
            run_env, agent, _ = load_run(d, env)
            policies.append((tag, 'agent', run_env, agent))

    # run the robustness tests for each policy and noise level, and save the results to a CSV file
    for label, kind, run_env, agent in policies:
        for lv in obs_levels:
            df, _ = run_episodes(run_env, make_policy(kind, run_env, agent, obs_noise=lv * thr), a.episodes)
            rows.append(dict(tag=label, noise='observation', level=lv, success=df.success.mean()))
        for lv in act_levels:
            df, _ = run_episodes(run_env, make_policy(kind, run_env, agent, act_noise=lv), a.episodes)
            rows.append(dict(tag=label, noise='action', level=lv, success=df.success.mean()))
        print(a.env, label, 'done', flush=True)

    out = a.out or os.path.join(a.results, a.env.replace('-v0', ''), 'robustness.csv')
    pd.DataFrame(rows).to_csv(out, index=False)
    print('wrote', out)
    env.close()


def mode_traj(a, load_run=load_run) -> None:
    """Trajectories of random / scripted / untrained / trained policies on the same held-out seeds.

    Args:
        a: Arguments from :func:`main` (env, episodes, results, tag).
        load_run: Function that loads one run folder.
    """
    env = make_env(a.env)
    d = run_dirs(a.env, a.tag, a.results)[0]
    run_env, before, _ = load_run(d, env, 'model_step0.pt')
    _, after, _ = load_run(d, env)
    out = {}
    pols = dict(
        random=make_policy('random', run_env),
        oracle=make_policy('oracle', run_env),
        before=make_policy('agent', run_env, before),
        after=make_policy('agent', run_env, after),
    )
    # run the episodes for each policy and save the trajectories to a .npy file
    for k, pol in pols.items():
        _, tr = run_episodes(run_env, pol, a.episodes, record_traj=True)
        out[k] = tr
    np.save(os.path.join(a.results, a.env.replace('-v0', ''), 'trajectories.npy'), out, allow_pickle=True)
    print('saved trajectories', {k: len(v) for k, v in out.items()})
    env.close()


def record_frames(env, policy, seed: int, width: int = 480, height: int = 360, every: int = 1):
    """Record the pictures of one episode.

    Args:
        env: The environment.
        policy: Function from the observation dict to an action.
        seed: Seed of the scene.
        width: Picture width in pixels.
        height: Picture height in pixels.
        every: Keep one picture every this many steps.

    Returns:
        A tuple (list of RGB arrays, final success 0.0 or 1.0).
    """
    frames, info = [], {}
    obs, _ = env.reset(seed=seed)
    frames.append(env.unwrapped.render(width, height))
    for t in range(env.spec.max_episode_steps):
        obs, _, _, _, info = env.step(policy(obs))
        if (t + 1) % every == 0:
            frames.append(env.unwrapped.render(width, height))
    return frames, float(info['is_success'])


def mode_video(a, load_run=load_run) -> None:
    """Record a video of one trained run before and after learning, to videos/<task>_before_after.mp4.

    Args:
        a: Arguments from :func:`main` (env, episodes, results, tag).
        load_run: Function that loads one run folder.
    """
    # import imageio and PIL here to avoid unnecessary dependencies for other modes
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    env = make_env(a.env)
    d = run_dirs(a.env, a.tag, a.results)[0]
    run_env, before, _ = load_run(d, env, 'model_step0.pt')
    _, after, _ = load_run(d, env)
    name = a.env.replace('-v0', '')
    videos, frames_dir = os.path.join(ROOT, 'videos'), os.path.join(ROOT, 'figures', 'frames')
    os.makedirs(videos, exist_ok=True)
    os.makedirs(frames_dir, exist_ok=True)
    pols = [
        ('Before learning (untrained)', make_policy('agent', run_env, before)),
        ('After learning', make_policy('agent', run_env, after)),
    ]

    # run the episodes for each policy and save the frames to .npy files and a video
    all_frames = []
    for label, pol in pols:
        for k in range(a.episodes):
            frames, s = record_frames(run_env, pol, TEST_SEED0 + k)
            np.save(os.path.join(frames_dir, f'{name}_{label.split()[0].lower()}_ep{k}.npy'), np.stack(frames[::5]))
            # save the frames to a video with a label overlay
            for f in frames:
                im = Image.fromarray(f)
                dr = ImageDraw.Draw(im)
                dr.rectangle([0, 0, im.width, 22], fill=(0, 0, 0))
                dr.text(
                    (6, 5),
                    f'{name} | {label} | episode {k + 1} | {"SUCCESS" if s else "fail"}',
                    fill=(255, 255, 255),
                )
                all_frames.append(np.asarray(im))
    path = os.path.join(videos, f'{name}_before_after.mp4')
    imageio.mimsave(path, all_frames, fps=10, macro_block_size=8)
    print('wrote', path, len(all_frames), 'frames')
    env.close()


def main(argv=None, load_run=load_run) -> None:
    """Parse the command line and run one mode.

    Args:
        argv: List of arguments, or None to read sys.argv.
        load_run: ``load_run(folder, env, model) -> (env, agent, config)`` loads each run; surgrl/experiments passes
            its own, which knows about the clock.
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=['final', 'robust', 'traj', 'video'])
    p.add_argument('--env', default='NeedleReach-v0')
    p.add_argument('--episodes', type=int, default=100)
    p.add_argument('--tag', default=None)
    p.add_argument('--tags', nargs='*', default=[])
    p.add_argument('--results', default=RESULTS, help='folder holding <task>/<tag>/seed<k>/ (default: results/)')
    p.add_argument('--out', default=None, help='CSV to write (final and robust; default inside --results)')
    p.add_argument('--no-baselines', action='store_true', help='final: skip the random and scripted baselines')
    a = p.parse_args(argv)
    torch.set_num_threads(1)
    if a.mode == 'video' and a.episodes == 100:
        a.episodes = 3
    if a.mode == 'traj' and a.episodes == 100:
        a.episodes = 5
    if a.mode == 'robust' and a.episodes == 100:
        a.episodes = 30
    dict(final=mode_final, robust=mode_robust, traj=mode_traj, video=mode_video)[a.mode](a, load_run)


if __name__ == '__main__':
    main()
