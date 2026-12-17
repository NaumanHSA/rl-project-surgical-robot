"""
Reinforcement Learning Project - Surgical Robot Manipulation
--------------------------------------------------------------

This module contains code for evaluating trained agents on SurRoL surgical tasks. It can run final evaluation, robustness tests, 
trajectory collection, and video recording.

We can run it from the root `surgical/` folder, one task per process because PyBullet uses one global client. Some examples:
    .venv/bin/python -m surgrl.evaluate final  --env NeedlePick-v0            # 100 test episodes per trained run + baselines
    .venv/bin/python -m surgrl.evaluate robust --env NeedlePick-v0 --tags TD3+HER+Demo100+WarmUp+Residual0.2+Ramp
    .venv/bin/python -m surgrl.evaluate video  --env NeedlePick-v0 --tag TD3+HER+Demo100+WarmUp+Residual0.2+Ramp
"""

# import packages here
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import torch

from surgrl.agent import GoalActorCritic
from surgrl.envs import env_dims, make_env

TEST_SEED0 = 20_000  # held-out seeds, disjoint from training-time evaluation (10_000+) and demos (50_000+)

# method to load a trained agent from a folder
def load_agent(path, dims):
    d = torch.load(path, weights_only=False)
    agent = GoalActorCritic(dims, algo=d.get('algo', 'td3'))
    agent.load_state_dict(d)
    return agent


# method to load a trained run from its folder. Returns (env, agent, config). Runs are saved as json config + model_final.pt.
def load_run(d, env, model='model_final.pt'):
    """Load a trained run from its folder. Returns (env, agent, config)."""
    with open(os.path.join(d, 'config.json')) as f:
        cfg = json.load(f)
    if cfg.get('clock'):
        raise ValueError(f'{d} was trained with the clock: load it with surgrl.experiments.evaluate.load_run')
    return env, load_agent(os.path.join(d, model), env_dims(env)), cfg


def make_policy(kind, env, agent=None, obs_noise=0.0, act_noise=0.0, rng=None):
    """This returns a callable policy(obs) -> action; kind is one of 'random', 'oracle', or 'agent'.
    obs_noise is added to what the policy *sees* (sensor noise).
    act_noise is added to what it *does* (actuation noise). Both are Gaussian standard deviations.
    Observation noise goes only on the simulator's own readings.
    """
    rng = rng or np.random.default_rng(0)
    n_sensor = env.unwrapped.observation_space['observation'].shape[0]

    # noisy(obs) adds Gaussian noise to the observation dict, except for the achieved_goal (which is used for reward computation).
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


# method to run n episodes of a given policy in a given environment. Returns a DataFrame of per-episode metrics, and optionally the trajectories.
def run_episodes(env, policy, n, seed0=TEST_SEED0, record_traj=False):
    """Roll out n episodes; return per-episode metrics (and trajectories if requested)."""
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
            a = policy(obs) # get the action from the policy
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
        rows.append(dict(
            episode=i, 
            success=float(info['is_success']),
            ret=ret,
            final_dist=d,
            final_dist_over_thr=d / thr,
            steps_to_success=first_succ
        ))
        if record_traj:
            trajs.append(dict(
                tip=np.array(tip),
                ag=np.array(ags),
                goal=obs['desired_goal'].copy(),
                actions=np.array(acts),
                jaw=np.array(jaws),
                obs=np.array(obs_hist)
            ))
    return pd.DataFrame(rows), trajs


def pick_outcomes(table, trajs, lift=0.025):
    """NeedlePick: count how far the robot got in each episode of run_episodes(..., record_traj=True).

    lift is in simulator units (0.025 = 5 mm); a jaw command below 0 closes the jaw.
    """
    success = table.success.values == 1
    lifted = np.array([(tr['ag'][:, 2] - tr['ag'][0, 2]).max() > lift for tr in trajs])
    closed = np.array([tr['actions'][:, 4].min() < 0 for tr in trajs])
    return pd.Series({
        'success': success.sum(),
        'lifted, but not at the ball': (lifted & ~success).sum(),
        'jaw closed, but not lifted': (~lifted & ~success & closed).sum(),
        'jaw never closed': (~lifted & ~success & ~closed).sum()
    })

def run_dirs(env_id, tag=None):
    pat = os.path.join('results', env_id.replace('-v0', ''), tag or '*', 'seed*')
    return sorted(d for d in glob.glob(pat) if os.path.exists(os.path.join(d, 'model_final.pt')))


# Modes for evaluation: final evaluation, robustness tests, trajectory collection, and video recording.
def mode_final(a, load_run=load_run):
    """ This runs final evaluation of trained agents, plus random and scripted baselines. It saves a CSV with per-episode metrics."""
    env = make_env(a.env)
    frames = []
    for kind, label in (('random', 'Random'), ('oracle', 'Scripted expert')):
        df, _ = run_episodes(env, make_policy(kind, env), a.episodes)
        frames.append(df.assign(tag=label, seed=0))
        print(f'{a.env} {label:16s} success {df.success.mean():.2f}', flush=True)

    # run the trained agents for each run directory
    for d in run_dirs(a.env):
        run_env, agent, cfg = load_run(d, env) # load the trained agent and its config
        df, _ = run_episodes(run_env, make_policy('agent', run_env, agent), a.episodes)
        frames.append(df.assign(tag=cfg['tag'], seed=cfg['seed']))
        print(f'{a.env} {cfg["tag"]:24s} seed {cfg["seed"]} success {df.success.mean():.2f}', flush=True)

    # save the results to a CSV file
    out = os.path.join('results', a.env.replace('-v0', ''), 'final_eval.csv')
    pd.concat(frames).to_csv(out, index=False)
    print('wrote', out)
    env.close()


def mode_robust(a, load_run=load_run):
    """Robustness tests: add observation noise and action noise to the trained agents and baselines."""
    env = make_env(a.env)
    thr = env.unwrapped.distance_threshold
    obs_levels = [0.0, 0.25, 0.5, 1.0, 2.0]   # x success threshold (sensor noise std)
    act_levels = [0.0, 0.1, 0.2, 0.4, 0.8]    # action noise std (actions live in [-1, 1])
    rows = []
    policies = [('Scripted expert', 'oracle', env, None)]

    # load the trained agents for each run directory and add them to the policies list
    for tag in a.tags:
        for d in run_dirs(a.env, tag):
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

    # save the robustness results to a CSV file
    out = os.path.join('results', a.env.replace('-v0', ''), 'robustness.csv')
    pd.DataFrame(rows).to_csv(out, index=False)
    print('wrote', out)
    env.close()


def mode_traj(a, load_run=load_run):
    """Trajectories of random / scripted / untrained / trained policies on the same held-out seeds."""
    env = make_env(a.env)
    d = run_dirs(a.env, a.tag)[0]
    run_env, before, _ = load_run(d, env, 'model_step0.pt')
    _, after, _ = load_run(d, env)
    out = {}
    pols = dict(
        random=make_policy('random', run_env), 
        oracle=make_policy('oracle', run_env),
        before=make_policy('agent', run_env, before), 
        after=make_policy('agent', run_env, after)
    )
    # run the episodes for each policy and save the trajectories to a .npy file
    for k, pol in pols.items():
        _, tr = run_episodes(run_env, pol, a.episodes, record_traj=True)
        out[k] = tr
    np.save(os.path.join('results', a.env.replace('-v0', ''), 'trajectories.npy'), out, allow_pickle=True)
    print('saved trajectories', {k: len(v) for k, v in out.items()})
    env.close()


def record_frames(env, policy, seed, width=480, height=360, every=1):
    """This method records frames of an episode for a given policy and seed. It returns the frames and the success status."""
    frames, info = [], {}
    obs, _ = env.reset(seed=seed)
    frames.append(env.unwrapped.render(width, height))
    for t in range(env.spec.max_episode_steps):
        obs, _, _, _, info = env.step(policy(obs))
        if (t + 1) % every == 0:
            frames.append(env.unwrapped.render(width, height))
    return frames, float(info['is_success'])


def mode_video(a, load_run=load_run):
    """Here we record videos of the trained agents before and after learning, along with random and scripted baselines."""

    # import imageio and PIL here to avoid unnecessary dependencies for other modes
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw
    env = make_env(a.env)
    d = run_dirs(a.env, a.tag)[0]
    run_env, before, _ = load_run(d, env, 'model_step0.pt')
    _, after, _ = load_run(d, env)
    name = a.env.replace('-v0', '')
    os.makedirs('videos', exist_ok=True)
    os.makedirs(os.path.join('figures', 'frames'), exist_ok=True)
    pols = [
        ('Before learning (untrained)', make_policy('agent', run_env, before)),
        ('After learning', make_policy('agent', run_env, after))
    ]

    # run the episodes for each policy and save the frames to .npy files and a video
    all_frames = []
    for label, pol in pols:
        for k in range(a.episodes):
            frames, s = record_frames(run_env, pol, TEST_SEED0 + k)
            np.save(os.path.join('figures', 'frames', f'{name}_{label.split()[0].lower()}_ep{k}.npy'),
                    np.stack(frames[::5]))
            # save the frames to a video with a label overlay
            for f in frames:
                im = Image.fromarray(f)
                dr = ImageDraw.Draw(im)
                dr.rectangle([0, 0, im.width, 22], fill=(0, 0, 0))
                dr.text(
                    (6, 5), 
                    f'{name} | {label} | episode {k + 1} | {"SUCCESS" if s else "fail"}',
                    fill=(255, 255, 255)
                )
                all_frames.append(np.asarray(im))
    path = os.path.join('videos', f'{name}_before_after.mp4')
    imageio.mimsave(path, all_frames, fps=10, macro_block_size=8)
    print('wrote', path, len(all_frames), 'frames')
    env.close()

# Main function to run the evaluation
def main(argv=None, load_run=load_run):
    """load_run(folder, env, model) -> (env, agent, config) loads each run; surgrl/experiments passes its own."""
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['final', 'robust', 'traj', 'video'])
    p.add_argument('--env', default='NeedleReach-v0')
    p.add_argument('--episodes', type=int, default=100)
    p.add_argument('--tag', default=None)
    p.add_argument('--tags', nargs='*', default=[])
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


##########################################