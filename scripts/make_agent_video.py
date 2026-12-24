import argparse
import glob
import json
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd

from job_queue import run_queue


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.join(ROOT, 'scripts', 'agent_video')
TEST_SEED0 = 20_000
N_STOPS = 5
STEPS_PER_EPISODE = 50
WIDTH, HEIGHT = 720, 540
HOLD = 3  # video frames per simulator step

TASKS = {
        'NeedleReach': dict(tag='TD3+HER', title='Needle reach', dist_label='tip to ball', scene=0),
        'NeedlePick': dict(
            tag='TD3+HER+Demo100+WarmUp+Residual0.2+Ramp',
            title='Needle pick',
            dist_label='needle to ball',
            scene=3),
        }

sys.path.insert(0, HERE)
from agent_video.progress_compose import FPS, plan_timing


def find_checkpoints(run_dir, max_episode):
    found = []
    for path in glob.glob(os.path.join(run_dir, 'model_*.pt')):
        name = os.path.basename(path)
        match = re.match(r'model_(ep|step)(\d+)\.pt$', name)
        if name == 'model_step0.pt':
            episode, role, order, label = 0, 'untrained', 0, 'Untrained'
        elif name == 'model_warmup.pt':
            episode, role, order, label = 0, 'warmup', 1, 'Warm-up'
        elif name == 'model_final.pt':
            episode, role, order, label = max_episode, 'final', 3, 'Final'
        elif match:
            episode = int(match[2])
            if match[1] == 'step':
                episode //= STEPS_PER_EPISODE
            role, order, label = 'checkpoint', 2, f'Ep {episode}'
        else:
            continue
        found.append(dict(model=name, episode=episode, role=role, order=order, label=label))
    return sorted(found, key=lambda c: (c['episode'], c['order'], c['model']))


def build_stops(df, checkpoints, pretrained):
    if len(checkpoints) > N_STOPS:
        indices = np.linspace(0, len(checkpoints) - 1, N_STOPS).round().astype(int)
        checkpoints = [checkpoints[i] for i in indices]

    stops = []
    for i, ckpt in enumerate(checkpoints):
        if ckpt['role'] == 'untrained' and (pretrained or df['episodes'].min() > 0):
            success = 0.0
        else:
            success = float(np.interp(ckpt['episode'], df['episodes'], df['eval_success']))
        stops.append(
                    dict(
                        label=f'stop{i}',
                        episode=ckpt['episode'],
                        eval_success=success,
                        role=ckpt['role'],
                        short_label=ckpt['label'],
                        display_label=ckpt['label'],
                        has_checkpoint=True,
                        model=ckpt['model'],
                        clip=f'stop{i}.npz')
                    )
    return stops


def build_curve(df, is_bc, tag_dir):
    columns = ['episodes', 'env_steps', 'eval_success']
    if 'eval_return' in df and df['eval_return'].notna().any():
        columns.append('eval_return')
    data = df[columns].fillna({'eval_return': 0.0})

    if is_bc and data['episodes'].iloc[0] > 0:
        start = pd.DataFrame([dict(episodes=0, env_steps=0, eval_success=0.0, eval_return=-50.0)])
        data = pd.concat([start[columns], data])

    curve = {name: data[name].astype(float).tolist() for name in columns}
    curve['x_axis_label'] = 'BC step' if is_bc else 'Episode'

    seeds = []
    for path in sorted(glob.glob(os.path.join(tag_dir, 'seed*', 'progress.csv'))):
        other = pd.read_csv(path)
        if not other.empty:
            seeds.append(np.interp(curve['episodes'], other['episodes'], other['eval_success']))
    if len(seeds) > 1:
        curve.update(
                    n_seeds=len(seeds),
                    band_episodes=curve['episodes'],
                    band_low=np.min(seeds, axis=0).tolist(),
                    band_high=np.max(seeds, axis=0).tolist(),
                    band_mean=np.mean(seeds, axis=0).tolist(),
                    )
    return curve


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--task', choices=TASKS, default='NeedleReach')
    p.add_argument('--tag', help='method folder in results/<task>/ (default: final method)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--results', default=os.path.join(ROOT, 'results'), help='results root folder')
    p.add_argument('--scene', type=int, help='test scene index, starting at 0')
    p.add_argument('--max-seconds', type=float, default=120.0, help='maximum video length')
    p.add_argument('--workers', type=int, default=1, help='clips recorded in parallel')
    p.add_argument('--fresh', action='store_true', help='record existing clips again')
    p.add_argument('--out', help='output MP4 (default: assets/<task>_learning.mp4)')
    p.add_argument('--dry-run', action='store_true', help='show the plan only')
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    task = TASKS[args.task]
    tag = args.tag or task['tag']
    scene = task['scene'] if args.scene is None else args.scene
    run_dir = os.path.abspath(os.path.join(args.results, args.task, tag, f'seed{args.seed}'))

    progress_path = os.path.join(run_dir, 'progress.csv')
    if not os.path.exists(progress_path):
        sys.exit(f'No progress.csv in {run_dir}')
    df = pd.read_csv(progress_path)
    if df.empty:
        sys.exit(f'{progress_path} has no rows')

    cfg = {}
    cfg_path = os.path.join(run_dir, 'config.json')
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            cfg = json.load(f)
    env_id = cfg.get('env', f'{args.task}-v0')

    checkpoints = find_checkpoints(run_dir, int(df['episodes'].max()))
    if not checkpoints:
        sys.exit(f'No checkpoints in {run_dir}')
    stops = build_stops(df, checkpoints, pretrained=int(cfg.get('pretrain', 0)) > 0)

    timing = plan_timing(stops, FPS, args.max_seconds, default_hold=HOLD)
    out_path = args.out or os.path.join(ROOT, 'assets', f'{args.task}_learning.mp4')
    for stop in stops:
        print(f'  {stop["model"]:<22} episode {stop["episode"]:>5}  success {stop["eval_success"]:.0%}')
    print(f'{timing["total_frames"] / FPS:.1f}s -> {out_path}')
    if args.dry_run:
        return

    safe_tag = re.sub(r'[^A-Za-z0-9_.+-]+', '_', tag)
    name = f'{args.task}_{safe_tag}_seed{args.seed}_s{scene}'
    clips_dir = os.path.join(ROOT, 'videos', 'learning_video_clips', name)
    logs_dir = os.path.join(ROOT, 'logs')
    os.makedirs(clips_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    is_bc = cfg.get('algo') == 'bc' or df['env_steps'].max() == 0
    manifest = dict(
        meta=dict(
                    task=args.task,
                    env=env_id,
                    tag=tag,
                    seed=args.seed,
                    scene=scene,
                    title=task['title'],
                    dist_label=task['dist_label']),
        curve=build_curve(df, is_bc, os.path.dirname(run_dir)),
        stops=stops,
    )
    manifest_path = os.path.join(clips_dir, 'manifest.json')
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)

    jobs = []
    for stop in stops:
        clip_path = os.path.join(clips_dir, stop['clip'])
        if args.fresh or not os.path.exists(clip_path):
            cmd = [
                    sys.executable, os.path.join(HERE, 'record.py'), env_id, clip_path,
                    f'{stop["label"]}={run_dir}:{stop["model"]}',
                    str(TEST_SEED0 + scene), '1', str(WIDTH), str(HEIGHT)]
            log_path = os.path.join(logs_dir, f'learning_video_{name}_{stop["label"]}.log')
            jobs.append((f'{args.task} {stop["label"]} ({stop["model"]})', cmd, log_path))

    if jobs:
        failed = run_queue(jobs, args.workers)
        if failed:
            sys.exit(f'{len(failed)} clips failed (see logs/): {", ".join(failed)}')

    subprocess.run(
                [
                    sys.executable, os.path.join(HERE, 'progress_compose.py'), manifest_path, out_path,
                    '--max-seconds', str(args.max_seconds), '--hold', str(HOLD)],
                    cwd=ROOT,
                    check=True,
                )


if __name__ == '__main__':
    main()