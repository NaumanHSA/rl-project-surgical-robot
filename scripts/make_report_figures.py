"""
Make the figures for the report from the saved runs in results/.

    python scripts/make_report_figures.py                # -> assets/report/figures/<name>.pdf and .png
    python scripts/make_report_figures.py --only 09 11   # only some figures, by number

Most figures read results/ directly. A few need tests that were never saved: the noise test, how far each NeedlePick
robot gets in every test scene, the tip-to-ball distance on NeedleReach, and some rendered scenes. The script runs
these once from the saved robots (one simulator per process, several processes at a time) and keeps them in
assets/report/. Pass --fresh to run them again.

Every figure is 5.5 inches wide, the text width of the report template, so include it with width=\\textwidth and the
fonts keep their size (6-7 pt).
"""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

DATA = os.path.join('assets', 'report')
OUT = os.path.join('assets', 'report', 'figures')
SEEDS = (0, 1, 2, 3, 4)
TEST_EPISODES = 100
FINAL = 'TD3+HER+Demo100+WarmUp+Residual0.2+Ramp'
COPY, BEST_COPY = 'BC-100demos', 'BC-100demos+Clock+LRDecay'
TASKS = ('NeedleReach', 'NeedlePick')
ACTION_NOISE = (0.025, 0.05, 0.1, 0.2)   # standard deviation; actions lie in [-1, 1]
OBS_NOISE_MM = (0.5, 1.0, 2.0, 4.0)      # standard deviation in millimetres, added to the robot's sensor readings

# robot label -> (results folder name, saved model); 'random' and 'expert' are the two baselines
ROBOTS = {
    'copy': (COPY, 'model_final.pt'), 'best_copy': (BEST_COPY, 'model_final.pt'),
    'before_rl': (FINAL, 'model_warmup.pt'), 'after_rl': (FINAL, 'model_final.pt'),
    'untrained': ('TD3+HER', 'model_step0.pt'), 'trained': ('TD3+HER', 'model_final.pt'),
    'pick_untrained': (FINAL, 'model_step0.pt'),
}
EXAM_TAG = {'copy': COPY, 'best_copy': BEST_COPY, 'after_rl': FINAL, 'trained': 'TD3+HER',
            'expert': 'Scripted expert', 'random': 'Random'}  # robots that results/<task>/final_eval.csv covers


# ---------------------------------------------------------------------------------------------------------------
# Tests that use the simulator. PyBullet allows one simulator per process, so each job runs in its own process.
# ---------------------------------------------------------------------------------------------------------------

def sim_imports():
    import torch
    torch.set_num_threads(1)
    from surgrl.envs import env_dims, make_env
    from surgrl.evaluate import TEST_SEED0, make_policy, run_episodes
    from surgrl.experiments.evaluate import load_run  # loads every run, including those trained with the clock
    return env_dims, make_env, TEST_SEED0, make_policy, run_episodes, load_run


def policy_for(task, label, seed, env, obs_noise=0.0, act_noise=0.0):
    """(environment, policy) for a robot. The environment gets the clock added if the robot was trained with it."""
    _, _, _, make_policy, _, load_run = sim_imports()
    if label in ('random', 'expert'):
        return env, make_policy('random' if label == 'random' else 'oracle', env, obs_noise=obs_noise, act_noise=act_noise)
    tag, model = ROBOTS[label]
    run_env, agent, _ = load_run(os.path.join('results', task, tag, f'seed{seed}'), env, model)
    return run_env, make_policy('agent', run_env, agent, obs_noise=obs_noise, act_noise=act_noise)


def check_against_exam(task, label, seed, table):
    """The test is deterministic, so a robot that results/<task>/final_eval.csv covers must score the same here."""
    if label not in EXAM_TAG:
        return
    exam = pd.read_csv(os.path.join('results', task, 'final_eval.csv'))
    exam = exam[(exam.tag == EXAM_TAG[label]) & (exam.seed == (0 if label in ('random', 'expert') else seed))]
    if not np.array_equal(exam.success.values, table.success.values):
        raise SystemExit(f'{task} {label} seed {seed}: does not match final_eval.csv')


def job_scene(task):
    """The start of test scene 1, rendered for the task overview."""
    from PIL import Image
    _, make_env, TEST_SEED0, *_ = sim_imports()
    env = make_env(f'{task}-v0')
    env.reset(seed=TEST_SEED0)
    img = Image.fromarray(env.unwrapped.render(1600, 1200)).resize((800, 600), Image.LANCZOS)
    img.save(os.path.join(DATA, 'scenes', f'{task}.png'))
    env.close()


def job_demo(task):
    """One test scene, every robot side by side: its last picture and its distance to the ball at every step.
    For the final NeedlePick robot, also four pictures along the way (start, jaw closes, carrying, end)."""
    from PIL import Image
    _, make_env, TEST_SEED0, _, _, _ = sim_imports()
    env = make_env(f'{task}-v0')
    sim = env.unwrapped
    mm = 1000 / sim.SCALING
    scene, labels, seed = (0, ['untrained', 'trained'], 0) if task == 'NeedleReach' else \
        (3, ['pick_untrained', 'before_rl', 'after_rl'], 0)

    def shot():
        return Image.fromarray(sim.render(960, 720)).resize((480, 360), Image.LANCZOS)

    out = dict(scene=scene, robots={})
    for label in labels:
        run_env, policy = policy_for(task, label, seed, env)
        obs, _ = run_env.reset(seed=TEST_SEED0 + scene)
        frames, dist, jaw, height = [shot()], [], [], []
        for t in range(env.spec.max_episode_steps + 1):
            dist.append(float(np.linalg.norm(obs['achieved_goal'] - obs['desired_goal']) * mm))
            height.append(float(obs['achieved_goal'][2] * mm))
            if t == env.spec.max_episode_steps:
                break
            action = policy(obs)
            jaw.append(float(action[4]))
            obs, _, _, _, info = run_env.step(action)
            if label == 'after_rl':
                frames.append(shot())
        frames[-1] = shot()
        frames[-1].save(os.path.join(DATA, 'demo', f'{task}_{label}_end.png'))
        out['robots'][label] = dict(dist=dist, success=bool(info['is_success']))
        if label == 'after_rl':  # pictures along the way
            close = int(np.argmax(np.array(jaw) < 0)) + 1
            lift = int(np.argmax(np.array(height) - height[0] > 2.5))
            arrive = int(np.argmax(np.array(dist) < 5))
            steps = [0, close, (lift + arrive) // 2, len(dist) - 1]
            for t in steps:
                frames[t].save(os.path.join(DATA, 'demo', f'{task}_film_t{t}.png'))
            out['film'] = dict(steps=steps, close=close, lift=lift, arrive=arrive)
    env.close()
    with open(os.path.join(DATA, 'demo', f'{task}.json'), 'w') as f:
        json.dump(out, f)


def job_outcomes(task, label, seed):
    """The 100-scene test with the whole path kept: how far the robot got, and when the jaw first closed."""
    _, make_env, _, _, run_episodes, _ = sim_imports()
    env = make_env(f'{task}-v0')
    run_env, policy = policy_for(task, label, seed, env)
    table, trajs = run_episodes(run_env, policy, TEST_EPISODES, record_traj=True)
    check_against_exam(task, label, seed, table)
    mm = 1000 / env.unwrapped.SCALING
    table['final_mm'] = table.final_dist * mm
    table['lifted'] = [(tr['ag'][:, 2] - tr['ag'][0, 2]).max() * mm > 5 for tr in trajs]
    table['closed'] = [tr['actions'][:, 4].min() < 0 for tr in trajs]
    table['jaw_close_step'] = [int(np.argmax(tr['actions'][:, 4] < 0)) + 1 if tr['actions'][:, 4].min() < 0 else np.nan
                               for tr in trajs]
    env.close()
    table.assign(label=label, seed=seed).to_csv(os.path.join(DATA, 'outcomes', f'{task}_{label}_seed{seed}.csv'),
                                                index=False)


def job_noise(task, label, seed, kind):
    """The 100-scene test with random noise added to the actions or to the sensor readings."""
    _, make_env, _, _, run_episodes, _ = sim_imports()
    env = make_env(f'{task}-v0')
    mm = 1000 / env.unwrapped.SCALING
    rows = []
    for level in (ACTION_NOISE if kind == 'action' else OBS_NOISE_MM):
        noise = dict(act_noise=level) if kind == 'action' else dict(obs_noise=level / mm)
        run_env, policy = policy_for(task, label, seed, env, **noise)
        table, _ = run_episodes(run_env, policy, TEST_EPISODES)
        rows.append(table.assign(level=level))
    env.close()
    pd.concat(rows).assign(label=label, seed=seed, noise=kind).to_csv(
        os.path.join(DATA, 'noise', f'{task}_{label}_seed{seed}_{kind}.csv'), index=False)


def job_distance(task, label, seed):
    """Distance to the ball at every step of the 100-scene test (NeedleReach)."""
    _, make_env, _, _, run_episodes, _ = sim_imports()
    env = make_env(f'{task}-v0')
    run_env, policy = policy_for(task, label, seed, env)
    table, trajs = run_episodes(run_env, policy, TEST_EPISODES, record_traj=True)
    check_against_exam(task, label, seed, table)
    mm = 1000 / env.unwrapped.SCALING
    dist = np.array([np.linalg.norm(tr['ag'] - tr['goal'], axis=1) * mm for tr in trajs])
    env.close()
    out = pd.DataFrame(dist, columns=[f's{t}' for t in range(dist.shape[1])])
    out.assign(episode=table.episode, success=table.success, label=label, seed=seed).to_csv(
        os.path.join(DATA, 'distance', f'{task}_{label}_seed{seed}.csv'), index=False)


def job_her(task):
    """How often a sampled transition carries a reward of 0 (success), with the episode's own goal and with HER.
    Uses 100 episodes of random actions. HER as in surgrl/replay.py: with k = 4, 80% of the goals are replaced by the
    place reached at a later step of the same episode, chosen uniformly from t+1 .. T."""
    _, make_env, _, _, run_episodes, _ = sim_imports()
    env = make_env(f'{task}-v0')
    thr = env.unwrapped.distance_threshold
    mm = 1000 / env.unwrapped.SCALING
    _, trajs = run_episodes(env, policy_for(task, 'random', 0, env)[1], TEST_EPISODES, record_traj=True)
    rows = []
    for tr in trajs:
        ag, g = tr['ag'], tr['goal']
        T = len(ag) - 1
        own = np.mean(np.linalg.norm(ag[1:] - g, axis=1) <= thr)
        later = np.mean([np.mean(np.linalg.norm(ag[t + 1] - ag[t + 1:], axis=1) <= thr) for t in range(T)])
        rows.append(dict(own_goal=own, later_goal=later, her_batch=0.2 * own + 0.8 * later,
                         object_moved_mm=np.linalg.norm(ag - ag[0], axis=1).max() * mm))
    env.close()
    pd.DataFrame(rows).to_csv(os.path.join(DATA, 'her', f'{task}.csv'), index=False)


JOBS = dict(scene=job_scene, demo=job_demo, outcomes=job_outcomes, noise=job_noise,
            distance=job_distance, her=job_her)


def job_list():
    """(output file, job) for every test the figures need; slow ones first."""
    jobs = []
    for label in ('expert', 'copy', 'best_copy', 'after_rl'):
        for seed in ([0] if label == 'expert' else SEEDS):
            for kind in ('action', 'observation'):
                jobs.append((f'noise/NeedlePick_{label}_seed{seed}_{kind}.csv', ['noise', 'NeedlePick', label, seed, kind]))
    for label in ('expert', 'copy', 'best_copy', 'before_rl', 'after_rl'):
        for seed in ([0] if label == 'expert' else SEEDS):
            jobs.append((f'outcomes/NeedlePick_{label}_seed{seed}.csv', ['outcomes', 'NeedlePick', label, seed]))
    for label in ('random', 'expert', 'untrained', 'trained'):
        for seed in ([0] if label in ('random', 'expert') else SEEDS):
            jobs.append((f'distance/NeedleReach_{label}_seed{seed}.csv', ['distance', 'NeedleReach', label, seed]))
    for task in ('NeedleReach', 'NeedlePick'):
        jobs.append((f'her/{task}.csv', ['her', task]))
        jobs.append((f'demo/{task}.json', ['demo', task]))
    for task in TASKS:
        jobs.append((f'scenes/{task}.png', ['scene', task]))
    return jobs


def run_jobs(fresh, workers):
    for sub in ('scenes', 'demo', 'outcomes', 'noise', 'distance', 'her'):
        os.makedirs(os.path.join(DATA, sub), exist_ok=True)
    todo = [job for out, job in job_list() if fresh or not os.path.exists(os.path.join(DATA, out))]
    if not todo:
        return
    print(f'running {len(todo)} tests, {workers} at a time', flush=True)
    env = dict(os.environ, OMP_NUM_THREADS='1', PYTHONPATH=ROOT)

    def run(job):
        subprocess.run([sys.executable, os.path.abspath(__file__), '--job', json.dumps(job)], check=True, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print('  done:', ' '.join(map(str, job)), flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(run, todo))


# ---------------------------------------------------------------------------------------------------------------
# Reading results
# ---------------------------------------------------------------------------------------------------------------

def exam(task):
    return pd.read_csv(os.path.join('results', task, 'final_eval.csv'))


def exam_success(task, tag):
    """Success (%) in the 100-scene test, one value per training run (one for the two baselines)."""
    d = exam(task)
    return d[d.tag == tag].groupby('seed').success.mean().values * 100


def saved(kind, pattern):
    import glob
    files = sorted(glob.glob(os.path.join(DATA, kind, pattern)))
    if not files:
        raise SystemExit(f'no files {kind}/{pattern}: run without --only first')
    return pd.concat([pd.read_csv(f) for f in files])


def outcomes(label, task='NeedlePick'):
    return saved('outcomes', f'{task}_{label}_seed*.csv')


def progress(task, tag):
    """Small-test success (%) during training for every run of a method. The x axis is environment steps for RL
    and training updates for copying (which takes no environment steps), in thousands."""
    runs = [pd.read_csv(os.path.join('results', task, tag, f'seed{s}', 'progress.csv')) for s in SEEDS]
    n = min(len(r) for r in runs)
    runs = [r.iloc[:n] for r in runs]
    xcol = 'episodes' if (runs[0].env_steps == 0).all() else 'env_steps'
    return runs[0][xcol].values / 1000, np.array([r.eval_success.values * 100 for r in runs]), runs


def config(task, tag):
    with open(os.path.join('results', task, tag, 'seed0', 'config.json')) as f:
        return json.load(f)


# ---------------------------------------------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------------------------------------------

import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

# The project's palette (as in the README figures): RL blue, copying orange, RL-only green, DDPG / Q-filter purple
BLUE, GREEN, ORANGE, PURPLE = '#2a78d6', '#1baf7a', '#eb6834', '#4a3aa7'
GREY, LIGHT, DARK, INK, INK2 = '#8c8c8c', '#c4c4c4', '#3a3a3a', '#191919', '#666666'
LIGHT_BLUE, LIGHT_ORANGE = '#9cc3ee', '#f6c3a6'
GOOD, BAD, GOOD_ZONE = '#0aac23', '#dc3c3d', '#e3f5e6'
W = 5.5  # inches: the text width of the report template
VAL = 'Validation success (%)'  # the small test during training (seeds 10,000+), not the final test
TEST = 'Test success (%)'       # the final test: 100 scenes (seeds 20,000+) never used in training

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 6.3, 'axes.titlesize': 6.8, 'axes.titleweight': 'bold',
    'axes.titlelocation': 'left', 'axes.titlepad': 3.5, 'axes.labelsize': 6.2, 'axes.labelcolor': INK,
    'xtick.labelsize': 5.8, 'ytick.labelsize': 5.8, 'legend.fontsize': 5.6, 'legend.frameon': False,
    'legend.handlelength': 1.5, 'legend.borderaxespad': 0.3, 'legend.labelspacing': 0.3,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#9a9a9a', 'axes.linewidth': 0.6,
    'xtick.color': '#555555', 'ytick.color': '#555555', 'xtick.major.size': 2.2, 'ytick.major.size': 2.2,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.pad': 1.8, 'ytick.major.pad': 1.8,
    'axes.labelpad': 2, 'axes.grid': True, 'grid.color': '#e7e7e7', 'grid.linewidth': 0.5, 'axes.axisbelow': True,
    'lines.linewidth': 1.2, 'savefig.dpi': 300, 'pdf.fonttype': 42, 'figure.constrained_layout.use': True,
    'figure.constrained_layout.w_pad': 0.025, 'figure.constrained_layout.h_pad': 0.02,
    'figure.constrained_layout.wspace': 0.04,
})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(OUT, f'{name}.{ext}'))
    plt.close(fig)
    print('wrote', name)


def mm(v):
    return f'{v:.1f} mm' if v < 10 else f'{v:.0f} mm'


def no_grid_y(ax):
    ax.grid(axis='y', visible=False)
    ax.tick_params(axis='y', length=0)


def bars(ax, rows, xlabel=TEST):
    """Horizontal bars, top to bottom: (label, values in %, colour). One dot per training run; the bar is the mean."""
    for k, (label, values, colour) in enumerate(rows):
        values = np.atleast_1d(values)
        mean = values.mean()
        ax.barh(k, mean, height=0.64, color=colour, zorder=2)
        if len(values) > 1:
            ax.scatter(values, np.full(len(values), k), s=5, color=INK, edgecolor='white', linewidth=0.35, zorder=3)
        ax.text(max(mean, values.max()) + 3, k, f'{mean:.0f}%', va='center', fontsize=5.6, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 125)
    ax.set_xticks([0, 50, 100])
    ax.set_xlabel(xlabel)
    no_grid_y(ax)


def band(ax, x, Y, colour, label, ls='-', lw=1.2):
    """Mean over the training runs, with the range (lowest to highest run) shaded."""
    ax.fill_between(x, Y.min(axis=0), Y.max(axis=0), color=colour, alpha=0.15, linewidth=0)
    ax.plot(x, Y.mean(axis=0), color=colour, ls=ls, lw=lw, label=label)


def seed_lines(ax, x, Y, colour):
    """One thin line per seed and a thick line for their mean."""
    for k, y in enumerate(Y):
        ax.plot(x, y, color=colour, lw=0.7, alpha=0.42, label='one seed' if k == 0 else None)
    ax.plot(x, np.mean(Y, axis=0), color=colour, lw=1.7, label=f'mean of {len(Y)}')


def picture(ax, path, title=None, mark=None, note=None):
    from PIL import Image
    ax.imshow(Image.open(path))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for side in ax.spines.values():
        side.set_visible(True)
        side.set_color(LIGHT)
        side.set_linewidth(0.6)
    if title:
        ax.set_title(title)
    if mark is not None:  # a tick or a cross after the title
        ax.text(1.0, 1.01, '✓' if mark else '✗', transform=ax.transAxes, ha='right', va='bottom', fontsize=8,
                fontweight='bold', color=GOOD if mark else BAD)
    if note:
        ax.set_xlabel(note, labelpad=2, fontsize=5.8, linespacing=1.25)


NAMES = {'untrained': 'Before learning', 'trained': 'After learning', 'pick_untrained': 'Before learning',
         'before_rl': 'After copying', 'after_rl': 'After RL', 'copy': 'Copying', 'best_copy': 'Copying + clock + decay',
         'expert': 'Scripted expert', 'random': 'Random actions'}


# ---------------------------------------------------------------------------------------------------------------
# The figures
# ---------------------------------------------------------------------------------------------------------------

def fig01_tasks():
    """The two tasks: the start of test scene 1."""
    text = {'NeedleReach': 'move the tool tip to the red ball',
            'NeedlePick': 'pick up the needle and carry it to the red ball'}
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.35))
    for ax, task in zip(axes, TASKS):
        picture(ax, os.path.join(DATA, 'scenes', f'{task}.png'), task, note=text[task])
    save(fig, 'fig01_tasks')


def demo_distance(ax, demo, labels, colours, styles, ylabel):
    for label, colour, ls in zip(labels, colours, styles):
        dist = demo['robots'][label]['dist']
        ax.plot(range(len(dist)), dist, color=colour, ls=ls, label=NAMES[label], zorder=3 if ls != '-' else 2)
    ax.axhspan(0, 5, color=GOOD_ZONE, zorder=0, linewidth=0)
    ax.set_xlim(0, 50)
    ax.set_ylim(0, None)
    ax.set_xlabel('Step')
    ax.set_ylabel(ylabel)
    ax.text(49, 5.8, 'within 5 mm', ha='right', va='bottom', fontsize=5.3, color=INK2)


def fig02_needlereach_demo():
    with open(os.path.join(DATA, 'demo', 'NeedleReach.json')) as f:
        demo = json.load(f)
    fig, axes = plt.subplots(1, 3, figsize=(W, 1.5), gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
    for ax, label, letter in zip(axes, ['untrained', 'trained'], 'ab'):
        r = demo['robots'][label]
        picture(ax, os.path.join(DATA, 'demo', f'NeedleReach_{label}_end.png'), f'({letter}) {NAMES[label]}',
                r['success'], f'step 50: the tip is {mm(r["dist"][-1])}\nfrom the ball')
    demo_distance(axes[2], demo, ['untrained', 'trained'], [GREY, BLUE], ['-', '-'], 'Tip to ball (mm)')
    axes[2].set_title('(c) Tip-to-ball distance')
    axes[2].legend(loc='center right')
    save(fig, 'fig02_needlereach_before_after')


def fig03_needlepick_demo():
    with open(os.path.join(DATA, 'demo', 'NeedlePick.json')) as f:
        demo = json.load(f)
    labels = ['pick_untrained', 'before_rl', 'after_rl']
    fig, axes = plt.subplots(1, 4, figsize=(W, 1.38), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.02]))
    for ax, label, letter in zip(axes, labels, 'abc'):
        r = demo['robots'][label]
        picture(ax, os.path.join(DATA, 'demo', f'NeedlePick_{label}_end.png'), f'({letter}) {NAMES[label]}',
                r['success'], f'step 50: the needle is\n{mm(r["dist"][-1])} from the ball')
    # the untrained robot and the copying robot never move the needle, so their lines lie on top of each other
    demo_distance(axes[3], demo, labels, [GREY, ORANGE, BLUE], ['--', '-', '-'], 'Needle to ball (mm)')
    axes[3].set_title('(d) Distance to ball')
    axes[3].set_ylim(0, 95)
    axes[3].set_yticks([0, 20, 40, 60])
    axes[3].legend(loc='upper right')
    save(fig, 'fig03_needlepick_before_after')


def fig04_needlepick_filmstrip():
    with open(os.path.join(DATA, 'demo', 'NeedlePick.json')) as f:
        demo = json.load(f)
    film, dist = demo['film'], demo['robots']['after_rl']['dist']
    names = ['start', 'the jaw closes', 'carrying the needle', 'at the ball']
    fig, axes = plt.subplots(1, 4, figsize=(W, 1.32))
    for ax, t, name, letter in zip(axes, film['steps'], names, 'abcd'):
        picture(ax, os.path.join(DATA, 'demo', f'NeedlePick_film_t{t}.png'), f'({letter}) Step {t}',
                note=f'{name}\nneedle {mm(dist[t])} from the ball')
    save(fig, 'fig04_needlepick_filmstrip')


def box(ax, x, y, w, h, text, fc='#ffffff', ec=LIGHT, size=6.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.06', fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=size, color=INK, linespacing=1.3)


def arrow(ax, a, b, colour=DARK):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=7, color=colour, lw=0.8, shrinkA=0,
                                 shrinkB=0))


def fig06_method():
    """The final method, as a diagram."""
    cfg = config('NeedlePick', FINAL)
    fig = plt.figure(figsize=(W, 2.05))
    fig.set_layout_engine('none')  # a diagram on one full-size axes: no automatic layout
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, 2.05)
    ax.axis('off')
    note = dict(fontsize=5.6, color=INK2)

    box(ax, 0.05, 0.72, 0.9, 0.62, f'Scripted expert\n\n{cfg["demos"]} demonstration\nepisodes', fc='#f4f4f4')
    arrow(ax, (0.95, 1.12), (1.15, 1.35))
    arrow(ax, (0.95, 0.94), (1.15, 0.7))
    ax.text(1.15, 1.83, '1. Warm-up', fontsize=7, fontweight='bold', color=INK)
    ax.text(1.15, 1.7, f'{cfg["pretrain"]:,} updates on the demos', **note)
    box(ax, 1.15, 1.1, 1.15, 0.5, 'Actor μ$_{BC}$(s, g)\ncopies the expert\n(behaviour cloning)', fc='#fde3d6',
        ec=ORANGE)
    box(ax, 1.15, 0.45, 1.15, 0.5, 'Critics Q$_1$, Q$_2$(s, g, a)\nlearn from the demos\n(TD targets)', fc='#f4f4f4')

    ax.add_patch(FancyBboxPatch((2.5, 0.05), 2.95, 1.95, boxstyle='round,pad=0,rounding_size=0.08', fc='none',
                                ec=LIGHT, lw=0.8))
    ax.text(2.6, 1.83, '2. Residual RL with TD3 + HER', fontsize=7, fontweight='bold', color=INK)
    ax.text(2.6, 1.7, f'{cfg["steps"]:,} environment steps', **note)
    box(ax, 2.62, 1.18, 0.95, 0.4, 'μ$_{BC}$(s, g)\nfrozen', fc='#fde3d6', ec=ORANGE)
    box(ax, 2.62, 0.62, 0.95, 0.4, 'r$_θ$(s, g)\nstarts at 0', fc='#d8e7f8', ec=BLUE)
    arrow(ax, (2.3, 1.36), (2.62, 1.38))
    ax.text(2.46, 1.4, 'freeze', ha='center', va='bottom', **note)
    arrow(ax, (2.3, 0.62), (2.62, 0.4))
    ax.text(2.47, 0.54, 'copy', ha='left', va='bottom', **note)

    ax.add_patch(plt.Circle((3.95, 1.1), 0.1, fc='white', ec=DARK, lw=0.8))
    ax.text(3.95, 1.1, '+', ha='center', va='center', fontsize=8, color=INK)
    arrow(ax, (3.57, 1.38), (3.88, 1.17))
    arrow(ax, (3.57, 0.82), (3.88, 1.03))
    ax.text(3.62, 0.8, f'× β: {cfg["residual_start"]} → {cfg["residual"]}\nover the first\n'
                       f'{cfg["residual_ramp"]:,} steps', fontsize=5.5, color=BLUE, va='top', ha='left',
            linespacing=1.25)
    box(ax, 4.25, 0.92, 1.1, 0.36, 'a = clip(μ$_{BC}$ + β·r$_θ$)\nacts in SurRoL', fc='#f4f4f4', size=5.7)
    arrow(ax, (4.05, 1.1), (4.25, 1.1))
    box(ax, 4.25, 0.12, 1.1, 0.6, 'Replay buffer\nown episodes + HER;\neach batch: 256 own\n+ 64 demo samples',
        fc='#f4f4f4', size=5.5)
    arrow(ax, (4.8, 0.92), (4.8, 0.72))
    box(ax, 2.62, 0.12, 0.95, 0.28, 'Critics Q$_1$, Q$_2$ (TD3)', fc='#f4f4f4', size=5.7)
    arrow(ax, (4.25, 0.26), (3.57, 0.26))
    arrow(ax, (3.1, 0.4), (3.1, 0.62))
    ax.text(3.15, 0.5, 'update r$_θ$', va='center', **note)
    save(fig, 'fig06_method')


def fig07_final_method_training():
    cfg = config('NeedlePick', FINAL)
    x, Y, _ = progress('NeedlePick', FINAL)
    fig, axes = plt.subplots(1, 3, figsize=(W, 1.5), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))

    ax = axes[0]
    steps = np.linspace(0, cfg['steps'], 301)
    beta = cfg['residual_start'] + (cfg['residual'] - cfg['residual_start']) * np.clip(steps / cfg['residual_ramp'], 0, 1)
    ax.plot(steps / 1000, beta, color=BLUE)
    ax.set_ylim(0, 0.22)
    ax.set_xlabel('RL steps (thousands)')
    ax.set_ylabel('β (size of the correction)')
    ax.set_title('(a) The correction grows')

    ax = axes[1]
    seed_lines(ax, x, Y, BLUE)
    ax.set_ylim(0, 102)
    ax.set_xlabel('RL steps (thousands)')
    ax.set_ylabel(VAL)
    ax.set_title('(b) Success during RL')
    ax.legend(loc='lower right')

    ax = axes[2]
    before = outcomes('before_rl').groupby('seed').success.mean().values * 100
    after = exam_success('NeedlePick', FINAL)
    for k in range(len(SEEDS)):
        ax.plot([before[k], after[k]], [k, k], color=LIGHT, lw=1.2, zorder=1)
        ax.scatter(before[k], k, s=14, color=ORANGE, zorder=2, label='before RL' if k == 0 else None)
        ax.scatter(after[k], k, s=14, color=BLUE, zorder=2, label='after RL' if k == 0 else None)
        ax.text(before[k] - 5, k, f'{before[k]:.0f}%', ha='right', va='center', fontsize=5.6)
        ax.text(after[k] + 5, k, f'{after[k]:.0f}%', ha='left', va='center', fontsize=5.6)
    ax.set_yticks(range(len(SEEDS)), [f'seed {s}' for s in SEEDS])
    ax.set_xlim(-22, 122)
    ax.set_ylim(len(SEEDS) - 0.5, -1.3)
    ax.set_xticks([0, 50, 100])
    no_grid_y(ax)
    ax.set_xlabel(TEST)
    ax.set_title('(c) Before vs after RL')
    ax.legend(loc='upper left', ncol=2, handletextpad=0.1, columnspacing=0.8)
    save(fig, 'fig07_final_method_training')


def fig08_needlereach_results():
    fig, axes = plt.subplots(1, 4, figsize=(W, 1.6), gridspec_kw=dict(width_ratios=[1, 1.2, 1, 0.62]))
    ax = axes[0]
    for tag, name, colour, ls in [('TD3+HER', 'TD3 + HER', BLUE, '-'), ('DDPG+HER', 'DDPG + HER', PURPLE, '-'),
                                  ('TD3', 'TD3', BLUE, '--'), ('DDPG', 'DDPG', PURPLE, ':')]:
        x, Y, _ = progress('NeedleReach', tag)
        band(ax, x, Y, colour, name, ls)
    ax.set_ylim(-3, 103)
    ax.set_xlabel('Env. steps (thousands)')
    ax.set_ylabel(VAL)
    ax.set_title('(a) Learning curves')
    ax.legend(loc='center right', bbox_to_anchor=(1, 0.42))

    untrained = saved('distance', 'NeedleReach_untrained_seed*.csv')
    bars(axes[1], [('Random actions', exam_success('NeedleReach', 'Random'), LIGHT),
                   ('Before learning', untrained.groupby('seed').success.mean().values * 100, GREY),
                   ('DDPG', exam_success('NeedleReach', 'DDPG'), PURPLE),
                   ('TD3', exam_success('NeedleReach', 'TD3'), BLUE),
                   ('DDPG + HER', exam_success('NeedleReach', 'DDPG+HER'), PURPLE),
                   ('TD3 + HER', exam_success('NeedleReach', 'TD3+HER'), BLUE),
                   ('Scripted expert', exam_success('NeedleReach', 'Scripted expert'), DARK)])
    axes[1].set_title('(b) Test success')

    ax = axes[2]  # median over the 100 test scenes (and the runs), with the middle half shaded; named at the line ends
    cols = [f's{t}' for t in range(51)]
    for label, colour, name, dy in (('untrained', GREY, 'before learning', 1.25), ('expert', DARK, 'expert', 1.3),
                                    ('trained', BLUE, 'TD3 + HER', 0.72)):
        d = saved('distance', f'NeedleReach_{label}_seed*.csv')[cols].values
        q1, med, q3 = np.percentile(d, [25, 50, 75], axis=0)
        ax.fill_between(range(51), q1, q3, color=colour, alpha=0.2, linewidth=0)
        ax.plot(range(51), med, color=colour)
        ax.text(50, med[-1] * dy, name, ha='right', va='bottom' if dy > 1 else 'top', fontsize=5.6, color=INK)
    ax.axhline(5, color=INK2, ls='--', lw=0.7)
    ax.text(50, 5.4, '5 mm', fontsize=5.3, color=INK2, va='bottom', ha='right')
    ax.set_yscale('log')
    ax.set_ylim(0.3, 150)
    ax.set_xlim(0, 50)
    ax.set_xlabel('Step')
    ax.set_ylabel('Tip to ball (mm)')
    ax.set_title('(c) Distance')

    ax = axes[3]
    her = pd.read_csv(os.path.join(DATA, 'her', 'NeedleReach.csv'))
    vals = [her.own_goal.mean() * 100, her.her_batch.mean() * 100]
    ax.bar([0, 1], vals, color=[GREY, BLUE], width=0.62)
    for k, v in enumerate(vals):
        ax.text(k, v + 0.3, f'{v:.2f}%' if v < 1 else f'{v:.1f}%', ha='center', va='bottom', fontsize=5.6)
    ax.set_xticks([0, 1], ['own\ngoal', 'with\nHER'])
    ax.set_ylim(0, max(vals) * 1.22)
    ax.set_ylabel('Rewarded transitions (%)')
    ax.grid(axis='x', visible=False)
    ax.set_title('(d) HER')
    save(fig, 'fig08_needlereach_results')


OUTCOME_PARTS = [('success', 'success', BLUE), ('lifted', 'lifted, missed', '#7f7f7f'),
                 ('closed', 'closed, no lift', '#b5b5b5'), ('never', 'never closed', '#dcdcdc')]


def outcome_shares(d):
    ok = d.success == 1
    return dict(success=ok.mean() * 100, lifted=(d.lifted & ~ok).mean() * 100,
                closed=(~d.lifted & ~ok & d.closed).mean() * 100, never=(~d.lifted & ~ok & ~d.closed).mean() * 100)


def fig09_needlepick_results():
    fig, axes = plt.subplots(1, 3, figsize=(W, 1.7), gridspec_kw=dict(width_ratios=[0.95, 1.2, 1.35]))
    ax = axes[0]
    x, Y, _ = progress('NeedlePick', 'TD3+HER')
    band(ax, x, Y, GREEN, 'RL only')
    x, Y, _ = progress('NeedlePick', FINAL)
    band(ax, x, Y, BLUE, 'Final method')
    ax.set_ylim(-3, 103)
    ax.set_xlabel('Env. steps (thousands)')
    ax.set_ylabel(VAL)
    ax.set_title('(a) Learning curves')
    ax.legend(loc='lower right', bbox_to_anchor=(1, 0.08))

    bars(axes[1], [('Random actions', exam_success('NeedlePick', 'Random'), LIGHT),
                   ('RL only', exam_success('NeedlePick', 'TD3+HER'), GREEN),
                   ('Copying only', exam_success('NeedlePick', COPY), ORANGE),
                   ('Final, before RL', outcomes('before_rl').groupby('seed').success.mean().values * 100,
                    LIGHT_BLUE),
                   ('Final method', exam_success('NeedlePick', FINAL), BLUE),
                   ('Scripted expert', exam_success('NeedlePick', 'Scripted expert'), DARK)])
    axes[1].set_title('(b) Test success')

    ax = axes[2]  # what happens in each test scene, in order: never closes the jaw / closes it / lifts the needle / success
    groups = [('Copying only', 'copy'), ('Final, before RL', 'before_rl'), ('Final method', 'after_rl')]
    for k, (_, label) in enumerate(groups):
        shares, left = outcome_shares(outcomes(label)), 0
        for key, name, colour in OUTCOME_PARTS:
            ax.barh(k, shares[key], left=left, color=colour, height=0.6, edgecolor='white', linewidth=0.6,
                    label=name if k == 0 else None)
            if shares[key] >= 9:
                ax.text(left + shares[key] / 2, k, f'{shares[key]:.0f}', ha='center', va='center', fontsize=5.4,
                        color='white' if key in ('success', 'lifted') else INK)
            left += shares[key]
    ax.set_yticks(range(3), [g[0] for g in groups])
    ax.set_ylim(2.45, -1.6)  # room for the legend above the bars
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.grid(visible=False)
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel('Test scenes (%)')
    ax.set_title('(c) How far the robot gets')
    ax.legend(loc='upper left', ncol=2, fontsize=5.3, handlelength=0.8, handletextpad=0.3, columnspacing=0.7,
              bbox_to_anchor=(-0.03, 1.02))
    save(fig, 'fig09_needlepick_results')


def fig10_needlepick_alternatives():
    fig, axes = plt.subplots(1, 3, figsize=(W, 1.55), gridspec_kw=dict(width_ratios=[0.9, 1.25, 1.15]))
    bars(axes[0], [('Copying', exam_success('NeedlePick', COPY), ORANGE),
                   ('+ decay', exam_success('NeedlePick', 'BC-100demos+LRDecay'), ORANGE),
                   ('+ clock', exam_success('NeedlePick', 'BC-100demos+Clock'), ORANGE),
                   ('+ clock + decay', exam_success('NeedlePick', BEST_COPY), ORANGE)])
    axes[0].set_title('(a) Copying variants')

    bars(axes[1], [('RL only', exam_success('NeedlePick', 'TD3+HER'), GREEN),
                   ('DDPG + Q-filter', exam_success('NeedlePick', 'DDPG+HER+Demo100+QF-BC'), PURPLE),
                   ('TD3 + Q-filter + warm-up', exam_success('NeedlePick', 'TD3+HER+Demo100+QF-BC+WarmUp'), PURPLE),
                   ('Final method + clock', exam_success('NeedlePick', FINAL + '+Clock'), LIGHT_BLUE),
                   ('Final method', exam_success('NeedlePick', FINAL), BLUE)])
    axes[1].set_title('(b) RL variants')

    ax = axes[2]  # the step at which the needle is first within 5 mm of the ball, over all test scenes and runs
    d = exam('NeedlePick')
    steps = np.arange(51)
    for name, tag, colour, ls in (('Expert', 'Scripted expert', DARK, '-'), ('Copying', COPY, ORANGE, '--'),
                                  ('+ clock + decay', BEST_COPY, ORANGE, '-'), ('Final method', FINAL, BLUE, '-')):
        first = d[d.tag == tag].steps_to_success.values
        ax.plot(steps, [(first <= t).mean() * 100 for t in steps], color=colour, ls=ls, label=name)
    ax.set_xlim(0, 50)
    ax.set_ylim(0, 145)  # room for the legend above the lines
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel('Step')
    ax.set_ylabel('Needle at the ball (%)')
    ax.set_title('(c) How fast')
    ax.legend(loc='upper left', bbox_to_anchor=(-0.02, 1.0), handlelength=1.2, fontsize=5.3)
    save(fig, 'fig10_needlepick_alternatives')


def fig11_robustness():
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.75))
    rows = [('expert', DARK, '-', 'Scripted expert'), ('copy', ORANGE, '--', 'Copying'),
            ('best_copy', ORANGE, '-', 'Copying + clock + decay'), ('after_rl', BLUE, '-', 'Final method')]
    for ax, kind, levels, xlabel, letter in (
            (axes[0], 'action', ACTION_NOISE, 'Action noise (standard deviation)', 'a'),
            (axes[1], 'observation', OBS_NOISE_MM, 'Sensor noise (standard deviation, mm)', 'b')):
        for label, colour, ls, name in rows:
            d = saved('noise', f'NeedlePick_{label}_seed*_{kind}.csv')
            zero = exam('NeedlePick')
            zero = zero[zero.tag == EXAM_TAG[label]].groupby('seed').success.mean() * 100
            per = d.groupby(['level', 'seed']).success.mean().unstack() * 100  # rows: noise level, columns: run
            Y = np.column_stack([zero.reindex(per.columns).values, per.values.T])  # runs x levels, no noise first
            x = np.arange(Y.shape[1])  # equally spaced: each level doubles the one before
            if Y.shape[0] > 1:
                ax.fill_between(x, Y.min(axis=0), Y.max(axis=0), color=colour, alpha=0.13, linewidth=0)
            ax.plot(x, Y.mean(axis=0), color=colour, ls=ls, marker='o', ms=2.3, label=name if letter == 'a' else None)
        ax.set_xticks(range(len(levels) + 1), ['0'] + [f'{v:g}' for v in levels])
        ax.set_ylim(-3, 103)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(TEST)
        ax.set_title(f'({letter}) Noise on the {"actions" if kind == "action" else "sensors"}')
    fig.legend(loc='outside upper center', ncol=4)
    save(fig, 'fig11_robustness')


def seed_panels(task, methods, name, xlabel, ylabel=VAL, legend_at=-1, legend_loc='lower right'):
    fig, axes = plt.subplots(1, len(methods), figsize=(W, 1.45), sharey=True)
    for ax, (title, tag, colour), letter in zip(axes, methods, 'abcd'):
        x, Y, _ = progress(task, tag)
        seed_lines(ax, x, Y, colour)
        ax.set_ylim(-3, 103)
        ax.set_xlabel(xlabel)
        ax.set_title(f'({letter}) {title}')
    axes[0].set_ylabel(ylabel)
    axes[legend_at].legend(loc=legend_loc)
    save(fig, name)


def figA1_needlereach_runs():
    seed_panels('NeedleReach', [('DDPG', 'DDPG', PURPLE), ('TD3', 'TD3', BLUE), ('DDPG + HER', 'DDPG+HER', PURPLE),
                                ('TD3 + HER', 'TD3+HER', BLUE)], 'figA1_needlereach_runs', 'Env. steps (thousands)')


def figA2_needlepick_runs():
    # RL only (flat at 0) is already in Fig. 9(a)
    seed_panels('NeedlePick', [('DDPG + Q-filter', 'DDPG+HER+Demo100+QF-BC', PURPLE),
                               ('TD3 + Q-filter + warm-up', 'TD3+HER+Demo100+QF-BC+WarmUp', PURPLE),
                               ('Final method + clock', FINAL + '+Clock', LIGHT_BLUE)],
                'figA2_needlepick_rl_variant_runs', 'Env. steps (thousands)', legend_at=0, legend_loc='center right')


def figA3_copying_runs():
    seed_panels('NeedlePick', [('Copying', COPY, ORANGE), ('+ decay', 'BC-100demos+LRDecay', ORANGE),
                               ('+ clock', 'BC-100demos+Clock', ORANGE), ('+ clock + decay', BEST_COPY, ORANGE)],
                'figA3_needlepick_copying_runs', 'Updates (thousands)')


def figA4_final_training_signals():
    _, _, runs = progress('NeedlePick', FINAL)
    fig, axes = plt.subplots(1, 3, figsize=(W, 1.4))
    for ax, col, title, letter in ((axes[0], 'train_success', 'Practice episodes', 'a'),
                                   (axes[1], 'critic_loss', 'Critic loss', 'b'), (axes[2], 'q_mean', 'Mean Q-value', 'c')):
        Y = np.array([r[col].values for r in runs]) * (100 if col == 'train_success' else 1)
        seed_lines(ax, runs[0].env_steps / 1000, Y, BLUE)
        ax.set_xlim(0, None)
        ax.set_xlabel('RL steps (thousands)')
        ax.set_title(f'({letter}) {title}')
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel('Success, with exploration (%)')
    axes[2].legend(loc='lower left')
    save(fig, 'figA4_final_method_training_signals')


FIGURES = [fig01_tasks, fig02_needlereach_demo, fig03_needlepick_demo, fig04_needlepick_filmstrip,
           fig06_method, fig07_final_method_training, fig08_needlereach_results, fig09_needlepick_results,
           fig10_needlepick_alternatives, fig11_robustness, figA1_needlereach_runs,
           figA2_needlepick_runs, figA3_copying_runs, figA4_final_training_signals]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--only', nargs='+', default=None, help='figure numbers, e.g. 01 09 A1')
    p.add_argument('--fresh', action='store_true', help='run the saved tests in assets/report/ again')
    p.add_argument('--workers', type=int, default=7)
    p.add_argument('--job', help=argparse.SUPPRESS)  # used by the script itself
    a = p.parse_args()
    os.chdir(ROOT)
    if a.job:
        kind, *args = json.loads(a.job)
        JOBS[kind](*args)
        return
    run_jobs(a.fresh, a.workers)
    for fig in FIGURES:
        number = fig.__name__[3:].split('_')[0]
        if a.only is None or number in a.only:
            fig()


if __name__ == '__main__':
    main()
