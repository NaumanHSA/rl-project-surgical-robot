"""Make the README figures from the result files in results/.

Usage (from the repository folder):
    python scripts/make_readme_figures.py

Writes:
    figures/tasks.png                      the two tasks: simulator render of a start state (red sphere = goal)
    figures/needle_reach_learning.png      NeedleReach: success while learning, with and without HER
    figures/needle_pick_exam.png           NeedlePick: final exam of every method
    figures/needle_pick_final_method.png   NeedlePick: the final method while it practises with RL
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from surgrl.viz import load_progress  # noqa: E402

FIG_DIR = os.path.join(ROOT, 'figures')
BLUE, GREEN, ORANGE, PURPLE, GREY = '#2a78d6', '#1baf7a', '#eb6834', '#4a3aa7', '#8c8c8c'
FINAL = 'TD3+HER+Demo100+WarmUp+Residual0.2+Ramp'
plt.rcParams.update({
    'font.size': 11,
    'axes.titlesize': 12,
     'axes.titleweight': 'bold',
     'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'savefig.dpi': 160,
    'savefig.bbox': 'tight',
    'legend.frameon': False
})


def save(fig, name):
    """Save a figure in figures/ and close it.

    Args:
        fig: The figure.
        name: File name, e.g. 'tasks.png'.
    """
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, name))
    plt.close(fig)
    print('wrote figures/' + name)


def needle_reach_learning():
    """NeedleReach: success during training of the four methods, mean over seeds with the range shaded."""
    runs = load_progress('NeedleReach')
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    styles = {'TD3+HER': ('TD3 + HER', BLUE, '-'), 'DDPG+HER': ('DDPG + HER', PURPLE, '-'),
              'TD3': ('TD3 without HER', BLUE, '--'), 'DDPG': ('DDPG without HER', PURPLE, '--')}
    for tag, (label, color, style) in styles.items():
        piv = runs[runs.tag == tag].pivot_table(index='env_steps', columns='seed', values='eval_success') * 100
        x = piv.index / 1000
        ax.fill_between(x, piv.min(axis=1), piv.max(axis=1), color=color, alpha=0.12, linewidth=0)
        ax.plot(x, piv.mean(axis=1), color=color, linestyle=style, linewidth=2, label=label)
    ax.set(title='NeedleReach: the robot only learns with HER', xlabel='Training steps (thousands)',
           ylabel='Success on 10 test goals (%)', ylim=(-3, 103), xlim=(0, 15))
    ax.legend(loc='center right', title='Mean of 5 seeds (band: lowest to highest seed)', title_fontsize=9)
    save(fig, 'needle_reach_learning.png')


def needle_pick_exam():
    """NeedlePick: final-exam success of every method, one dot per seed."""
    rows = [  # tag, label, kind; None starts the second group
        (FINAL, 'Final method: copy, then a growing RL correction', 'Copying + RL'),
        ('BC-100demos', 'Copying only (behaviour cloning)', 'Copying only'),
        ('TD3+HER', 'RL only (TD3 + HER, the NeedleReach method)', 'RL only'),
        None,
        ('BC-100demos+Clock', 'Copying + clock', 'Copying only'),
        ('BC-100demos+LRDecay', 'Copying + learning-rate decay', 'Copying only'),
        ('BC-100demos+Clock+LRDecay', 'Copying + clock + decay', 'Copying only'),
        ('TD3+HER+Demo100+QF-BC+WarmUp', 'RL + Q-filtered copying + warm-up', 'Copying + RL'),
        ('DDPG+HER+Demo100+QF-BC', 'DDPG + HER + Q-filtered copying', 'Copying + RL'),
        (FINAL + '+Clock', 'Final method + clock', 'Copying + RL'),
    ]
    colors = {'Copying + RL': BLUE, 'Copying only': ORANGE, 'RL only': GREEN}
    exam = pd.read_csv(os.path.join(ROOT, 'results', 'NeedlePick', 'final_eval.csv'))
    per_seed = exam.groupby(['tag', 'seed']).success.mean() * 100

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    y, ticks, labels = 0, [], []
    for row in rows:
        if row is None:
            y += 0.7  # gap between the two groups
            continue
        tag, label, kind = row
        seeds = per_seed.loc[tag]
        ax.barh(y, seeds.mean(), height=0.62, color=colors[kind])
        ax.scatter(seeds, [y] * len(seeds), color='black', s=12, zorder=3)
        ax.text(max(seeds.max(), seeds.mean()) + 1.5, y, f'{seeds.mean():.0f}%', va='center', fontsize=10)
        ticks.append(y)
        labels.append(label)
        y += 1
    ax.axvline(100, color=GREY, linestyle='--', linewidth=1)
    ax.set_yticks(ticks, labels)
    ax.get_yticklabels()[0].set_fontweight('bold')
    ax.invert_yaxis()
    ax.set(xlim=(0, 112), xlabel='Success in the final exam (%): 100 new episodes per robot, mean of 5 seeds',
           title='NeedlePick final exam: our method and its baselines (top), other methods we tried (bottom)')
    ax.grid(axis='y', visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    handles.append(plt.Line2D([], [], color='black', marker='o', linestyle='', markersize=4))
    handles.append(plt.Line2D([], [], color=GREY, linestyle='--', linewidth=1))
    ax.legend(handles, [*colors, 'one seed', 'scripted expert'], loc='lower right')
    save(fig, 'needle_pick_exam.png')


def needle_pick_final_method():
    """NeedlePick: success of the final method while it practises with RL, and the size of the correction."""
    runs = load_progress('NeedlePick')
    piv = runs[runs.tag == FINAL].pivot_table(index='env_steps', columns='seed', values='eval_success') * 100
    x = piv.index / 1000
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.5, 5.4), sharex=True, height_ratios=[2.3, 1])
    for seed in piv.columns:
        top.plot(x, piv[seed], color=BLUE, alpha=0.35, linewidth=1,
                 label='one seed' if seed == piv.columns[0] else None)
    top.plot(x, piv.mean(axis=1), color=BLUE, linewidth=2.5, marker='o', markersize=4, label='mean of 5 seeds')
    top.set(title='NeedlePick: the final method practising with RL', ylabel='Success on 40 test episodes (%)',
            ylim=(0, 102))
    top.legend(loc='lower right')
    steps = pd.Series(range(0, 30001, 250)) / 1000
    bottom.plot(steps, 0.01 + 0.19 * (steps / 15).clip(upper=1), color=BLUE, linewidth=2)
    bottom.set(ylabel='RL correction\nsize (beta)',
               xlabel='Practice steps with RL (thousands); step 0 is right after copying', ylim=(0, 0.22), xlim=(0, 30))
    fig.align_ylabels()
    save(fig, 'needle_pick_final_method.png')


def tasks():
    """The two tasks: a picture of each simulator at the start of an episode (red ball = goal)."""
    from surgrl.envs import make_env
    titles = {'NeedleReach-v0': 'NeedleReach: move the tip to the goal',
              'NeedlePick-v0': 'NeedlePick: carry the needle to the goal'}

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, (env_id, title) in zip(axes, titles.items()):
        env = make_env(env_id)
        env.reset(seed=0)
        ax.imshow(env.unwrapped.render(640, 480)[60:420, 110:560])

        env.close()
        ax.set_title(title)
        ax.axis("off")

    fig.suptitle("The two SurRoL tasks (start state; the red sphere is the goal)")
    save(fig, "tasks.png")


if __name__ == '__main__':
    tasks()
    needle_reach_learning()
    needle_pick_exam()
    needle_pick_final_method()
