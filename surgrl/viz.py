"""This module contains functions for plotting learning curves and showing recorded episodes side by side as a GIF animation."""

import glob
import io
import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from surgrl.stats import mean_ci_t

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT, 'figures')
RES_DIR = os.path.join(ROOT, 'results')

# Colour-blind-safe palette (Okabe & Ito); our method always gets the strongest colour.
COLORS = {
    'TD3+HER+Demo100+QF-BC+WarmUp': '#D55E00',   # ours
    'TD3+HER+Demo100+QF-BC': '#E69F00',
    'DDPG+HER+Demo100+QF-BC': '#0072B2',
    'TD3+HER+Demo100': '#CC79A7',
    'TD3+Demo100+QF-BC': '#E69F00',
    'TD3+HER': '#009E73',
    'DDPG+HER': '#56B4E9',
    'TD3': '#999999',
    'DDPG': '#000000',
    'BC-100demos': '#8C6D31',
    'Scripted expert': '#444444',
    'Random': '#BBBBBB',
}
LABELS = {
    'TD3+HER+Demo100+QF-BC+WarmUp': 'Ours: TD3 + HER + warm-up + Q-filtered demos',
    'TD3+HER+Demo100+QF-BC': 'TD3 + HER + Q-filtered demos (no warm-up)',
    'DDPG+HER+Demo100+QF-BC': 'DDPG + HER + Q-filtered demos (Nair et al.)',
    'TD3+HER+Demo100': 'TD3 + HER + demos in replay (no BC)',
    'TD3+Demo100+QF-BC': 'TD3 + Q-filtered demos (no HER)',
    'TD3+HER': 'TD3 + HER (no demos)',
    'DDPG+HER': 'DDPG + HER',
    'TD3': 'TD3',
    'DDPG': 'DDPG',
    'BC-100demos': 'Behaviour cloning (100 demos)',
    'Scripted expert': 'Scripted expert',
    'Random': 'Random policy',
}


def set_style():
    mpl.rcParams.update({
        'figure.dpi': 110, 'savefig.dpi': 220, 'savefig.bbox': 'tight',
        'font.size': 12, 'axes.titlesize': 13, 'axes.labelsize': 12, 'legend.fontsize': 10.5,
        'xtick.labelsize': 11, 'ytick.labelsize': 11, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.alpha': 0.25, 'grid.linestyle': '-', 'lines.linewidth': 2.2,
        'legend.frameon': False, 'axes.titleweight': 'bold', 'figure.constrained_layout.use': True,
    })


def savefig(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, name + '.pdf'))
    fig.savefig(os.path.join(FIG_DIR, name + '.png'))


def load_progress(task):
    """All progress.csv files of one task, as one long DataFrame with tag and seed columns."""
    frames = []
    for f in sorted(glob.glob(os.path.join(RES_DIR, task, '*', 'seed*', 'progress.csv'))):
        cfg = json.load(open(os.path.join(os.path.dirname(f), 'config.json')))
        df = pd.read_csv(f)
        if len(df):
            frames.append(df.assign(tag=cfg['tag'], seed=cfg['seed']))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def curve_band(ax, df, tag, metric='eval_success', smooth=1, label=None, **kw):
    """Mean across seeds with a 95% Student-t confidence band; x = environment steps."""
    d = df[df.tag == tag]
    if d.empty:
        return
    piv = d.pivot_table(index='env_steps', columns='seed', values=metric).sort_index()
    piv = piv.dropna(axis=0, how='any') if piv.shape[1] > 1 else piv
    if smooth > 1:
        piv = piv.rolling(smooth, min_periods=1).mean()
    stats = np.array([mean_ci_t(row.values) for _, row in piv.iterrows()])
    x = piv.index.values / 1000.0
    c = COLORS.get(tag, None)
    ax.plot(x, stats[:, 0], color=c, label=(label or LABELS.get(tag, tag)) + f'  (n={piv.shape[1]})', **kw)
    ax.fill_between(
        x, 
        np.clip(stats[:, 1], 0, None) if metric.endswith('success') else stats[:, 1],
        np.clip(stats[:, 2], None, 1) if metric.endswith('success') else stats[:, 2],
        color=c, 
        alpha=0.18, 
        linewidth=0
    )


def show_side_by_side(left, right, fps=10):
    """Show two recorded episodes next to each other as one looping animation (notebooks only).

    left and right are lists of RGB frames, as returned by surgrl.evaluate.record_frames.
    """
    from IPython.display import Image, display
    from PIL import Image as PILImage
    images = [PILImage.fromarray(np.hstack([a, b])) for a, b in zip(left, right)]
    buffer = io.BytesIO()
    images[0].save(buffer, format='GIF', save_all=True, append_images=images[1:], duration=1000 // fps, loop=0)
    display(Image(data=buffer.getvalue()))
