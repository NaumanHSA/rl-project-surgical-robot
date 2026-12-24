"""Helpers for the notebooks: reading the learning curves and showing recorded episodes side by side as a GIF.

The figures of the README and of the report are drawn by scripts/make_readme_figures.py and
scripts/make_report_figures.py.
"""

import glob
import io
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(ROOT, 'results')


def load_progress(task: str) -> pd.DataFrame:
    """Read all progress.csv files of one task.

    Args:
        task: Task name without the version, e.g. 'NeedlePick'.

    Returns:
        One long DataFrame with every column of progress.csv plus tag and seed (empty if there are no runs).
    """
    frames = []
    for f in sorted(glob.glob(os.path.join(RES_DIR, task, '*', 'seed*', 'progress.csv'))):
        with open(os.path.join(os.path.dirname(f), 'config.json')) as fc:
            cfg = json.load(fc)
        df = pd.read_csv(f)
        if len(df):
            frames.append(df.assign(tag=cfg['tag'], seed=cfg['seed']))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def show_side_by_side(left: list, right: list, fps: int = 10) -> None:
    """Show two recorded episodes next to each other as one looping animation (notebooks only).

    Args:
        left: RGB frames, as returned by surgrl.evaluate.record_frames.
        right: RGB frames of the same length and height.
        fps: Frames per second of the animation.
    """
    from IPython.display import Image, display
    from PIL import Image as PILImage

    images = [PILImage.fromarray(np.hstack([a, b])) for a, b in zip(left, right, strict=True)]
    buffer = io.BytesIO()
    images[0].save(buffer, format='GIF', save_all=True, append_images=images[1:], duration=1000 // fps, loop=0)
    display(Image(data=buffer.getvalue()))
