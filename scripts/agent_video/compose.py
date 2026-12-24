import glob
import os
import sys

import numpy as np
import pandas as pd

from video_common import (BLUE, GREY, ORANGE, FPS, Video, figure, new_frame, result, side_by_side, text, to_image,
                          video_panel)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA, OUT = sys.argv[1], sys.argv[2]
FINAL = 'TD3+HER+Demo100+WarmUp+Residual0.2+Ramp'
HOLD = 3
PICK_SCENES = (3, 5, 0)
REACH = ('Task 1: NeedleReach', 'Move the tool tip to the red ball.')
PICK = ('Task 2: NeedlePick', 'Pick up the needle and carry it to the red ball.')
FOOTER = ('The same scene for every robot   -   50 steps per episode, shown at 10 steps per second   -   success: within 5 mm at the last step')


def score(task, tag):
    d = pd.read_csv(os.path.join(ROOT, 'results', task, 'final_eval.csv'))
    return d[d.tag == tag].groupby('seed').success.mean().mean() * 100


def load(name):
    with np.load(os.path.join(DATA, name)) as z:
        return dict(z)


def episode(data, label, k):
    return [data[f'{label}_{k}_{key}'] for key in ('frames', 'dist', 'succ')]


def play(video, heading, panels, label):
    ymax = int(np.ceil(max(p[4].max() for p in panels) / 10) * 10)
    for t in range(len(panels[0][3])):
        im = side_by_side(heading, panels, t, ymax, label)
        video.add(im, HOLD)
    video.add(im, FPS)


def play_grid(video, label, name):
    episodes = []
    for c in range(4):
        data = load(f'grid_{label}_{c}.npz')
        episodes += [episode(data, label, k) for k in range(3)]
    steps = len(episodes[0][0])
    color = ORANGE if label == 'copy' else BLUE
    for t in range(steps):
        wins = f'{sum(int(succ[-1]) for _, _, succ in episodes)} of 12 succeeded' if t == steps - 1 else ''
        im = new_frame(PICK[0], f'Test scenes 1 to 12, {name}.', wins)
        for s, (frames, _, succ) in enumerate(episodes):
            x, y = 145 + (s % 4) * 410, 120 + (s // 4) * 315
            video_panel(im, x, y, 400, frames[t], color)
            text(im, (x + 10, y + 14), str(s + 1), 22, bold=True)
            if t == steps - 1:
                result(im, (x + 388, y + 288), succ[-1])
        video.add(im, HOLD)
    video.add(im, int(1.5 * FPS))


def scoreboard():
    before_rl = glob.glob(os.path.join(ROOT, 'assets', 'report', 'outcomes', 'NeedlePick_before_rl_seed*.csv'))
    scores = {
            'NeedleReach: without HER': 0,
            'NeedleReach: TD3 + HER': score('NeedleReach', 'TD3+HER'),
            'NeedlePick: RL only': 0,
            'NeedlePick: copy only': np.mean([pd.read_csv(f).success.mean() * 100 for f in before_rl]),
            'NeedlePick: copy + RL': score('NeedlePick', FINAL),
            'NeedlePick: scripted expert': 100,
            }
    fig, ax = figure(1800, 900)
    bars = ax.barh(list(scores), list(scores.values()), color=BLUE, alpha=0.8)
    ax.bar_label(bars, fmt='%.0f%%', padding=3)
    ax.invert_yaxis()
    ax.set(xlim=(0, 108), xlabel='Success on 100 unseen test scenes (%)')
    im = new_frame('Test scores', 'Both tasks, 100 unseen scenes.')
    im.paste(to_image(fig), (60, 120))
    return im


def main():
    video = Video(OUT)

    reach = load('reach.npz')
    for k in range(2):
        panels = [('Before learning', 'the untrained network', GREY, *episode(reach, 'before', k)),
                  ('After RL', 'TD3 + HER, 15,000 steps', BLUE, *episode(reach, 'after', k))]
        play(video, (*REACH, '', FOOTER), panels, 'tip to ball')

    robots = {
        'untrained': ('Before learning', 'the untrained network', GREY),
        'copy': ('After copying the expert', '100 demonstrations, no RL yet', ORANGE),
        'rl': ('After RL', 'final method', BLUE),
    }
    for j in range(len(PICK_SCENES)):
        panels = [(*info, *episode(load(f'pick_s{j}_{key}.npz'), key, 0)) for key, info in robots.items()]
        play(video, (*PICK, '', FOOTER), panels, 'needle to ball')

    play_grid(video, 'copy', 'copy only')
    play_grid(video, 'rl', 'copy + RL')
    video.add(scoreboard(), 7 * FPS)
    video.close()


if __name__ == '__main__':
    main()
