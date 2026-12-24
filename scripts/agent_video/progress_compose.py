import argparse
import json
import os

import numpy as np

from video_common import BLUE, GREY, MUTED, ORANGE, FPS, Video, distance_plot, figure, new_frame, result, side_by_side, step_line, text, to_image, video_panel

HOLD = 3
PAUSE = int(1.2 * FPS)
ADVANCE = int(2.4 * FPS)
COMPARE_PAUSE = 3 * FPS
HEADINGS = {
            'NeedleReach': ('Task 1: NeedleReach', 'Move the tool tip to the red ball.'),
            'NeedlePick': ('Task 2: NeedlePick', 'Pick up the needle and carry it to the red ball.'),
            }
COLORS = {'untrained': GREY, 'warmup': ORANGE}
FOOTER = '50 steps per episode   -   success: within 5 mm at the last step'


def plan_timing(stops, fps, max_seconds, default_hold=HOLD):
    moves = sum(a['episode'] != b['episode'] for a, b in zip(stops, stops[1:]))
    hold = default_hold
    while True:
        clips = sum(s.get('n_frames', 51) * hold + PAUSE for s in stops)
        compare = stops[-1].get('n_frames', 51) * hold + COMPARE_PAUSE if len(stops) > 1 else 0
        total = clips + moves * ADVANCE + compare
        if total <= max_seconds * fps:
            return dict(hold=hold, total_frames=total)
        if hold == 1:
            raise SystemExit(f'The video cannot fit in {max_seconds}s')
        hold -= 1


def curve_plot(curve, stops, x, active=None):
    episodes = np.array(curve['episodes'])
    success = 100 * np.array(curve['eval_success'])
    fig, ax = figure(1100, 250)
    if 'band_low' in curve:
        ax.fill_between(episodes, 100 * np.array(curve['band_low']), 100 * np.array(curve['band_high']),
                        color=BLUE, alpha=0.15, lw=0, label=f'range of {curve["n_seeds"]} seeds')  # fmt: skip
    shown = episodes <= x
    ax.plot(np.append(episodes[shown], x), np.append(success[shown], np.interp(x, episodes, success)),
            color=BLUE, lw=2, label='this run')  # fmt: skip
    ax.plot([s['episode'] for s in stops], [100 * s['eval_success'] for s in stops], 'o', color=BLUE, alpha=0.4,
            ms=5, clip_on=False)  # fmt: skip
    if active is not None:
        ax.plot(active['episode'], 100 * active['eval_success'], 'o', color=ORANGE, ms=8, clip_on=False)
    ax.set(xlim=(0, max(episodes[-1], 1)), ylim=(0, 103), yticks=[0, 50, 100], xlabel=curve['x_axis_label'].lower())
    ax.set_title('success (%)', loc='left', color=MUTED, fontsize=8)
    ax.grid(axis='y')
    ax.legend(loc='lower right', bbox_to_anchor=(1, 1), frameon=False, borderaxespad=0.2, ncols=2)
    return to_image(fig)


def compose(manifest_path, out_path, max_seconds=120.0, hold=HOLD):
    with open(manifest_path) as f:
        manifest = json.load(f)
    meta, curve, stops = manifest['meta'], manifest['curve'], manifest['stops']

    clips = []
    for stop in stops:
        with np.load(os.path.join(os.path.dirname(os.path.abspath(manifest_path)), stop['clip'])) as z:
            clips.append([z[f'{stop["label"]}_0_{key}'] for key in ('frames', 'dist', 'succ')])
        stop['n_frames'] = len(clips[-1][0])
    hold = plan_timing(stops, FPS, max_seconds, hold)['hold']
    longest = max(c[1].max() for c in clips)
    ymax = int(np.ceil(longest / 10) * 10)
    title, subtitle = HEADINGS[meta['task']]
    label = meta['dist_label']

    def stop_frame(stop, clip, t, x, active=None):
        frames, dist, succ = clip
        color = COLORS.get(stop['role'], BLUE)
        im = new_frame(title, subtitle, footer=FOOTER)
        text(im, (600, 144), stop['display_label'], 31, bold=True, anchor='ls')
        video_panel(im, 600, 160, 720, frames[t], color)
        step_line(im, 600, 715, 720, t, dist, label)
        im.paste(curve_plot(curve, stops, x, active), (60, 760))
        im.paste(distance_plot(dist, t, ymax, label, color, 620, 250), (1240, 760))
        if t == len(frames) - 1 and active is not None:
            result(im, (1320, 144), succ[-1])
        return im

    video = Video(out_path)
    previous = None
    for stop, clip in zip(stops, clips):
        if previous and previous[0]['episode'] != stop['episode']:
            old_stop, old_clip = previous
            for x in np.linspace(old_stop['episode'], stop['episode'], ADVANCE):
                video.add(stop_frame(old_stop, old_clip, len(old_clip[0]) - 1, x))
        previous = stop, clip
        for t in range(len(clip[0])):
            im = stop_frame(stop, clip, t, stop['episode'], stop)
            video.add(im, hold)
        video.add(im, PAUSE)

    if len(stops) > 1:
        panels = [
            (stops[i]['display_label'], f'episode {stops[i]["episode"]}', COLORS.get(stops[i]['role'], BLUE), *clips[i])
            for i in (0, -1)
        ]
        for t in range(min(len(p[3]) for p in panels)):
            im = side_by_side((title, subtitle, '', FOOTER), panels, t, ymax, label)
            video.add(im, hold)
        video.add(im, COMPARE_PAUSE)
    video.close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('manifest')
    p.add_argument('out')
    p.add_argument('--max-seconds', type=float, default=120.0)
    p.add_argument('--hold', type=int, default=HOLD, help='video frames per simulator step')
    a = p.parse_args(argv)
    compose(a.manifest, a.out, a.max_seconds, a.hold)


if __name__ == '__main__':
    main()
