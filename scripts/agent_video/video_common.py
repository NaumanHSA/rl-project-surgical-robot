import functools
import os
import shutil
import subprocess

import numpy as np
import matplotlib
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1920, 1080, 30
DPI = 150
GREY, ORANGE, BLUE = '#888888', '#e8743b', '#2f72c9'
MUTED = '#666666'
matplotlib.rcParams.update({
                            'font.size': 8, 'axes.edgecolor': '#cccccc', 'axes.labelcolor': MUTED, 'xtick.color': MUTED,
                            'ytick.color': MUTED, 'xtick.major.size': 0, 'ytick.major.size': 0, 'grid.color': '#e6e6e6',
                            })


@functools.lru_cache
def font(size, bold=False):
    weight = 'bold' if bold else 'normal'
    return ImageFont.truetype(font_manager.findfont(font_manager.FontProperties(weight=weight)), size)


def text(im, xy, value, size=25, color='#111111', bold=False, anchor='la'):
    ImageDraw.Draw(im).text(xy, value, font=font(size, bold), fill=color, anchor=anchor)


def new_frame(title, subtitle='', corner='', footer=''):
    """A white frame: bold title top left, grey subtitle beside it, optional corner and footer text."""
    im = Image.new('RGB', (W, H), 'white')
    text(im, (60, 68), title, 40, bold=True, anchor='ls')
    text(im, (90 + font(40, True).getlength(title), 68), subtitle, 29, MUTED, anchor='ls')
    text(im, (W - 60, 68), corner, 29, MUTED, anchor='rs')
    text(im, (W // 2, H - 32), footer, 22, MUTED, anchor='ms')
    return im


def figure(width, height):
    """An empty Matplotlib figure of the given size in pixels, with one set of axes."""
    fig = Figure(figsize=(width / DPI, height / DPI), dpi=DPI, layout='constrained')
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.set_axisbelow(True)
    return fig, ax


def to_image(fig):
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert('RGB')


def distance_plot(dist, t, ymax, label, color, width, height):
    fig, ax = figure(width, height)
    ax.axhspan(0, 5, color='green', alpha=0.12, lw=0, label='within 5 mm')  # success threshold
    ax.fill_between(range(t + 1), dist[: t + 1], color=color, alpha=0.15, lw=0)
    ax.plot(range(t + 1), dist[: t + 1], color=color, lw=2)
    ax.plot(t, dist[t], 'o', color=color, ms=5, clip_on=False)
    ax.set(xlim=(0, len(dist) - 1), ylim=(-0.05 * ymax, 1.12 * ymax), xticks=[0, len(dist) - 1], yticks=[0, ymax // 2, ymax])
    ax.set_xlabel('step', labelpad=-8)
    ax.set_title(f'{label} (mm)', loc='left', color=MUTED, fontsize=8)
    ax.grid(axis='y')
    ax.legend(loc='lower right', bbox_to_anchor=(1, 1), frameon=False, borderaxespad=0.2)
    return to_image(fig)


def video_panel(im, x, y, width, frame, color):
    height = width * 3 // 4
    im.paste(Image.fromarray(frame).resize((width, height), Image.LANCZOS), (x, y))
    draw = ImageDraw.Draw(im)
    draw.rectangle([x, y, x + width - 1, y + height - 1], outline='#cccccc')
    draw.rectangle([x, y, x + width - 1, y + 6], fill=color)
    return height


def step_line(im, x, y, width, t, dist, label):
    text(im, (x, y), f'step {t} / {len(dist) - 1}')
    text(im, (x + width, y), f'{label}: {dist[t]:.0f} mm', anchor='ra')


def result(im, xy, success):
    text(im, xy, 'Success' if success else 'Fail', 31, 'green' if success else 'red', bold=True, anchor='rs')


def side_by_side(heading, panels, t, ymax, label):
    im = new_frame(*heading)
    width, gap = (576, 46) if len(panels) == 3 else (800, 80)
    left = (W - len(panels) * width - (len(panels) - 1) * gap) // 2
    for i, (name, note, color, frames, dist, succ) in enumerate(panels):
        x = left + i * (width + gap)
        text(im, (x, 144), name, 31, bold=True, anchor='ls')
        text(im, (x, 176), note, 23, MUTED, anchor='ls')
        height = video_panel(im, x, 190, width, frames[t], color)
        y = 205 + height
        step_line(im, x, y, width, t, dist, label)
        im.paste(distance_plot(dist, t, ymax, label, color, width, min(290, 1020 - y - 40)), (x, y + 40))
        if t == len(frames) - 1:
            result(im, (x + width, 144), succ[-1])
    return im


class Video:
    """Pipes frames to ffmpeg."""

    def __init__(self, path):
        exe = shutil.which('ffmpeg')
        if not exe:
            import imageio_ffmpeg

            exe = imageio_ffmpeg.get_ffmpeg_exe()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        cmd = [exe, '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS),
               '-i', '-', '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', path]
        self.path, self.count = path, 0
        self.ffmpeg = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def add(self, im, n=1):
        """Show a frame for n video frames."""
        data = im.tobytes()
        for _ in range(n):
            self.ffmpeg.stdin.write(data)
        self.count += n

    def close(self):
        self.ffmpeg.stdin.close()
        if self.ffmpeg.wait() != 0:
            raise RuntimeError('ffmpeg failed')
        print(f'wrote {self.path} ({self.count / FPS:.1f}s)')