"""Common native-resolution scene for player, stills and video."""
from functools import cache
import numpy as np
from PIL import Image, ImageDraw
from signals import HERE

SIZE = (960, 540)


@cache
def artwork():
    with Image.open(HERE / 'background.jpg') as bg, Image.open(HERE / 'Avatar.png') as avatar:
        return (bg.convert('RGB').resize(SIZE),
                avatar.convert('RGBA').resize((180, 120), Image.Resampling.LANCZOS))


class Scene:
    def __init__(self, trial, screen=60, window=4.5):
        if not (0 < screen < np.inf and 0 < window < np.inf):
            raise ValueError('Screen and window must be positive and finite')
        self.t, self.force, self.u, self.target, mvc, _ = trial
        self.scale = 100 / (mvc * screen)
        self.window = window
        self.bg, self.avatar = artwork()

    def height(self, value):
        return round((SIZE[1] - 1) * (1 - value * self.scale))

    def frame(self, time):
        im = self.bg.copy()
        x = 140 + (self.u - time) * SIZE[0] / self.window
        i = max(0, np.searchsorted(x, -8) - 1)
        j = np.searchsorted(x, SIZE[0] + 8) + 1
        points = [(round(a), self.height(b)) for a, b in zip(x[i:j], self.target[i:j])]
        if len(points) > 1:
            ImageDraw.Draw(im).line(points, fill='#FF4FA3', width=15, joint='curve')
        pos = self.height(np.interp(time, self.t, self.force))
        # White marker at (167,130) in the original artwork.
        im.paste(self.avatar, (140 - 85, pos - 66), self.avatar)
        return im
