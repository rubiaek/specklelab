import matplotlib.axes
import numpy as np

from opticaldevices import Camera, Field, Borders


class BasicCamera(Camera):
    def __init__(self, name, ax: matplotlib.axes.Axes):
        self.name = name
        self.ax = ax

    def show(self, f: Field):
        intensity = np.abs(f.Es) ** 2
        self.ax.pcolormesh(f.Xs, f.Ys, intensity, shading='nearest')
        self.ax.set_title(self.name)
