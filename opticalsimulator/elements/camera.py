import matplotlib.axes
import numpy as np

from opticalsimulator.elements.general import FieldGrid, Borders, OpticalDevice


class Camera(OpticalDevice):
    def apply(self, f: FieldGrid):
        self.show(f)

    def show(self, f: FieldGrid):
        raise NotImplementedError()


class BasicCamera(Camera):
    def __init__(self, name, ax: matplotlib.axes.Axes):
        self.name = name
        self.ax = ax

    def show(self, f: FieldGrid):
        intensity = np.abs(f.Es) ** 2
        self.ax.pcolormesh(f.Xs, f.Ys, intensity, shading='nearest')
        self.ax.set_title(self.name)
        self.ax.figure.show()
