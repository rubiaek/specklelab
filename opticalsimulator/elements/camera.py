import matplotlib.axes
import matplotlib.pyplot as plt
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
        intensity = self.get_image(f)
        self.ax.clear()
        self.ax.pcolormesh(f.Xs, f.Ys, intensity, shading='nearest')
        self.ax.set_title(self.name)
        self.ax.figure.show()
        self.ax.figure.canvas.flush_events()

    def get_image(self, f: FieldGrid):
        intensity = np.abs(f.Es) ** 2
        return intensity
