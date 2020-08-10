"""
This module uses SLM to compensate light scattering and gain focus in small area

The algorithm used of the optimization is called Random  partitioning  algorithm,
and it is described here:
I. Vellekoop, "Feedback-based wavefront shaping," Opt. Express 23, 12189-12206 (2015).
"""
from matplotlib import pyplot as plt

from cameras import *
from lens import *
from lightsources import *
from opticalsimulator import Simulator
from slmdevices import *


class SpecklesOptimizer(object):
    pass


class SpeckleFixerSLMDevice(SLMDevice):
    def __init__(self, borders: Borders, speckle_size):
        self.borders = borders
        self.speckle_size = speckle_size
        x_speckles = int((self.borders.max_x - self.borders.min_x) / speckle_size) + 1
        y_speckles = int((self.borders.max_y - self.borders.min_y) / speckle_size) + 1
        self.phase_map = np.zeros((y_speckles, x_speckles))

    def get_phases(self, xs, ys):
        x_indexes = xs / self.speckle_size
        y_indexes = ys / self.speckle_size
        x_indexes: np.ndarray = x_indexes.astype('int')
        y_indexes: np.ndarray = y_indexes.astype('int')
        return self.phase_map[x_indexes, y_indexes]

    def set_phase_map(self, new_phase_map):
        self.phase_map = new_phase_map


class SpecklesCamera(Camera):

    def __init__(self, name, ax: matplotlib.axes.Axes, optimaizer:SpecklesOptimizer):
        self.name = name
        self.ax = ax

    def show(self, f: Field):
        intensity = np.abs(f.Es) ** 2
        self.ax.pcolormesh(f.Xs, f.Ys, intensity, shading='nearest')
        self.ax.set_title(self.name)


def focus_speckles():
    fig, axes = plt.subplots(1, 2)

    borders = Borders(-1, -1, 1, 1)
    x_pixels = 1000
    y_pixels = 1000

    # light_source = CircularLightSource()
    light_source = GaussianLightSource(sigma=0.05)
    input_camera = BasicCamera('input', axes[0])
    slm_device = SpeckleSLMDevice(borders, 0.005)
    fourier_lens = FourierLens()
    output_camera = BasicCamera('output', axes[1])

    simulator = Simulator(borders, x_pixels, y_pixels, light_source)
    simulator.add_device(input_camera)
    simulator.add_device(slm_device)
    simulator.add_device(fourier_lens)
    simulator.add_device(output_camera)
    simulator.simulate()

    plt.show()


def main():
    focus_speckles()


if __name__ == '__main__':
    main()
