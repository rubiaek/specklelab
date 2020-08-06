import matplotlib.axes
import numpy as np
from matplotlib import pyplot as plt


class InputSource(object):
    def get_value(self, xs, ys):
        pass


class SLMDevice(object):
    def get_phase(self, xs, ys) -> np.ndarray:
        pass


class Camera(object):
    def show(self, xs, ys, E):
        pass


class CircularLightSource(InputSource):
    CENTER_X = 0.5
    CENTER_Y = 0.5
    RADIUS = 0.05

    def get_value(self, xs, ys):
        is_inside = (xs - self.CENTER_X) ** 2 + (ys - self.CENTER_Y) ** 2 < self.RADIUS ** 2
        return is_inside.astype(int)


class GaussianLightSource(InputSource):
    CENTER_X = 0.5
    CENTER_Y = 0.5
    SIGMA = 0.00001

    def get_value(self, xs, ys):
        rs = np.sqrt((xs - self.CENTER_X) ** 2 + (ys - self.CENTER_Y) ** 2)
        return np.exp(-rs ** 2 / (2 * self.SIGMA))


class MirrorSLMDevice(SLMDevice):
    def get_phase(self, xs, ys):
        return xs * 2 * np.pi * 300


class EmptySLMDevice(SLMDevice):
    def get_phase(self, xs, ys):
        return 0


class FourierCamera(Camera):
    def __init__(self, borders, ax: matplotlib.axes.Axes):
        self.borders = borders
        self.ax = ax

    def show(self, xs, ys, Es):
        print(type(Es[0][0]))
        # self.ax.imshow(np.abs(Es) ** 2, extent=[self.borders[0], self.borders[2], self.borders[1], self.borders[3]])

        fa = np.fft.fft2(Es)
        fa = np.fft.fftshift(fa)
        self.ax.imshow(np.abs(fa) ** 2)

        self.ax.set_title('after SLM')


class Simulator(object):
    def __init__(self, borders, dx, dy, input_src: InputSource, slm_device: SLMDevice, camera_device: Camera):
        x_range = np.arange(borders[0], borders[2], dx)
        y_range = np.arange(borders[1], borders[3], dy)
        self.xs, self.ys = np.meshgrid(x_range, y_range)
        self.borders = borders

        self.input = input_src.get_value(self.xs, self.ys)
        self.slm_device = slm_device
        self.camera_device = camera_device

    def plot_input(self, ax: matplotlib.axes.Axes):
        ax.imshow(self.input, extent=[self.borders[0], self.borders[2], self.borders[1], self.borders[3]])
        ax.set_title('input')

    def simulate(self):
        phases = self.slm_device.get_phase(self.xs, self.ys)
        Es = self.input * np.exp(1j * phases)
        self.camera_device.show(self.xs, self.ys, Es)


def main():
    fig, axes = plt.subplots(1, 2)

    borders = (0, 0, 1, 1)
    dx = dy = 0.001

    # light_source = CircularLightSource()
    light_source = GaussianLightSource()
    slm_device = MirrorSLMDevice()
    # slm_device = EmptySLMDevice()
    camera = FourierCamera(borders, axes[1])

    simulator = Simulator(borders, dx, dy, light_source, slm_device, camera)
    simulator.plot_input(axes[0])
    simulator.simulate()

    plt.show()


if __name__ == '__main__':
    main()
