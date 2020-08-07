"""
This is a simulation that shows that classical light propagating in free space
behaves like a quantum random walker on a periodic lattice potential

For further reading, see
 Toni Eichelkraut, Christian Vetter, Armando Perez-Leija, Hector Moya-Cessa, Demetrios N. Christodoulides,
 and Alexander Szameit, "Coherent random walks in free space," Optica 1, 268-271 (2014)
"""
import scipy.special
from matplotlib import pyplot as plt

from cameras import *
from lightpropagator import LightPropagator
from lightsources import BoxLightSource
from opticaldevices import LightSource, OpticalDevice
from opticalsimulator import Simulator
from slmdevices import *


class InitialLight(LightSource):
    def __init__(self, alpha: float):
        self.alpha = alpha

    def get_intensity(self, xs, ys) -> np.ndarray:
        return scipy.special.jv(0, xs)


class ZScanner(OpticalDevice):
    def __init__(self, z_distance, z_pixels, ax: matplotlib.axes.Axes):
        self.zs = np.linspace(0, z_distance, z_pixels)
        self.ax = ax

        self.ax.set_title('propagation of light in free space')
        self.ax.set_xlabel('x')
        self.ax.set_ylabel('z (direction of propagation')

    def apply(self, field: Field):
        y_pixels, x_pixels = field.Es.shape
        y_row = int(y_pixels / 2)  # Taking the middle row as representative
        picture = np.zeros((len(self.zs), x_pixels), 'complex128')
        picture[0, :] = field.Es[y_row, :]
        for i in range(1, len(self.zs)):
            dz = self.zs[i] - self.zs[i - 1]
            light_propagator = LightPropagator(dz)
            light_propagator.apply(field)
            picture[i, :] = field.Es[y_row, :]
        xs = field.Xs[0, :]
        self.ax.pcolormesh(xs, self.zs, abs(picture) ** 2)


def main():
    fig, axes = plt.subplots(1, 2)

    borders = Borders(-100, -0.5, 100, 0.5)
    x_pixels = 1000
    y_pixels = 5

    light_source = InitialLight(alpha=1.0)
    # light_source = BoxLightSource(1, 1000)
    input_camera = BasicCamera('input', axes[0])
    z_scanner = ZScanner(600, 1000, axes[1])

    simulator = Simulator(borders, x_pixels, y_pixels, light_source)
    simulator.add_device(input_camera)
    simulator.add_device(z_scanner)
    simulator.simulate()

    plt.show()


if __name__ == '__main__':
    main()
