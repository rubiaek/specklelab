import matplotlib.axes

from cameras import BasicCamera
from lens import FourierLens
from lightsources import GaussianLightSource
from opticaldevices import SLMDevice, Borders
from opticalsimulator import Simulator


class SLMSimulator(object):
    def __init__(self, slm_device: SLMDevice, ax: matplotlib.axes.Axes):
        borders = Borders(-1, -1, 1, 1)
        x_pixels = 1000
        y_pixels = 1000

        light_source = GaussianLightSource(sigma=0.6)
        fourier_lens = FourierLens()
        output_camera = BasicCamera('output', ax)

        simulator = Simulator(borders, x_pixels, y_pixels, light_source)
        simulator.add_device(slm_device)
        simulator.add_device(fourier_lens)
        simulator.add_device(output_camera)

        self.simulator = simulator

    def simulate(self):
        self.simulator.simulate()
