from matplotlib import pyplot as plt

from cameras import *
from lens import *
from lightpropagator import LightPropagator
from lightsources import *
from opticalsimulator import Simulator
from slmdevices import *
from slmsimulators import SLMSimulator


def main():
    light_propagation_test()


def mirror_slm_test():
    fig, ax = plt.subplots()
    slm_device = MirrorSLMDevice(500, np.pi)
    SLMSimulator(slm_device, ax).simulate()

    plt.show()


def light_propagation_test():
    fig, axes = plt.subplots(1, 2)

    borders = Borders(-1000, -1000, 1000, 1000)
    x_pixels = 1000
    y_pixels = 1000

    light_source = CircularLightSource(radius=20)
    # light_source = GaussianLightSource(sigma=20)
    input_camera = BasicCamera('input', axes[0])
    propagator = LightPropagator(5000)
    output_camera = BasicCamera('output', axes[1])

    simulator = Simulator(borders, x_pixels, y_pixels, light_source)
    simulator.add_device(input_camera)
    simulator.add_device(propagator)
    simulator.add_device(output_camera)
    simulator.simulate()

    plt.show()


def basic_slm_test():
    fig, axes = plt.subplots(1, 2)

    borders = Borders(-1, -1, 1, 1)
    x_pixels = 1000
    y_pixels = 1000

    # light_source = CircularLightSource()
    light_source = GaussianLightSource(sigma=0.1)
    input_camera = BasicCamera('input', axes[0])
    slm_device = MirrorSLMDevice()
    # slm_device = EmptySLMDevice()
    fourier_lens = FourierLens()
    output_camera = BasicCamera('output', axes[1])

    simulator = Simulator(borders, x_pixels, y_pixels, light_source)
    simulator.add_device(input_camera)
    simulator.add_device(slm_device)
    simulator.add_device(fourier_lens)
    simulator.add_device(output_camera)
    simulator.simulate()

    plt.show()


if __name__ == '__main__':
    main()
