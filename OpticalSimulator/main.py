from matplotlib import pyplot as plt

from cameras import *
from lens import *
from lightpropagator import LightPropagator, FrenselPropagator
from lightsources import *
from opticalsimulator import Simulator
from slmdevices import *
from slmsimulators import SLMSimulator


def main():
    # light_propagation_test()
    single_slit_test()
    # circular_slit_test()


def single_slit_test():
    fig, axes = plt.subplots(1, 2)

    slit_borders = Borders(-1, -1, 1, 1)
    x_pixels = 200
    y_pixels = 2

    output_borders = Borders(-10e7, -1, 10e7, 1)

    # The light source is the whole field
    light_source = BoxLightSource(10, 10)
    input_camera = BasicCamera('input', axes[0])
    propagator = FrenselPropagator(output_borders, x_pixels, y_pixels, 1e7)
    output_camera = BasicCamera('output', axes[1])

    simulator = Simulator(slit_borders, x_pixels, y_pixels, light_source)
    simulator.add_device(input_camera)
    simulator.add_device(propagator)
    simulator.add_device(output_camera)
    simulator.simulate()

    plt.show()


def circular_slit_test():
    fig, axes = plt.subplots(1, 2)

    slit_borders = Borders(-2, -2, 2, 2)
    x_pixels = 150
    y_pixels = 150

    output_borders = Borders(-2e7, -2e7, 2e7, 2e7)

    # The light source is the whole field
    light_source = CircularLightSource(radius=1)
    input_camera = BasicCamera('input', axes[0])
    propagator = FrenselPropagator(output_borders, x_pixels, y_pixels, 1e7)
    output_camera = BasicCamera('output', axes[1])

    simulator = Simulator(slit_borders, x_pixels, y_pixels, light_source)
    simulator.add_device(input_camera)
    simulator.add_device(propagator)
    simulator.add_device(output_camera)
    simulator.simulate()

    plt.show()


def single_slit_test2():
    fig, axes = plt.subplots(1, 2)

    borders = Borders(-5e5, -1, 5e5, 1)
    x_pixels = int(10e5)
    y_pixels = 2

    light_source = BoxLightSource(2, 10)
    input_camera = BasicCamera('input', axes[0])
    propagator = LightPropagator(5e5)
    output_camera = BasicCamera('output', axes[1])

    simulator = Simulator(borders, x_pixels, y_pixels, light_source)
    simulator.add_device(input_camera)
    simulator.add_device(propagator)
    simulator.add_device(output_camera)
    simulator.simulate()

    plt.show()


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
