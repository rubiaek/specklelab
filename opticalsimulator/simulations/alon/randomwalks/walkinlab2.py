import numpy as np
import scipy.special
from matplotlib import pyplot as plt

from opticalsimulator import Borders
from opticalsimulator.simulations.alon.randomwalks.general_function_encoder import Encoder
from opticalsimulator.simulations.alon.slm.labslm import get_slm_device
from opticalsimulator.simulations.alon.slm.simulationdevice import SimulationSLMDevice
from opticalsimulator.simulations.alon.slm.slmcontroller import SLMController

f = 300
wavelength = 400e-6
encoding_method = 0

slm1, grating1, inner_slm1 = None, None, None
slm2, grating2, inner_slm2 = None, None, None
controller1, inner_controller1 = None, None
controller2, inner_controller2 = None, None


def initialize():
    global slm1, grating1, inner_slm1, slm2, grating2, inner_slm2, \
        controller1, inner_controller1, controller2, inner_controller2
    slm1, grating1, inner_slm1 = get_slm_device(1)
    slm2, grating2, inner_slm2 = get_slm_device(2)
    controller1, inner_controller1 = SLMController(grating1), SLMController(inner_slm1)
    controller2, inner_controller2 = SLMController(grating2), SLMController(inner_slm2)

    plt.pause(0.5)
    slm1.restore_position()
    slm2.restore_position()


def put_bessel_on_slm(slm_device, alpha=20, sigma=0.3, d=130e-3, diffraction_angle=np.pi * 3 / 4, general_d=0,
                      global_phase=1.2):
    encoder = Encoder()
    # encoder.should_plot_debug = True
    # encoder.should_plot_phase_mask = True
    encoder.set_diffraction_grating(d, diffraction_angle)
    encoder.set_general_grating(-general_d, diffraction_angle)
    encoder.global_phase = global_phase

    def y_bessel_func(xs, ys): return scipy.special.jv(0, alpha * ys) * np.exp(
        -(xs ** 2 + ys ** 2) / (2 * sigma ** 2))

    encoder.encode_fourier(slm_device, y_bessel_func, encoding_method, f, wavelength)
    slm_device.update()


def put_propagation_pattern(slm_device, distance):
    controller = SLMController(slm_device)
    controller.put_angular_spectrum_method(distance, wavelength, f)


def plot_phase_masks():
    pixel_size_x, pixel_size_y = 12.5e-3, 12.5e-3
    pixels_x = 740 - 640
    pixels_y = 480 - 260
    borders = Borders(0, 0, pixels_x * pixel_size_x, pixels_y * pixel_size_y)
    slm = SimulationSLMDevice(borders, pixels_x, pixels_y)
    put_bessel_on_slm(slm)
    controller = SLMController(slm)
    fig, ax = controller.plot_phase_mask()
    ax.set_title('slm1 phase mask - Bessel Fourier')

    pixels_x = 440 - 340
    pixels_y = 550 - 330
    borders = Borders(0, 0, pixels_x * pixel_size_x, pixels_y * pixel_size_y)
    slm = SimulationSLMDevice(borders, pixels_x, pixels_y)
    put_propagation_pattern(slm, 30)
    controller = SLMController(slm)
    fig, ax = controller.plot_phase_mask()
    ax.set_title('slm2 phase mask - Angular Spectrum Propagation')


def propagate_bessel():
    initialize()
    slm2.allow_wavelength_overflow = False

    exposure_time = 400000  # In micro-sec, which is a lot...
    # From what I found, grating doesn't help...

    # Units in mm, as always
    max_distance = 300
    dz = 10

    # Put the bessel:
    encoding_method = 1
    put_bessel_on_slm(inner_slm1, sigma=0.4, alpha=30, d=80e-3, diffraction_angle=np.pi * 4 / 5, global_phase = 0)
    for z in np.arange(0, max_distance, dz):
        print(f'Propagating z={z}')
        put_propagation_pattern(inner_slm2, z)

        # TODO: Take picture, and save everything...
        plt.pause(1)


if __name__ == '__main__':
    plot_phase_masks()
    plt.show()
