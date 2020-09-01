import itertools

import numpy as np
import scipy.ndimage
import scipy.special
from matplotlib import pyplot as plt

from opticalsimulator import RealSLMDevice, Borders
from simulations.alon.randomwalks.general_function_encoder import encode_function_on_slm


def put_phases_on_slm():
    # All length units are mm

    slm_device = RealSLMDevice(config_num=2)

    slm_device.pixel_size_x = 12.5e-3  # Based on the spec
    slm_device.pixel_size_y = 12.5e-3  # Based on the spec
    slm_width = slm_device.pixels_x * slm_device.pixel_size_x
    slm_height = slm_device.pixels_y * slm_device.pixel_size_y
    slm_device.active_borders = Borders(-slm_width / 2, -slm_height / 2, slm_width / 2, slm_height / 2)
    print(slm_device.active_borders)

    # alpha = 125  # As in the article
    alpha = 50

    sigma = 0.13  # As in the article
    # d = 64e-3  # As in the article
    d = 100e-3  # As in the article
    # d = 0  # As in the article

    # Assuming the beam falls on
    # SLM2 beam:
    # rows 270 <--> 570
    # cols 520 <--> 720

    beam_center_x = (270 + 570) / 2
    beam_center_y = (520 + 720) / 2

    # For testing
    # beam_center_x = 1100
    # beam_center_y = 0

    print(f'beam center: ({beam_center_x}, {beam_center_y}) in pixels')

    # Make in mm units
    # beam_center_x *= slm_device.pixel_size_x
    # beam_center_y *= slm_device.pixel_size_y

    x_bessel_func = lambda xs, ys: scipy.special.jv(0, alpha * xs) * np.exp(
        -(xs ** 2 + ys ** 2) / (2 * sigma ** 2))

    for angle in itertools.cycle(np.linspace(0, 2*np.pi, 12)):
        encode_function_on_slm(slm_device, x_bessel_func, d, grating_angle=angle)

        # Shift the phases to beam center
        shift_x = int(beam_center_x - (slm_device.pixels_x / 2))
        shift_y = int(beam_center_y - (slm_device.pixels_y / 2))

        scipy.ndimage.shift(slm_device.phase_grid, (shift_y, shift_x), slm_device.phase_grid)
        slm_device.update()
        print(f'angle={angle}')
        import time;time.sleep(0.2)

    fig, ax = plt.subplots()
    ax.imshow(slm_device.phase_grid, vmin=0, vmax=2 * np.pi)


def main():
    put_phases_on_slm()

    plt.show()


if __name__ == '__main__':
    main()
