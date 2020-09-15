"""
This time, using the Encoder class
"""
from opticalsimulator import Borders, SLMMask
from opticalsimulator.simulations.alon.randomwalks.general_function_encoder import Encoder
from matplotlib import pyplot as plt


def test_beam_center():
    slm_width = 15.9
    slm_height = 12.8

    slm_borders = Borders(-slm_width / 2, -slm_height / 2, slm_width / 2, slm_height / 2)
    # slm_x_pixels = 1200
    slm_x_pixels = 1272
    slm_y_pixels = 1024
    slm_device = SLMMask(slm_borders, slm_x_pixels, slm_y_pixels, dark_outside_borders=True)

    encoder = Encoder()
    encoder.set_beam_center(6, -4)

    encoder.should_plot = True

    encoder.encode(slm_device, lambda xs, ys: 1 / (1 + xs ** 2+ys**2), 1)

    plt.show()


if __name__ == '__main__':
    test_beam_center()
