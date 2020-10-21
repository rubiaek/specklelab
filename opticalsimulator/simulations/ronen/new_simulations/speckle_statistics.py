import numpy as np
import matplotlib.pyplot as plt
import cv2

from opticalsimulator.simulations.ronen.misc_utils import my_mesh
from opticalsimulator.simulations.ronen.new_simulations.propagate import prop_angular_spectrum_paraxial, \
    prop_angular_spectrum, prop_farfield_fft, prop_phase_mask, prop_lense_mask
from opticalsimulator.simulations.ronen.new_simulations.diffuser_generator import get_mask_diffuser_macro
from simulations.ronen.new_simulations.field import Field


def show_phase_mask(mask):
    fig, ax = plt.subplots()
    im = ax.imshow(mask, cmap='gray')
    fig.colorbar(im, ax=ax)
    fig.show()


def main():
    # From culimator
    sigma_0 = 10e-3
    x, y = Field.gen_x_y(Nx=512, Ny=512, Dx=sigma_0*20, Dy=sigma_0*20)
    f = Field(x, y, wavelength=404e-9)
    f.set_gausian(sigma_0)

    f.show_power('before')
    print(f'before: {f.total_power()}')

    # Propagation
    A = get_mask_diffuser_macro(f.Nx, 20, f.Ny, 20)
    f2 = prop_phase_mask(f, A)

    f3 = prop_farfield_fft(f2, 0.020)
    f3.show_power('farfield')
    print(f'farfield: {f3.total_power()}')
    # show_phase_mask(A)

    plt.show()


if __name__ == "__main__":
    main()
