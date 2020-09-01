"""
This module encode a general (complex) function onto a phase-only SLM-Device.
The method used is described here:

J. Davis, D. Cottrell, J. Campos, M. Yzuel, and I. Moreno, "Encoding amplitude information onto phase-only filters,"
 Appl. Opt.  38, 5004-5013 (1999).
 https://www.osapublishing.org/ao/abstract.cfm?uri=ao-38-23-5004
"""

import matplotlib.axes
import numpy as np
from matplotlib import pyplot as plt

from opticalsimulator import SLMMask


def encode_function_on_slm(slm_device: SLMMask, func, d=0.0, grating_angle=0.0, should_plot=False):
    physical_xs = slm_device.active_borders.min_x + slm_device.x_pixel_indexes * slm_device.pixel_size_x
    physical_ys = slm_device.active_borders.min_y + slm_device.y_pixel_indexes * slm_device.pixel_size_y
    values = func(physical_xs, physical_ys)
    fft_values = np.fft.fftshift(np.fft.fft2(np.fft.fftshift(values)))

    M = np.abs(fft_values)
    phi = np.angle(fft_values)

    # Adding linear phase to select diffraction order
    if d:
        phi += 2 * np.pi / d * (physical_xs * np.cos(grating_angle) + physical_ys * np.sin(grating_angle))

    phi = np.mod(phi, 2 * np.pi)

    """
    # Make phases that are almost 2*pi->0, for plotting convenient
    # (but this can also be useful with the real SLM to avoid jumps in the phases)
    eps = 1e-6
    phi[phi > (2 * np.pi - eps)] = 0
    """

    # Normalize M
    M /= M.max()

    phases = M * phi
    # phases /= phases.max() * 2 * np.pi
    # phases = np.mod(phases, 2 * np.pi)

    # Is this what they mean in phase depth???
    eps = 1e-6
    phases = np.mod(phases, 2 * np.pi * M + eps)

    if should_plot:
        fig, axes = plt.subplots(1, 3)
        func_axes = axes[0]
        M_axes = axes[1]
        phi_axes = axes[2]
        assert isinstance(func_axes, matplotlib.axes.Axes)
        assert isinstance(M_axes, matplotlib.axes.Axes)
        assert isinstance(phi_axes, matplotlib.axes.Axes)
        func_axes.set_title('function to encode')
        func_axes.pcolormesh(values)
        M_axes.set_title('M')
        M_axes.pcolormesh(M, vmin=0)
        phi_axes.set_title('phi')
        phi_axes.pcolormesh(phi, vmin=0, vmax=2 * np.pi)

    slm_device.update_phase(phases)
