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

should_plot = False


def get_phases_for_slm(slm_device: SLMMask, func, d=0.0, grating_angle=0.0, beam_center_x=0, beam_center_y=0,
                       center_on_1st_diffraction=False) -> np.ndarray:
    slm_center_x = slm_device.active_borders.center_x
    slm_center_y = slm_device.active_borders.center_y

    physical_xs = slm_device.active_borders.min_x + slm_device.x_pixel_indexes * slm_device.pixel_size_x
    physical_ys = slm_device.active_borders.min_y + slm_device.y_pixel_indexes * slm_device.pixel_size_y
    values: np.ndarray = func(physical_xs, physical_ys)
    values = values.astype('complex128')

    # Add shift in the Fourier, by adding modulation
    # This describes what is the difference in frequencies between adjacent pixels,
    #  based on fftfreq
    freq_unit_x = 1 / (slm_device.pixels_x * slm_device.pixel_size_x)
    freq_unit_y = 1 / (slm_device.pixels_y * slm_device.pixel_size_y)

    shift_x = (beam_center_x - slm_center_x) / slm_device.pixel_size_x * freq_unit_x
    shift_y = (beam_center_y - slm_center_y) / slm_device.pixel_size_x * freq_unit_y
    print(f'shift: {shift_x}, {shift_y}')
    values *= np.exp(1j * 2 * np.pi * (shift_x * physical_xs + shift_y * physical_ys))
    fft_values = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(values)))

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
    eps = 1e-9
    phases = np.mod(phases, 2 * np.pi * M + eps)

    if center_on_1st_diffraction:
        phases -= 2 * np.pi / d * (physical_xs * np.cos(grating_angle) + physical_ys * np.sin(grating_angle))
        phases = np.mod(phases, 2 * np.pi)

    if should_plot:
        fig, axes = plt.subplots(1, 3)
        func_axes = axes[0]
        M_axes = axes[1]
        phi_axes = axes[2]
        assert isinstance(func_axes, matplotlib.axes.Axes)
        assert isinstance(M_axes, matplotlib.axes.Axes)
        assert isinstance(phi_axes, matplotlib.axes.Axes)
        func_axes.set_title('function to encode')
        func_axes.pcolormesh(np.abs(values))
        M_axes.set_title('M')
        M_axes.pcolormesh(M, vmin=0)
        phi_axes.set_title('phi')
        phi_axes.pcolormesh(phi, vmin=0, vmax=2 * np.pi)

    return phases


def encode_function_on_slm(slm_device: SLMMask, func, d=0.0, grating_angle=0.0, beam_center_x=0, beam_center_y=0,
                           center_on_1st_diffraction=False):
    phases = get_phases_for_slm(slm_device, func, d, grating_angle, beam_center_x, beam_center_y,
                                center_on_1st_diffraction)
    slm_device.update_phase(phases)
