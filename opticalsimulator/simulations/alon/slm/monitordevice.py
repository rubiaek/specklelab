import warnings

import matplotlib as mpl
import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np

from opticalsimulator.simulations.alon.slm.basedevice import BaseSLMDevice
from opticalsimulator.simulations.alon.slm.lcosphasemask import LCoSPhaseMask


class MonitorSLMDevice(BaseSLMDevice):
    """
    This device assumes that the SLM device is connected as another monitor to the computer.
    Here we use matplotlib to show the phase mask on that monitor
    """

    def __init__(self, pixels_x, pixels_y, pixel_size_x, pixel_size_y, alpha,
                 monitor_position_x, monitor_position_y, fig_name,
                 correction_pattern=None,
                 allow_wavelength_overflow=False):
        super().__init__(pixels_x, pixels_y, pixel_size_x, pixel_size_y)
        self.allow_wavelength_overflow = allow_wavelength_overflow
        self.alpha = alpha

        if correction_pattern is None:
            self.correction = np.zeros(self.phase_grid.shape)
        else:
            self.correction = correction_pattern

        self.fig: matplotlib.figure.Figure = plt.figure(f'{fig_name}-Figure', frameon=False)
        self.axes = self.fig.add_axes([0., 0., 1., 1., ])

        if mpl.get_backend() != 'TkAgg':
            warnings.warn("You are not using 'TkAgg' as the backend of matplotlib. "
                          "Therefore, slm device figure will not be as needed")
        else:
            self.fig.canvas.toolbar.pack_forget()

        self.axes.set_axis_off()
        self.image = self.axes.imshow(self.phase_grid, cmap='gray', vmin=0, vmax=255)
        self.fig.canvas.draw()
        self.fig.show()

        # Move the figure to the desired monitor
        # Note: It seems that it must be AFTER calling fig.show() otherwise, it is ignored
        # This bug only happened when using TeamViewer (for some reason...)
        # Geometry for example: '1272x1024+1913+-30'
        self._monitor_geometry = f'{pixels_x}x{pixels_y}+{monitor_position_x}+{monitor_position_y}'
        self.restore_position()

        self.background = self.fig.canvas.copy_from_bbox(self.axes.bbox)

    def update(self):
        phase = self._calc_phase()

        # restore background
        self.fig.canvas.restore_region(self.background)
        self.image.set_data(phase)

        # redraw just the points
        self.axes.draw_artist(self.image)

        # fill in the axes rectangle
        self.fig.canvas.blit(self.axes.bbox)

        plt.pause(0.001)

    def _calc_phase(self):
        # Calculating image to send to the SLM (see data sheet for an example)
        phase = self.phase_grid * 255 / (2 * np.pi) + self.correction
        if not self.allow_wavelength_overflow:
            # This is the suggested behavior, where all pixels are in range 0-alpha
            np.mod(phase, 256, out=phase)
            phase = phase * self.alpha / 255
        else:
            phase = phase * self.alpha / 255
            alphas_mod = np.floor(255 / self.alpha) * self.alpha
            np.mod(phase, alphas_mod, out=phase)
            # np.mod(phase, self.alpha, out=phase, where=phase >= 256)
        phase = np.uint8(phase)
        return phase

    def get_lcos_phase_mask(self) -> LCoSPhaseMask:
        self._calc_phase()
        return LCoSPhaseMask(self._calc_phase())

    def restore_position(self):
        if mpl.get_backend() == 'TkAgg':
            self.fig.canvas.manager.window.geometry(self._monitor_geometry)

    def close(self):
        plt.close(self.fig)
