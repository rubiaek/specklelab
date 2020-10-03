import cv2
import matplotlib.axes
import matplotlib.figure
import numpy as np
from matplotlib import pyplot as plt

from opticalsimulator.simulations.alon.slm.basedevice import BaseSLMDevice


class SLMController(object):
    def __init__(self, device: BaseSLMDevice):
        self.device = device

    def normal(self):
        self.device.phase_grid.fill(0)
        self.device.update()

    def put_angular_spectrum_method(self, distance, wavelength, f):
        """
        light_k = 2 * np.pi / wavelength

        # freq_x = np.fft.fftfreq(self.device.pixels_x, d=self.device.pixel_size_x)
        # freq_y = np.fft.fftfreq(self.device.pixels_y, d=self.device.pixel_size_y)

        # freq_x = np.fft.fftshift(freq_x)
        # freq_y = np.fft.fftshift(freq_y)

        # freq_xs, freq_ys = np.meshgrid(freq_x, freq_y)
        freq_xs = self.device.x_pixel_indexes * self.device.pixel_size_x - self.device.width / 2
        freq_ys = self.device.y_pixel_indexes * self.device.pixel_size_y - self.device.height / 2

        xs = freq_xs * 2 * np.pi
        ys = freq_ys * 2 * np.pi

        k_x = xs / f * light_k
        k_y = ys / f * light_k
        """

        freq_x = np.fft.fftfreq(self.device.pixels_x, d=self.device.pixel_size_x)
        freq_y = np.fft.fftfreq(self.device.pixels_y, d=self.device.pixel_size_y)

        freq_x = np.fft.fftshift(freq_x)
        freq_y = np.fft.fftshift(freq_y)

        freq_Xs, freq_Ys = np.meshgrid(freq_x, freq_y)

        light_k = 2 * np.pi / wavelength
        k_x = freq_Xs * 2 * np.pi
        k_y = freq_Ys * 2 * np.pi
        k_z_sqr = light_k ** 2 - (k_x ** 2 + k_y ** 2)
        # Remove all the negative component, as they represent evanescent waves,
        # See Fourier Optics page 58
        np.maximum(k_z_sqr, 0, out=k_z_sqr)
        k_z = np.sqrt(k_z_sqr)

        self.device.phase_grid = distance * k_z
        self.device.update()

    def plot_phase_mask(self, allow_wavelength_overflow=False):
        fig, ax = plt.subplots()
        assert isinstance(fig, matplotlib.figure.Figure)
        assert isinstance(ax, matplotlib.axes.Axes)

        if not allow_wavelength_overflow:
            phases = np.mod(self.device.phase_grid, 2 * np.pi)
            im = ax.imshow(phases, vmin=0, vmax=2 * np.pi)
            cbar = fig.colorbar(im, ax=ax, ticks=[0, np.pi / 2, np.pi, 3 / 2 * np.pi, 2 * np.pi])
            cbar.ax.set_yticklabels(['0',
                                     r'$ \frac{1}{2} \pi $',
                                     r'$ \pi $',
                                     r'$ \frac{3}{2} \pi $',
                                     r'$ 2 \pi $'])
        else:
            im = ax.imshow(self.device.phase_grid)
            fig.colorbar(im, ax=ax)
        return fig, ax

    def save_phase_mask(self, path):
        save_phase_mask(path, self.device.phase_grid)

    def load_phase_mask(self, path):
        phase_grid = load_phase_mask(path)
        self.device.phase_grid = phase_grid
        self.device.update()
        return phase_grid

    def resize_and_put(self, mask, interpolation=cv2.INTER_AREA):
        cv2.resize(mask, (self.device.pixels_x, self.device.pixels_y),
                   dst=self.device.phase_grid, interpolation=interpolation)
        self.device.update()


def save_phase_mask(path, mask):
    np.savez(path, phase_grid=mask)


def load_phase_mask(path):
    return np.load(path)['phase_grid']
