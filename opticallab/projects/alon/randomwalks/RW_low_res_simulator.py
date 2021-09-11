"""
This module simulate the results from a scan with low resolution
In this scan, each scanned pixel is mapped to a single fiber in the waveguide equivalent for Bessel propagation
"""

import matplotlib.axes
import matplotlib.figure
import matplotlib.lines
import numpy as np
import scipy.special
from matplotlib import pyplot as plt

from opticallab.opticalsimulator.elements import ZScanner, OpticalSystem, get_borders_around_center
from opticallab.projects.alon.randomwalks import fitter, walkinlab3
from opticallab.projects.alon.randomwalks.utils import BesselInitialLight


class Simulator(object):
    def __init__(self, alpha, sigma, prop_distance, fiber_width, pixels_per_site=20, sites=5):
        self.alpha = alpha
        self.sigma = sigma
        self.sites = sites
        self.site_size = np.pi / alpha
        self.fiber_width = fiber_width
        self.pixels_per_site = pixels_per_site
        site_size = self.site_size

        print(f'site_size: {site_size}')

        width = site_size * sites * 6
        self.pixels = pixels_per_site * sites * 4
        self.pixel_size = width / self.pixels
        pixel_size = self.pixel_size

        self.xs = np.arange(-width / 2, width / 2, pixel_size)

        borders = get_borders_around_center(0, 0, width, 1)
        x_pixels = self.pixels
        y_pixels = 5

        # alpha = alpha * 2  # Due to 2X telescope
        # alpha = alpha / 2  # Since red light is twice as large as the blue
        wavelength = walkinlab3.wavelength * 2  # Due to SPDC
        self.wavelength = wavelength
        light_source = BesselInitialLight(alpha=alpha, sigma=sigma,
                                          wavelength=wavelength)

        fig, ax = plt.subplots()
        assert isinstance(fig, matplotlib.figure.Figure)
        fig.canvas.manager.set_window_title('Propagation fig')
        z_scanner = ZScanner(prop_distance, 1000, ax)
        self.zs = z_scanner.zs

        simulator = OpticalSystem(borders, x_pixels, y_pixels, light_source)
        simulator.add_device(z_scanner)
        simulator.simulate()

        self.theoretical_scan = z_scanner.get_image()

        fig.set_visible(False)
        self.prop_fig = fig

        # self.theoretical_scan *= 1.3  # Ugly patch to make things normalized, (when using window_size)

    def plot_propagation(self, ax: matplotlib.axes.Axes):
        extent = (self.xs[0], self.xs[-1] + self.pixel_size, 0, self.zs[-1])
        ax.imshow(self.theoretical_scan, origin='lower', extent=extent, aspect='auto')

    def show_propagation(self):
        self.prop_fig.set_visible(True)

    def show_z0(self):
        scan = self.theoretical_scan[0, :]
        bessel = scan

        xs = self.xs

        fig, ax = plt.subplots()
        assert isinstance(ax, matplotlib.axes.Axes)
        # photons = bessel * self.integration_time

        ax.set_title(f'z=0, Bessel')

        def func(x, A, offset, alpha, sigma, center): return A * (scipy.special.jv(0, alpha * (x - center)) * np.exp(
            -x ** 2 / (2 * sigma ** 2))) ** 2 + A * offset

        fit_params = fitter.FitParams(func, xs, bessel)
        # fit_params.bounds = ((5, 0.1, -0.5), (60, 2, 0.5))
        fit_params.bounds = ((0.8, 0, 40, 0, -0.5), (1.2, 1, 80, 3, 0.5))
        fit = fitter.FuncFit(fit_params)
        fit.print_results()

        fit.plot_data(ax)
        fit.plot_fit(ax, x_points=600)

        # add the sites expected location
        site_xs = np.arange(0, (self.sites + 1) * self.site_size, self.site_size)

        for x in site_xs:
            ax.plot([x, x], [0, 1], '--g')

        # Show windows
        window_size = self.fiber_width / self.site_size * self.pixels_per_site
        window_size = int(window_size)
        print(f'Window size: {window_size}')
        indexes = self._indexes_around_site(0, window_size)
        x = self.xs[indexes[0]]
        ax.plot([x, x], [0, 1], '-r')
        x = self.xs[indexes[-1]]
        ax.plot([x, x], [0, 1], '-r')

        indexes = self._indexes_around_site(1, window_size)
        x = self.xs[indexes[0]]
        ax.plot([x, x], [0, 1], '-r')
        x = self.xs[indexes[-1]]
        ax.plot([x, x], [0, 1], '-r')

    def plot_simulated_site(self, ax: matplotlib.axes.Axes, m, window_size) -> matplotlib.lines.Line2D:
        # x_index = self._x_to_index(m * self.site_size)
        pixels_intensities: np.ndarray = self.theoretical_scan[:, self._indexes_around_site(m, window_size)]
        site_intensity = pixels_intensities.sum(axis=1) / window_size

        lines = ax.plot(self.zs, site_intensity, label=f'Simulated site: {m}')
        return lines[0]

    def show_site(self, m, window_size=1):

        fig, ax = plt.subplots()
        assert isinstance(ax, matplotlib.axes.Axes)
        fig.canvas.set_window_title(f'Site m={m} fig')

        self.plot_simulated_site(ax, m, window_size)
        ax.set_title(f'Propagation for site {m}')
        ax.set_xlabel('z mm')
        ax.set_ylabel('Intensity')

        # add theoretical
        wavelength = self.wavelength
        light_k = 2 * np.pi / wavelength
        func = lambda z: (scipy.special.jv(m, self.alpha ** 2 * z / (4 * light_k))) ** 2
        expected = func(self.zs)
        ax.plot(self.zs, expected, label='Theoretical')
        ax.legend()

    def show_all_sites(self, window_size=1):
        for m in range(self.sites):
            self.show_site(m, window_size=window_size)

    def _x_to_index(self, x):
        x_in_pixels = x / self.pixel_size
        return int(self.pixels / 2 + x_in_pixels)

    def _indexes_around_site(self, m, window_size):
        site_index = self._x_to_index(self.site_size * m)
        return site_index - int(window_size / 2) + np.arange(window_size)


def old_simulations():
    # simulator = Simulator(alpha=60, sigma=0.6, prop_distance=250, sites=10)
    simulator = Simulator(alpha=60, sigma=0.6, prop_distance=125, sites=5)
    # simulator = Simulator(alpha=60, sigma=2, prop_distance=125, sites=5)
    # simulator.show_propagation()
    # simulator.show_z0()
    # simulator.plot_site(0)
    # simulator.show_all_sites(window_size=1)
    simulator.show_all_sites(window_size=18)


def main():
    simulator = Simulator(alpha=78.5, sigma=0.2, prop_distance=50, fiber_width=0.025, pixels_per_site=50, sites=4)
    # simulator = Simulator(alpha=60, sigma=2, prop_distance=125, sites=5)
    # simulator.show_propagation()
    simulator.show_z0()
    # simulator.plot_site(0)
    # simulator.show_all_sites(window_size=1)
    simulator.show_propagation()
    simulator.show_all_sites(window_size=30)

    plt.show()


if __name__ == '__main__':
    main()
