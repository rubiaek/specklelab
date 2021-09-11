"""
This script analyzes the results obtained from several scans in lab of photons
"""

import os

import cv2
import matplotlib.axes
import matplotlib.figure
import matplotlib.image
import numpy as np
from matplotlib import pyplot as plt

import opticallab
from opticallab.opticalsimulator.freespace import ZScanner
from opticallab.opticalsimulator.general import get_borders_around_center
from opticallab.opticalsimulator.opticalsystem import OpticalSystem
from opticallab.projects.alon.randomwalks import walkinlab3
from opticallab.projects.alon.randomwalks.utils import BesselInitialLight
from opticallab.projects.ronen.results import ScanResult

# results_base_dir = r"C:\Users\Owner\Google Drive\People\Alon"
results_base_dir = os.path.join(opticallab.__path__[0], r'../../Results')
results_base_dir = os.path.abspath(results_base_dir)


class Analyzer(object):
    def __init__(self, paths, distances, max_distance, output_dir, scan_pixels, scan_pixel_size,
                 bessel_alpha, bessel_sigma, light_baseline=None):
        self.distances = distances
        self.max_distance = max_distance
        self.bessel_alpha = bessel_alpha
        self.bessel_sigma = bessel_sigma
        self.results_dir = os.path.abspath(results_base_dir)
        self.output_dir = os.path.join(results_base_dir, output_dir)
        self.scan_pixel_size = scan_pixel_size
        self.scan_pixels = scan_pixels
        self.scan, self.singles = self._get_total_scan(paths)

        if not light_baseline:
            self.light_baseline = np.min(self.scan)
        else:
            self.light_baseline = light_baseline
        self.scan -= self.light_baseline
        print(f'baseline: {self.light_baseline}')

    def show_propagation(self):
        fig, ax = plt.subplots()
        assert isinstance(ax, matplotlib.axes.Axes)

        im = self.plot_propagation(ax)
        fig.savefig(os.path.join(self.output_dir, 'propagation.png'))
        fig.colorbar(im, ax=ax)
        fig.savefig(os.path.join(self.output_dir, 'propagation-colorbar.png'))

        fig = plt.figure(frameon=False)
        ax = plt.Axes(fig, [0., 0., 1., 1.])
        ax.set_axis_off()
        fig.add_axes(ax)

        xs = self.xs - np.mean(self.xs)
        zs = self.distances

        ax.pcolormesh(xs, zs, self.scan, shading='nearest', vmin=0)
        fig.savefig(os.path.join(self.output_dir, 'propagation-no-borders.png'))

    def plot_propagation(self, ax: matplotlib.axes.Axes):
        assert isinstance(ax, matplotlib.axes.Axes)
        ax.set_title('light propagation')
        ax.set_xlabel('x [mm]')
        ax.set_ylabel('propagation [mm]')

        xs = self.xs - np.mean(self.xs)
        zs = self.distances
        # zs.append(self.max_distance)

        im = ax.pcolormesh(xs, zs, self.scan, shading='nearest', vmin=0)
        return im

    def plot_single_counts(self, ax: matplotlib.axes.Axes):
        # ax.set_title('light propagation')
        # ax.set_xlabel('x [mm]')
        # ax.set_ylabel('propagation [mm]')

        xs = self.xs - np.mean(self.xs)
        zs = self.distances
        # zs.append(self.max_distance)

        im = ax.pcolormesh(xs, zs, self.singles, shading='nearest', vmin=0)
        return im

    def show_propagation_high_res(self):
        high_res = cv2.resize(self.scan, (1000, 1000))
        fig, ax = plt.subplots()
        assert isinstance(ax, matplotlib.axes.Axes)
        assert isinstance(fig, matplotlib.figure.Figure)
        ax.imshow(high_res, origin='lower')

    def show_theoretical(self):
        fig, ax = plt.subplots()

        theoretical_scan, width, borders = self.plot_theoretical(ax)

        fig.savefig(os.path.join(self.output_dir, 'simulated.png'))

        fig = plt.figure(frameon=False)
        ax = plt.Axes(fig, [0., 0., 1., 1.])
        ax.set_axis_off()
        fig.add_axes(ax)

        ax.set_title('')
        extent = (borders.min_x, borders.max_x, 0, self.distances[-1])
        ax.imshow(theoretical_scan, origin='lower', aspect='auto', extent=extent)
        ax.set_xlim(-width / 4, width / 4)

        # fig.savefig(os.path.join(self.output_dir, 'theoretical-no-borders.png'))

        should_convolve = False
        # This takes a lot of time...
        if should_convolve:
            theoretical_scan = cv2.resize(theoretical_scan, (300, 100))

            rect = np.zeros(theoretical_scan.shape)
            rect[50:51, 150:170] = 1

            import scipy.signal

            print('before')
            low_res = scipy.signal.convolve2d(theoretical_scan, rect, 'same')
            print('after')
            fig, ax = plt.subplots()
            assert isinstance(ax, matplotlib.axes.Axes)
            assert isinstance(fig, matplotlib.figure.Figure)
            ax.imshow(low_res, aspect='auto', origin='lower')

        low_res = cv2.resize(theoretical_scan, (80 * 4, 20), interpolation=cv2.INTER_AREA)
        fig, ax = plt.subplots()
        assert isinstance(ax, matplotlib.axes.Axes)
        assert isinstance(fig, matplotlib.figure.Figure)
        ax.imshow(low_res, extent=extent, aspect='auto', origin='lower')
        ax.set_xlim(-width / 4, width / 4)
        fig.savefig(os.path.join(self.output_dir, 'theoretical-low-res.png'))

    def plot_theoretical(self, ax: matplotlib.axes.Axes, fix_to_red=False, additional_prop=0):
        width = self.scan_pixels * self.scan_pixel_size
        borders = get_borders_around_center(0, 0, width * 2, 1)
        x_pixels = 1000
        y_pixels = 5

        light_source = BesselInitialLight(alpha=self.bessel_alpha, sigma=self.bessel_sigma,
                                          wavelength=walkinlab3.wavelength)
        z_scanner = ZScanner(self.distances[-1] + additional_prop, 1000, ax)

        simulator = OpticalSystem(borders, x_pixels, y_pixels, light_source)
        simulator.add_device(z_scanner)
        simulator.simulate()

        theoretical_scan = z_scanner.get_image()

        im:matplotlib.image.AxesImage = ax.images[0]

        ax.set_title('propagation in free-space, simulated')
        ax.set_xlabel('mm')
        ax.set_ylabel('propagation (mm)')
        ax.set_xlim(-width / 4, width / 4)

        if fix_to_red:
            extent = im.get_extent()
            print(extent)
            im.set_extent([extent[0] * 2, extent[1] * 2, extent[2], extent[3]])
            ax.set_xlim(-width / 2, width / 2)

        return theoretical_scan, width, borders

    def _get_total_scan(self, paths):
        scan = np.zeros((len(self.distances), self.scan_pixels))
        singles = np.zeros(scan.shape)
        for i, path in enumerate(paths):
            scan[i, :], singles[i, :] = self._get_scan(path)
        return scan, singles

    def _get_scan(self, path) -> (np.ndarray, np.ndarray):
        scan_name = 'bessel.scan'
        scan_path = os.path.join(self.results_dir, path, scan_name)
        results = ScanResult()
        results.loadfrom(scan_path)
        coincidence = results.coincidences[:, -1]
        singles = results.single2s[:, -1]

        self.xs = results.Y
        return coincidence, singles


def main():
    paths = ['2020-11-13_03-22-42', '2020-11-14_17-06-37', '2020-11-13_16-28-30', '2020-11-13_23-23-51',
             '2020-11-14_02-35-45',
             '2020-11-14_13-00-39']
    distances = [0, 85, 162.5, 205, 265, 350]
    output_dir = '2020-11-14'

    integration_time = 120

    light_baseline = 0.06 * integration_time
    analyzer = Analyzer(paths, distances, 430, output_dir, 80, 0.025, bessel_alpha=30, bessel_sigma=0.6,
                        light_baseline=light_baseline)
    # analyzer.show_propagation()
    analyzer.show_theoretical()
    # analyzer.show_propagation_high_res()

    plt.show()


if __name__ == '__main__':
    main()
