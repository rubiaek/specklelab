import matplotlib.axes
import matplotlib.pyplot as plt
import numpy as np

from opticallab.devices.scanner import photongridscanner, gridscan
from opticallab.projects.alon.randomwalks.RW_low_res_simulator import Simulator


class Analyzer(object):
    def __init__(self, path, baseline, y0, alpha=78.5):
        self.path = path

        scan = gridscan.load_results(path)
        scan.coincidences -= baseline

        # Put the 0 in x in the center
        scan.ys -= y0

        self.scan = scan

        alpha *= 3  # Due to telescope
        alpha /= 2  # Because we're scanning the red photons

        self.alpha = alpha

        self.site_size = np.pi / alpha

    def analyze(self):
        fig, ax = plt.subplots()
        self.plot_propagation(ax)

        fig, ax = plt.subplots()
        self.plot_theoretical(ax)

    def plot_propagation(self, ax:matplotlib.axes.Axes):
        scan = self.scan
        im = ax.pcolorfast(scan.ys, scan.zs, self.scan.coincidences[:, :, 0], vmin=0)
        ax.set_ylabel('propagation [mm]')
        ax.set_xlabel('x [mm]')
        ax.set_title('Photon Scan')

    def print_site_size(self):
        print(f'site_size {self.site_size} mm')

    def show_original(self):
        photongridscanner.show_z_propagation(self.path)

    def plot_theoretical(self, ax:matplotlib.axes.Axes):
        simulator = Simulator(alpha=self.alpha, sigma=0.5, prop_distance=25, fiber_width=0.01, pixels_per_site=50,
                              sites=5)
        simulator.plot_propagation(ax)
        ax.set_ylabel('propagation [mm]')
        ax.set_xlabel('x [mm]')
        ax.set_title('Simulation')
        # simulator.show_all_sites(window_size=30)

    def plot_single_counts(self, ax:matplotlib.axes.Axes):
        xs = self.scan.ys
        zs = self.scan.zs

        im = ax.pcolormesh(xs, zs, self.scan.single1s[:, :, 0], shading='nearest', vmin=0)
        return im

    def show_all_scan(self):
        photongridscanner.show_XYZ_results(self.path)

