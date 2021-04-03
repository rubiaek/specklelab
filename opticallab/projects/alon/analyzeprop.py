"""
This module analyzes an XYZ scan of a Gaussian beam and checks if it fits the theory
Read here about Gaussian beam propagation:
https://www.edmundoptics.com/knowledge-center/application-notes/lasers/gaussian-beam-propagation/
"""

import matplotlib.axes
import matplotlib.lines
import matplotlib.pyplot as plt
import numpy as np
from opticallab.devices.scanner import photongridscanner
from opticallab.devices.scanner.gridscan import load_results
from opticallab.projects.alon.randomwalks import fitter


class Analyzer(object):
    def __init__(self, path, center_x, center_y):
        self.path = path
        self.scan = load_results(path)
        self.center_x = center_x
        self.center_y = center_y

        self.x_index = np.argmin(np.abs(self.scan.xs - self.center_x))
        self.y_index = np.argmin(np.abs(self.scan.ys - self.center_y))

        # print(np.abs(self.scan.ys - self.center_y))
        # print(self.scan.xs[self.x_index], self.scan.ys[self.y_index])
        # print(self.x_index, self.y_index)

    def plot_prop(self):
        photongridscanner.show_XYZ_results(self.path)

    def plot_x_Gaussians(self):
        print("X Axis")

        fig, ax = plt.subplots()
        assert isinstance(ax, matplotlib.axes.Axes)
        ax.set_title("X-axis Gaussians")
        ax.set_xlabel("x [mm]")
        gaussians: np.ndarray = self.scan.coincidences[:, self.y_index, :]

        fig, sigma_ax = plt.subplots()
        assert isinstance(sigma_ax, matplotlib.axes.Axes)
        sigma_ax.set_xlabel('z [mm]')
        sigma_ax.set_ylabel(r"Gaussian $ \sigma $")
        sigma_ax.set_title(r"$ \sigma $ for X-axis")

        self._plot_Gaussians(ax, sigma_ax, gaussians, self.scan.xs)

    def plot_y_Gaussians(self):
        print("Y Axis")

        fig, ax = plt.subplots()
        assert isinstance(ax, matplotlib.axes.Axes)
        ax.set_title("Y-axis Gaussians")
        ax.set_xlabel("y [mm]")
        gaussians: np.ndarray = self.scan.coincidences[:, :, self.x_index]

        fig, sigma_ax = plt.subplots()
        assert isinstance(sigma_ax, matplotlib.axes.Axes)
        sigma_ax.set_xlabel('z [mm]')
        sigma_ax.set_ylabel(r"Gaussian $ \sigma $")
        sigma_ax.set_title(r"$ \sigma $ for Y-axis")

        self._plot_Gaussians(ax, sigma_ax, gaussians, self.scan.ys)

    def _plot_Gaussians(self, ax: matplotlib.axes.Axes, sigma_ax: matplotlib.axes.Axes, gaussians: np.ndarray, xs):
        sigmas = np.zeros(gaussians.shape[0])
        sigmas_errs = np.zeros(sigmas.shape)

        for i, gaussian in enumerate(gaussians):
            fit = self._fit_to_Gaussian(xs, gaussian)
            # fit.print_results()
            lines = ax.plot(xs, gaussian, '--')
            data_line: matplotlib.lines.Line2D = lines[0]
            fit_line = fit.plot_fit(ax)
            fit_line.set_color(data_line.get_color())
            sigmas[i] = fit.fit_results[2].nominal_value
            sigmas_errs[i] = fit.fit_results[2].std_dev

        sigmas = sigmas[::-1]
        sigmas_errs = sigmas_errs[::-1]

        sigma_ax.errorbar(self.scan.zs, sigmas, sigmas_errs,  fmt='*')
        fit = self._fit_to_waist_prop(self.scan.zs, sigmas)
        fit.plot_fit(sigma_ax)
        fit.print_results()
        fit.print_results_latex()

    def _fit_to_Gaussian(self, xs: np.ndarray, ys: np.ndarray):
        def Gaussian_func(x, A, center, sigma):
            return A * np.exp(-2 * (x - center) ** 2 / sigma ** 2)

        fit_params = fitter.FitParams(Gaussian_func, xs, ys)
        # fit_params.bounds = ((5, 0.1, -0.5), (60, 2, 0.5))
        fit_params.bounds = ((0, xs[0], 0), (ys.max() * 2, xs[-1], (xs[-1] - xs[0]) * 1))
        # print(fit_params.bounds)
        fit = fitter.FuncFit(fit_params)
        return fit

    def _fit_to_waist_prop(self, zs: np.ndarray, sigmas: np.ndarray):

        # See Eq.6 in Gaussian beam propagation
        def waist_prop_func(z, z_0, w_0, wavelength):
            return w_0 * np.sqrt(1 + ((z - z_0) * wavelength / (np.pi * w_0 ** 2)) ** 2)

        fit_params = fitter.FitParams(waist_prop_func, zs, sigmas)
        # fit_params.bounds = ((5, 0.1, -0.5), (60, 2, 0.5))
        # fit_params.bounds = ((0, xs[0], 0), (ys.max() * 2, xs[-1], (xs[-1] - xs[0]) * 1))
        # print(fit_params.bounds)
        fit = fitter.FuncFit(fit_params)
        return fit


def main():
    path1 = "/media/Windows/Users/Alon/Documents/Uni/Amirim/Results/2021-03-23_19-16-20__scan3D/focus_with_prop.scan"
    path = "/media/Windows/Users/Alon/Documents/Uni/Amirim/Results/2021-04-01_14-08-27__scan3D/focus_with_prop.scan"

    center_x, center_y = 12.405, 11.713
    analyzer = Analyzer(path, center_x, center_y)
    # analyzer.plot_prop()
    analyzer.plot_x_Gaussians()
    analyzer.plot_y_Gaussians()
    plt.show()


if __name__ == '__main__':
    main()
