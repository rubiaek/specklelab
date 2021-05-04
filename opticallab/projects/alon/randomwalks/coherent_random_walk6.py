import numpy as np
import scipy.special
from matplotlib import pyplot as plt

from opticallab.opticalsimulator.elements import Borders, BasicCamera, ZScanner, OpticalSystem
from opticallab.opticalsimulator.lightsource import LightSource


class AdvancedBesselInitialLight(LightSource):
    def __init__(self, alpha: float, sigma, wavelength, x0, x1):
        super().__init__(wavelength=wavelength)
        self.alpha = alpha
        self.sigma = sigma

        self.x0 = x0
        self.x1 = x1

    def get_intensity(self, xs, ys) -> np.ndarray:
        return self._intensity3(xs, ys)

    def _intensity1(self, xs, ys) -> np.ndarray:
        site_size = np.pi / self.alpha
        sites_shift = 1

        bessel1 = scipy.special.jv(0, self.alpha * xs)
        bessel2 = scipy.special.jv(0, self.alpha * (xs + sites_shift * site_size))

        phi = np.exp(1j * np.pi / 2)
        bessel2 = bessel2 * phi

        a = 1

        field = bessel1 + a * bessel2

        # There should also be a phase difference!
        return field

    def _intensity2(self, xs, ys) -> np.ndarray:
        bessel1 = scipy.special.jv(0, self.alpha * xs)
        bessel2 = scipy.special.jv(0, self.alpha * (xs + 4.5 * np.pi / self.alpha))

        a = 0.5

        field = bessel1 + a * bessel2

        # There should also be a phase difference!
        return field

    def _intensity3(self, xs, ys) -> np.ndarray:
        site_size = np.pi / self.alpha
        sites_shift = 5

        a = 0.4

        bessel1 = scipy.special.jv(0, self.alpha * xs)
        bessel2 = scipy.special.jv(0, self.alpha * xs + sites_shift * np.pi)

        phi = 0
        # phi = (np.pi / 2) * sites_shift
        bessel2 = bessel2 * np.exp(1j * phi)

        field = bessel1 + a * bessel2

        # There should also be a phase difference!
        return field


def walk_with_2_sites():
    fig, axes = plt.subplots(1, 2)

    borders = Borders(-1, -0.5, 1, 0.5)
    x_pixels = 1000
    y_pixels = 5

    wavelength_blue = 404e-6
    wavelength_red = wavelength_blue * 2

    alpha_blue = 78
    alpha_red = alpha_blue / 2  # Image in the red is twice as large...

    sigma_blue = 0.5
    sigma_red = sigma_blue * 2

    telescope_factor = 1 / 3
    alpha_red /= telescope_factor
    sigma_red *= telescope_factor

    light_source = AdvancedBesselInitialLight(alpha_red, sigma_red, wavelength_red, 1, 1)
    input_camera = BasicCamera('z=0 plane', axes[0])
    z_scanner = ZScanner(25, 200, axes[1])

    simulator = OpticalSystem(borders, x_pixels, y_pixels, light_source)
    simulator.add_device(input_camera)
    simulator.add_device(z_scanner)
    simulator.simulate()

    ax = z_scanner.ax
    ax.set_xlim(-0.3, 0.3)

    plt.show()


def simple_simulation():
    """
    Based on Yaron's code:
    C=1;
    n=-15:15;
    x=linspace(0,5,1e3);
    [N,X]=meshgrid(n,x);
    imagesc(abs((1i).^N.*besselj(N,2*C*X)+a*exp(1i*pi)*(1i).^(N-1).*besselj(N-1,2*C*X)).^2)
    """
    a = 1
    C = 1

    n = np.arange(-15, 16)
    x = np.linspace(0, 5, 1000)
    N, X = np.meshgrid(n, x)

    phi = np.pi / 2

    intensity = abs(
        (1j) ** N * scipy.special.jv(N, 2 * C * X) + a * np.exp(1j * phi) * (1j) ** (N - 1) * scipy.special.jv(N - 1,
                                                                                                               2 * C * X)) ** 2

    print(N.shape)

    plt.imshow(intensity, aspect='auto', interpolation='nearest', origin='lower')

    plt.show()


def main():
    # simple_simulation()
    walk_with_2_sites()


if __name__ == '__main__':
    main()
