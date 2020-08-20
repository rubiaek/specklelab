"""
This is a simulation that shows that classical light propagating in free space
behaves like a quantum random walker on a periodic lattice potential

For further reading, see
 Toni Eichelkraut, Christian Vetter, Armando Perez-Leija, Hector Moya-Cessa, Demetrios N. Christodoulides,
 and Alexander Szameit, "Coherent random walks in free space," Optica 1, 268-271 (2014)
"""
import scipy.special

from opticalsimulator import *


class InitialLight(LightSource):
    def __init__(self, alpha: float):
        self.alpha = alpha

    def get_intensity(self, xs, ys) -> np.ndarray:
        return scipy.special.jv(0, self.alpha * xs)


class ZScanner(OpticalDevice):
    def __init__(self, z_distance, z_pixels, ax: matplotlib.axes.Axes):
        self.zs = np.linspace(0, z_distance, z_pixels)
        self.ax = ax

        self.ax.set_title('propagation of light in free space')
        self.ax.set_xlabel('x')
        self.ax.set_ylabel('z (direction of propagation')

    def prop_through(self, field: FieldGrid):
        # field.Es = np.abs(field.Es)
        y_pixels, x_pixels = field.Es.shape
        y_row = int(y_pixels / 2)  # Taking the middle row as representative
        picture = np.zeros((len(self.zs), x_pixels), 'complex128')
        picture[0, :] = field.Es[y_row, :]
        for i in range(1, len(self.zs)):
            dz = self.zs[i] - self.zs[i - 1]
            light_propagator = AngularMomentumPropagator(dz)
            light_propagator.prop_through(field)
            picture[i, :] = field.Es[y_row, :]
        xs = field.Xs[0, :]
        self.ax.pcolormesh(xs, self.zs, abs(picture) ** 2, shading='nearest')


class AmplitudeFlattener(OpticalDevice):
    def __init__(self, threshold=0.9):
        self.threshold = threshold

    def prop_through(self, field: FieldGrid):
        intensity = field.Es * field.Es.conjugate()
        max_intensity = np.max(intensity)
        field.Es[intensity > max_intensity * self.threshold] = max_intensity * self.threshold
        # field.Es[intensity > max_intensity * self.threshold] = 0


class FieldCropper(OpticalDevice):
    def __init__(self, borders):
        self.borders = borders

    def prop_through(self, field: FieldGrid):
        xs = field.Xs[0, :]
        ys = field.Ys[:, 0]

        min_x_index = np.where(xs > self.borders.min_x)[0][0]
        max_x_index = np.where(xs < self.borders.max_x)[0][-1]
        min_y_index = np.where(ys > self.borders.min_y)[0][0]
        max_y_index = np.where(ys < self.borders.max_y)[0][-1]
        field.Xs = field.Xs[min_y_index:max_y_index, min_x_index:max_x_index]
        field.Ys = field.Ys[min_y_index:max_y_index, min_x_index:max_x_index]
        field.Es = field.Es[min_y_index:max_y_index, min_x_index:max_x_index]


def basic_propagation():
    """
    Here we only use the desired pattern as the light source,
    and propagate it through space
    """
    fig, axes = plt.subplots(1, 2)

    borders = Borders(-100, -0.5, 100, 0.5)
    x_pixels = 1000
    y_pixels = 5

    light_source = InitialLight(alpha=1.0)
    # light_source = BoxLightSource(1, 1000)
    input_camera = BasicCamera('input', axes[0])
    z_scanner = ZScanner(600, 1000, axes[1])

    simulator = OpticalSystem(borders, x_pixels, y_pixels, light_source)
    simulator.add_device(input_camera)
    simulator.add_device(z_scanner)
    simulator.simulate()

    plt.show()


def using_slm():
    """
    Here we use SLM device, and the desired pattern is given in the far field (using fourier lens)
    In order to create the desired pattern, the method used is described here:
    J. Davis, D. Cottrell, J. Campos, M. Yzuel, and I. Moreno, "Encoding amplitude information onto phase-only filters,"
     Appl. Opt.  38, 5004-5013 (1999).
    https://www.osapublishing.org/ao/abstract.cfm?uri=ao-38-23-5004
    """
    # Sizes are based on the article, in mm units

    # TODO: Use wavelength of LightSource

    fig, axes = plt.subplots(1, 4)
    input_axes, slm_axes, z_0_axes, propagation_axes = axes
    assert (isinstance(input_axes, matplotlib.axes.Axes))
    assert (isinstance(slm_axes, matplotlib.axes.Axes))
    assert (isinstance(z_0_axes, matplotlib.axes.Axes))
    assert (isinstance(propagation_axes, matplotlib.axes.Axes))

    borders = Borders(-5, -5, 5, 5)
    x_pixels = 2000
    y_pixels = 2000

    light_source = GaussianLightSource(0, 0, 2, wavelength=633e-6)
    # light_source = BoxLightSource(1000, 1000, wavelength=633e-6)
    input_camera = BasicCamera('input', input_axes)

    # slm_device = SLMMask(borders, x_pixels, y_pixels)
    # TODO: Check with less pixels
    slm_device = SLMMask(borders, 1200, 1200)
    print(slm_device.pixel_size_x, slm_device.pixel_size_y)

    """
    import cv2
    # This puts random phases, generating speckles, for testing
    phases = 2 * np.pi * np.random.random((100, 100))
    phases = cv2.resize(phases, (slm_device.pixels_x, slm_device.pixels_y))
    slm_device.phase_grid = phases
    slm_device.update()
    """

    alpha = 125  # As in the article
    # alpha = 30
    sigma = 0.13  # As in the article
    # sigma = 20  # As in the article
    polar_bessel_func = lambda xs, ys: scipy.special.jv(0, alpha * np.sqrt(xs ** 2 + ys ** 2))
    x_bessel_func = lambda xs, ys: scipy.special.jv(0, alpha * xs) * np.exp(-xs ** 2 / (2 * sigma ** 2))

    d = 64e-3  # As in the article
    # d = 6
    # d = 0.08
    # d = 0

    # sin_func = lambda xs, ys: np.sin(alpha/5 * xs)
    # func_to_encode = sin_func
    func_to_encode = x_bessel_func
    encode_function_on_slm(slm_device, func_to_encode, d, should_plot=False)

    slm_axes.set_title('slm mask')
    slm_axes.pcolormesh(slm_device.phase_grid, vmin=0, vmax=2 * np.pi)

    # flattener = AmplitudeFlattener(0.000000005)
    fourier_lens = FourierLens(300)
    camera_roi = Borders(1.7, -0.1, 4.3, 0.1)
    # camera_roi = Borders(0.01, borders.min_y, 100, borders.max_y)
    cropper = FieldCropper(camera_roi)
    z0_camera = BasicCamera('z=0', z_0_axes, camera_roi)

    # Note: Interestingly, the phases in z=0 plane aren't flat, yet the behavior is similar to the expected
    # z_propagation = 25  # As in the article
    z_propagation = 150
    z_scanner = ZScanner(z_propagation, 100, propagation_axes)

    simulator = OpticalSystem(borders, x_pixels, y_pixels, light_source)
    # simulator.add_device(input_camera)
    simulator.add_device(slm_device)
    simulator.add_device(fourier_lens)
    # simulator.add_device(flattener)
    simulator.add_device(z0_camera)
    simulator.add_device(cropper)
    simulator.add_device(z_scanner)
    simulator.simulate()


def encode_function_on_slm(slm_device: SLMMask, func, d=0, should_plot=False):
    physical_xs = slm_device.active_borders.min_x + slm_device.x_pixel_indexes * slm_device.pixel_size_x
    physical_ys = slm_device.active_borders.min_y + slm_device.y_pixel_indexes * slm_device.pixel_size_y
    values = func(physical_xs, physical_ys)
    # TODO: Check if should be anti fourier, maybe gives 2pi
    fft_values = np.fft.fftshift(np.fft.fft2(np.fft.fftshift(values)))

    M = np.abs(fft_values)
    phi = np.angle(fft_values)

    # Adding linear phase to select diffraction order
    if d:
        phi += 2 * np.pi / d * physical_xs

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
        assert (isinstance(func_axes, matplotlib.axes.Axes))
        assert (isinstance(M_axes, matplotlib.axes.Axes))
        assert (isinstance(phi_axes, matplotlib.axes.Axes))
        func_axes.set_title('function to encode')
        func_axes.pcolormesh(values)
        M_axes.set_title('M')
        M_axes.pcolormesh(M, vmin=0)
        phi_axes.set_title('phi')
        phi_axes.pcolormesh(phi, vmin=0, vmax=2 * np.pi)

    slm_device.update_phase(phases)


def main():
    using_slm()
    plt.show()


if __name__ == '__main__':
    main()
