import numpy as np

from opticaldevices import OpticalDevice, Field


class LightPropagator(OpticalDevice):
    def __init__(self, distance):
        super().__init__()
        self.distance = distance

    def apply(self, field: Field):
        fa = np.fft.fft2(field.Es)
        dx = field.Xs[0, 1] - field.Xs[0, 0]
        dy = field.Ys[1, 0] - field.Ys[0, 0]
        freq_x = np.fft.fftfreq(field.Es.shape[1], d=dx)
        freq_y = np.fft.fftfreq(field.Es.shape[0], d=dy)

        freq_Xs, freq_Ys = np.meshgrid(freq_x, freq_y)

        # Here, assuming lambda=light's freq=1
        light_k = 2 * np.pi
        k_x = freq_Xs * 2 * np.pi
        k_y = freq_Ys * 2 * np.pi

        k_z = np.sqrt(light_k ** 2 - (k_x ** 2 + k_y ** 2) + 0j)

        # Propagate light by adding the phase,
        # see Fourier Optics page 74
        fa *= np.exp(1j * k_z * self.distance)

        field.Es = np.fft.ifft2(fa)
