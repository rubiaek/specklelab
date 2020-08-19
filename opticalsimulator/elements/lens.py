import numpy as np

from opticalsimulator.elements.general import OpticalDevice, FieldGrid


class FourierLens(OpticalDevice):
    def __init__(self, wavelength=None, f=None):
        self.wavelength = wavelength
        self.f = f

    def prop_through(self, field: FieldGrid):
        field.Es = np.fft.fftshift(np.fft.fft2(np.fft.fftshift(field.Es)))

        if self.wavelength is not None:
            dx = field.Xs[0, 1] - field.Xs[0, 0]
            dy = field.Ys[1, 0] - field.Ys[0, 0]
            freq_x = np.fft.fftfreq(field.Es.shape[1], d=dx)
            freq_y = np.fft.fftfreq(field.Es.shape[0], d=dy)

            freq_x = np.fft.fftshift(freq_x)
            freq_y = np.fft.fftshift(freq_y)

            freq_Xs, freq_Ys = np.meshgrid(freq_x, freq_y)

            k = 2 * np.pi / self.wavelength
            field.Xs = freq_Xs * self.f / k
            field.Ys = freq_Ys * self.f / k

        return field
