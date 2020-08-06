import numpy as np
from opticaldevices import OpticalDevice, Field


class FourierLens(OpticalDevice):
    def apply(self, f: Field):
        f.Es = np.fft.fftshift(np.fft.fft2(np.fft.fftshift(f.Es)))
        # TODO: Fix freqs, see
        #  https://stackoverflow.com/questions/14582543/extracting-frequencies-from-multidimensional-fft
