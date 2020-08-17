import numpy as np
from opticalsimulator.elements.general import OpticalDevice, FieldGrid


class FourierLens(OpticalDevice):
    def prop_through(self, f: FieldGrid):
        f.Es = np.fft.fftshift(np.fft.fft2(np.fft.fftshift(f.Es)))
        return f
        # TODO: Fix freqs, see
        #  https://stackoverflow.com/questions/14582543/extracting-frequencies-from-multidimensional-fft
