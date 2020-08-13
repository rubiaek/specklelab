import numpy as np
from opticalsimulator.elements.general import OpticalDevice, FieldGrid, Borders
from opticalsimulator.elements.mask import Mask


class FourierLens(OpticalDevice):
    def apply(self, f: FieldGrid):
        f.Es = np.fft.fftshift(np.fft.fft2(np.fft.fftshift(f.Es)))
        return f
        # TODO: Fix freqs, see
        #  https://stackoverflow.com/questions/14582543/extracting-frequencies-from-multidimensional-fft


class LenseMask(Mask):
    def __init__(self, active_borders: Borders, center_x, center_y, f, **mask_params):
        """ active_borders in space"""
        super().__init__(active_borders=active_borders, **mask_params)
        self.center_x = center_x
        self.center_y = center_y
        self.f = f

    def prop_through(self, field_grid: FieldGrid) -> FieldGrid:
        field_grid = super().prop_through(field_grid)
        rs_sqr = (field_grid.Xs - self.center_x)**2 + (field_grid.Ys - self.center_y)**2
        phases = (np.pi/field_grid.wavelength) * (rs_sqr/self.f)
        field_grid.Es *= np.exp(1j * phases)

        return field_grid
