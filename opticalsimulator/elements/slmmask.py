from opticalsimulator.elements.general import Borders
from opticalsimulator.elements.mask import Mask


class SLMMask(Mask):
    def __init__(self, active_borders: Borders, pixels_x, pixels_y, **mask_params):
        """ active_borders in space"""
        super().__init__(active_borders=active_borders, **mask_params)
        self.pixels_x = pixels_x
        self.pixels_y = pixels_y
        self.pixel_size_x = active_borders.width / pixels_x
        self.pixel_size_y = active_borders.height / pixels_y

