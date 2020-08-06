import numpy as np

from opticaldevices import LightSource, Borders, Field, OpticalDevice


class Simulator(object):
    def __init__(self, borders: Borders, x_pixels, y_pixels, light_source: LightSource):
        self.borders = borders
        x_range = np.linspace(borders.mix_x, borders.max_x, x_pixels)
        y_range = np.linspace(borders.min_y, borders.max_y, y_pixels)
        xs, ys = np.meshgrid(x_range, y_range)

        Es = light_source.get_intensity(xs, ys)
        # Making sure the field is a complex number
        Es = Es.astype('complex128')
        self.field = Field(xs, ys, Es)
        self.devices = []

    def add_device(self, device: OpticalDevice):
        self.devices.append(device)

    def simulate(self):
        for device in self.devices:
            device: OpticalDevice = device
            device.apply(self.field)
