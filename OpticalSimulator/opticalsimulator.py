from opticaldevices import LightSource, Borders, OpticalDevice, create_field_by_light_source


class Simulator(object):
    def __init__(self, borders: Borders, x_pixels, y_pixels, light_source: LightSource):
        self.field = create_field_by_light_source(borders, x_pixels, y_pixels, light_source)
        self.devices = []

    def add_device(self, device: OpticalDevice):
        self.devices.append(device)

    def simulate(self):
        for device in self.devices:
            device: OpticalDevice = device
            device.apply(self.field)
