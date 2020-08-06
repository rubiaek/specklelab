import numpy as np
from opticaldevices import LightSource


class CircularLightSource(LightSource):
    CENTER_X = 0
    CENTER_Y = 0
    RADIUS = 0.05

    def __init__(self, center_x=CENTER_X, center_y=CENTER_Y, radius=RADIUS):
        self.center_x = center_x
        self.center_y = center_y
        self.radius = radius

    def get_intensity(self, xs, ys):
        is_inside = (xs - self.center_x) ** 2 + (ys - self.center_y) ** 2 < self.radius ** 2
        return is_inside.astype(int)


class GaussianLightSource(LightSource):
    CENTER_X = 0
    CENTER_Y = 0
    SIGMA = 0.00001

    def __init__(self, center_x=CENTER_X, center_y=CENTER_Y, sigma=SIGMA):
        self.center_x = center_x
        self.center_y = center_y
        self.sigma = sigma

    def get_intensity(self, xs, ys):
        rs = np.sqrt((xs - self.center_x) ** 2 + (ys - self.center_y) ** 2)
        return np.exp(-rs ** 2 / (2 * self.sigma**2))
