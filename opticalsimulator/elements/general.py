import numpy as np


class Borders(object):
    def __init__(self, min_x, min_y, max_x, max_y):
        self.min_x = min_x
        self.min_y = min_y
        self.max_x = max_x
        self.max_y = max_y

    @property
    def width(self):
        return self.max_x - self.min_x

    @property
    def height(self):
        return self.max_y - self.min_y


class FieldGrid(object):
    def __init__(self, Xs: np.ndarray, Ys: np.ndarray, Es: np.ndarray):
        self.Xs = Xs
        self.Ys = Ys
        self.Es = Es


class OpticalDevice(object):
    def prop_through(self, field: FieldGrid):
        raise NotImplementedError()

