import numpy as np


class Borders(object):
    def __init__(self, min_x, min_y, max_x, max_y):
        self.mix_x = min_x
        self.min_y = min_y
        self.max_x = max_x
        self.max_y = max_y


class Field(object):
    def __init__(self, Xs: np.ndarray, Ys: np.ndarray, Es: np.ndarray):
        self.Xs = Xs
        self.Ys = Ys
        self.Es = Es


class OpticalDevice(object):
    def apply(self, field: Field):
        raise NotImplementedError()


class LightSource(object):
    def get_intensity(self, xs, ys) -> np.ndarray:
        raise NotImplementedError()


class SLMDevice(OpticalDevice):
    def apply(self, f: Field):
        phases = self.get_phases(f.Xs, f.Ys)
        f.Es *= np.exp(1j * phases)

    def get_phases(self, xs, ys):
        raise NotImplementedError


class Camera(OpticalDevice):
    def apply(self, f: Field):
        self.show(f)

    def show(self, f: Field):
        raise NotImplementedError()
