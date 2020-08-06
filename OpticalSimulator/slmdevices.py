import numpy as np

from opticaldevices import SLMDevice


class MirrorSLMDevice(SLMDevice):
    def __init__(self, phase_inc=0, angle=0):
        super().__init__()
        self.phase_inc = phase_inc
        self.angle = angle

    def get_phases(self, xs, ys):
        return xs * self.phase_inc * np.cos(self.angle) + ys * self.phase_inc * np.sin(self.angle)


class EmptySLMDevice(SLMDevice):
    def get_phases(self, xs, ys):
        return 0


class PhaseFuncSLMDevice(SLMDevice):
    def __init__(self, phase_func):
        super().__init__()
        self.phase_func = phase_func

    def get_phases(self, xs, ys):
        return self.phase_func(xs, ys)
