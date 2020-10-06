
"""
mamual: choose diffuser.phase

put diffuser


optimize (alpha 95)

blue_after_optimize_alpha=95.cam
blue_after_optimize_alpha=135.cam
red_after_optimize_alpha=135.scan

"""

import os
import datetime
import numpy as np
from opticalsimulator import VimbaCamera, RealSLMDevice

global dir_path


class OptimizingExperiment(object):
    def __init__(self, diffuser_path):
        self.dir_path = self._init_results_dir()

        self.diffuser_path = diffuser_path
        self.diffuser_mask = np.load(diffuser_path)['phase_grid']

        self.cam = VimbaCamera(0, 400)
        self.slm1 = RealSLMDevice(1)
        self.slm2 = RealSLMDevice(2, use_mirror=True)

    def run(self):
        self.take_picture(name='blue_before')
        self.scan(name='red_before', integration_time=1)

        self.slm2.update_phase(self.diffuser_mask, dont_use_mirror=True)

        self.take_picture(name='blue_speckles')

        blue_speckles_alpha = 95.cam
        blue_speckles_alpha = 135.cam
        red_speckles_alpha = 135

    def _init_results_dir(self):
        timestamp = datetime.datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
        dir_path = f"C:\\temp\\{timestamp}"
        os.mkdir(dir_path)
        return dir_path

    def get_scanner(self):
        pass

    def get_optimizer(self):
        pass

    def scan(self, name, integration_time):
        pass

    def take_picture(self, name):
        self.cam.save_image(os.path.join(self.dir_path, name))


if __name__ == "__main__":
    path = ''
    oe = OptimizingExperiment(path)
    oe.run()
