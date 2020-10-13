import os
import shutil
import datetime
import numpy as np
import matplotlib.pyplot as plt

from opticalsimulator.elements.realslm import RealSLMDevice
from opticalsimulator.elements.realcamera import VimbaCamera
from opticalsimulator.results import FullOptimizerExperimentResult
from opticalsimulator.simulations.ronen.optimize import Optimizer
from opticalsimulator.simulations.ronen.photon_scan import PhotonScanner

LOGS_DIR = "C:\\temp"


class OptimizingExperiment(object):
    def __init__(self, diffuser_path, optimize_iterations=200):

        self.diffuser_path = diffuser_path
        self.optimize_iterations = optimize_iterations
        self.diffuser_mask_A = np.load(diffuser_path)['diffuser']
        self.fixing_phase = None

        self.slm1 = None
        self.slm2 = None
        self._init_slms()

        self.result = FullOptimizerExperimentResult()
        self.result.diffuser = self.diffuser_mask_A
        self._init_red_area()

        self.dir_path = self._init_results_dir()
        diffuser_shape = self.diffuser_mask_A.shape
        shutil.copyfile(self.diffuser_path, os.path.join(self.dir_path,
                                                         f'diffuser_{diffuser_shape[0]}X{diffuser_shape[1]}.diffuser'))

    def _init_results_dir(self):
        timestamp = datetime.datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
        dir_path = fr"C:\Users\Owner\Google Drive\People\Ronen\results\{timestamp}"
        os.mkdir(dir_path)
        print(f"Results will be saved in Here: {dir_path}")
        return dir_path

    def _init_slms(self):
        self.slm1 = RealSLMDevice(1)
        self.slm2 = RealSLMDevice(2, use_mirror=True)

    def _init_red_area(self):
        self.start_x = 5.5
        self.start_y = 9
        self.x_pixels = 28
        self.y_pixels = 28
        self.pixel_size_x = 0.025
        self.pixel_size_y = 0.025

        self.red_X = np.linspace(self.start_x, self.start_x+(self.x_pixels-1)*self.pixel_size_x, self.x_pixels)
        self.red_Y = np.linspace(self.start_y, self.start_y+(self.y_pixels-1)*self.pixel_size_y, self.y_pixels)
        self.red_Y = self.red_Y[::-1]

        self.result.red_X = self.red_X
        self.result.red_Y = self.red_Y

    def run(self):
        self.pre_measurements(with_red=True)
        self.speckle_measurements(with_red=True)
        self.fix(do_optimize=False)
        self.post_measurements()

    def pre_measurements(self, with_red=True):
        print('--> Pre measurments <--')
        self.slm2.alpha = 95
        self.slm2.normal()
        self.slm1.normal()
        self.result.blue_orig = self.take_picture(name='blue_before.cam')
        self._save_result()

        if with_red:
            self.slm2.alpha = 135
            self.slm2.normal()
            self.result.red_orig = self.scan(name='red_before.scan', integration_time=1, quick=False)
            self._save_result()

    def speckle_measurements(self, with_red=True):
        print('--> Speckle Measurements <--')
        self.slm1.normal()
        self.slm2.alpha = 95
        self.slm2.update_phase_in_active(self.diffuser_mask_A)
        self.result.blue_speckles = self.take_picture(name='blue_speckles_alpha=95.cam')
        self._save_result()

        self.slm2.alpha = 135
        self.slm2.update()
        self.take_picture(name='blue_speckles_alpha=135.cam')
        if with_red:
            self.result.red_speckles = self.scan(name='red_speckles_alpha=135.scan', integration_time=7, quick=False)
            self._save_result()

    def fix(self, do_optimize):
        print('--> Getting Fixer Phase <--')
        self.slm2.alpha = 95
        self.slm2.update()
        self.fixing_phase = self.get_fixing_phase(do_optimize=do_optimize)
        self.result.fixer = self.fixing_phase
        self._save_result()

    def post_measurements(self):
        print('--> Post Measurements <--')
        self.slm2.alpha = 95
        self.slm2.update_phase_in_active(self.diffuser_mask_A)
        self.slm1.update_phase_in_active(self.fixing_phase)
        self.result.blue_fixed = self.take_picture(name='blue_after_optimize_alpha=95.cam')
        self._save_result()

        self.slm2.alpha = 135
        self.slm2.update()
        self.take_picture(name='blue_after_optimize_alpha=135.cam')
        self.result.red_fixed = self.scan(name='red_after_optimize_alpha=135.scan', integration_time=2, quick=False)
        self._save_result()

    def _save_result(self):
        saveto_path = os.path.join(self.dir_path, 'full_result.foe')
        self.result.saveto(saveto_path)

    def close_slms(self):
        self.slm1.close()
        self.slm2.close()

    def scan(self, name, integration_time, quick=False):
        x_pixels = self.x_pixels
        y_pixels = self.y_pixels
        pixel_size_x = self.pixel_size_x
        pixel_size_y = self.pixel_size_y

        if quick:
            x_pixels = 14
            y_pixels = 14
            pixel_size_x = 0.050
            pixel_size_y = 0.050

        saveto_path = os.path.join(self.dir_path, name)

        scanner = PhotonScanner(integration_time, self.start_x, self.start_y, x_pixels, y_pixels,
                                pixel_size_x, pixel_size_y, saveto_path=saveto_path)
        scanner.scan()
        return scanner.coincidences

    def take_picture(self, name, exposure_time=150):
        cam = VimbaCamera(0, exposure_time=exposure_time)
        saveto_path = os.path.join(self.dir_path, name)
        # TODO: make_save image make a label with the exposure time
        im = cam.save_image(saveto_path)
        cam.close()
        return im

    def get_fixing_phase(self, do_optimize=False):
        if do_optimize:
            self.slm1.close()
            self.slm2.close()
            fixer = self.optimize()
            self._init_slms()
            return fixer
        else:
            # Flipping because SLMs stand opposite each other
            return 2*np.pi - np.fliplr(self.diffuser_mask_A)

    def optimize(self):
        print("Optimizing...")

        exposure_time = 400
        diffuser_macro_pixels = 8
        slm_macro_pixels = 8

        sleep_period = 0.1
        a = 334
        b = 460

        saveto_path = os.path.join(self.dir_path, 'optimization.optimizer')

        o = Optimizer(is_simulation=False, slices_of_interest=np.index_exp[a:a+2, b:b+2],
                      macro_pixels_x_diffuser=diffuser_macro_pixels, macro_pixels_y_diffuser=diffuser_macro_pixels,
                      diffuser_mask=self.diffuser_mask_A,
                      macro_pixels_x_slm=slm_macro_pixels, macro_pixels_y_slm=slm_macro_pixels,
                      sleep_period=sleep_period, exposure_time=exposure_time,
                      run_name='foo', saveto_path=saveto_path)
        g = o.optimize(method=Optimizer.CONTINUOUS, iterations=(slm_macro_pixels**2)*2)

        for _ in g:
            pass

        o.slm.close()
        o.diffuser.close()

        return o.result.slm_phase_grid


if __name__ == "__main__":
    diffuser_path = 'C:\\temp\\4.clouds'  # cn2=1e-16, L=10000
    oe = OptimizingExperiment(diffuser_path)
    oe.run()
