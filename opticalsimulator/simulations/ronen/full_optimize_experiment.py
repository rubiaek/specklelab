import os
import shutil
import datetime
import numpy as np

from opticalsimulator.elements.realslm import RealSLMDevice
from opticalsimulator.elements.realcamera import VimbaCamera
from opticalsimulator.results import FullOptimizerExperimentResult
from opticalsimulator.simulations.ronen.optimize import Optimizer
from opticalsimulator.simulations.ronen.photon_scan import PhotonScanner

LOGS_DIR = "C:\\temp"


class OptimizingExperiment(object):
    def __init__(self, diffuser_path, config):

        self.diffuser_path = diffuser_path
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

        self.do_pre_red = config['do_pre_red']
        self.do_speckles_red = config['do_speckles_red']
        self.integration_pre = config['integration_pre']
        self.integration_speckles = config['integration_speckles']
        self.integration_post = config['integration_post']
        self.do_optimize = config['do_optimize']
        self.slm_macro_pixels = config['slm_macro_pixels']
        self.take_picture_exposure = config['take_picture_exposure']
        self.optimize_exposure = config['optimize_exposure']

    def _init_results_dir(self):
        timestamp = datetime.datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
        dir_path = fr"C:\Users\Owner\Google Drive\People\Ronen\results\temp\full_{timestamp}"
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
        self.pre_measurements()
        self.speckle_measurements()
        self.fix()
        self.post_measurements()

    def pre_measurements(self):
        print('--> Pre measurments <--')
        self.slm2.normal()
        self.slm1.normal()
        self.result.blue_orig = self.take_picture(name='blue_before.cam')
        self._save_result()

        if self.do_pre_red:
            self.result.red_orig = self.scan(name='red_before.scan', integration_time=self.integration_pre, quick=False)
            self._save_result()

    def speckle_measurements(self, with_red=True):
        print('--> Speckle Measurements <--')
        self.slm1.normal()
        self.slm2.update_phase_in_active(self.diffuser_mask_A)
        self.result.blue_speckles = self.take_picture(name='blue_speckles.cam')
        self._save_result()

        if self.do_speckles_red:
            self.result.red_speckles = self.scan(name='red_speckles.scan', integration_time=self.integration_speckles,
                                                 quick=False)
            self._save_result()

    def fix(self):
        print('--> Getting Fixer Phase <--')
        self.fixing_phase = self.get_fixing_phase()
        self.result.fixer = self.fixing_phase
        self._save_result()

    def post_measurements(self):
        print('--> Post Measurements <--')
        self.slm2.update_phase_in_active(self.diffuser_mask_A)
        self.slm1.update_phase_in_active(self.fixing_phase)
        self.result.blue_fixed = self.take_picture(name='blue_fixed.cam')
        self._save_result()

        self.result.red_fixed = self.scan(name='red_fixed.scan', integration_time=self.integration_post, quick=False)
        self._save_result()

    def _save_result(self):
        saveto_path = os.path.join(self.dir_path, 'full_result.foe')
        self.result.saveto(saveto_path)

    def close_slms(self):
        self.slm1.close()
        self.slm2.close()

    def get_fixing_phase(self):
        if self.do_optimize:
            self.slm1.close()
            self.slm2.close()
            fixer = self.optimize()
            self._init_slms()
            return fixer
        else:
            # Flipping because SLMs stand opposite each other
            return 2*np.pi - np.fliplr(self.diffuser_mask_A)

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

    def take_picture(self, name, exposure_time=None):
        exposure_time = exposure_time or self.take_picture_exposure
        cam = VimbaCamera(0, exposure_time=exposure_time)
        saveto_path = os.path.join(self.dir_path, name)
        # TODO: make_save image make a label with the exposure time
        im = cam.save_image(saveto_path)
        cam.close()
        return im

    def optimize(self):
        print("Optimizing...")

        sleep_period = 0.1
        a = 334
        b = 460

        saveto_path = os.path.join(self.dir_path, 'optimization.optimizer')

        o = Optimizer(is_simulation=False, slices_of_interest=np.index_exp[a:a+2, b:b+2],
                      diffuser_mask=self.diffuser_mask_A,
                      macro_pixels_x_slm=self.slm_macro_pixels, macro_pixels_y_slm=self.slm_macro_pixels,
                      sleep_period=sleep_period, exposure_time=self.optimize_exposure,
                      run_name='foo', saveto_path=saveto_path)
        g = o.optimize(method=Optimizer.CONTINUOUS, iterations=int((self.slm_macro_pixels**2)))
        # g = o.optimize(method=Optimizer.PARTITIONING, iterations=(self.slm_macro_pixels**2)*2)

        for _ in g:
            pass

        o.slm.close()
        o.diffuser.close()

        return o.result.slm_phase_grid


if __name__ == "__main__":
    diffuser_path = r"C:\\temp\\cn2=1e-15,L=1000.3.clouds"

    config = {
        'do_pre_red': True,
        'do_speckles_red': True,
        'integration_pre': 1,
        'integration_speckles': 4,
        'integration_post': 5,
        'do_optimize': True,
        'slm_macro_pixels': 35,
        'take_picture_exposure': 250,
        'optimize_exposure': 3000,
    }

    oe = OptimizingExperiment(diffuser_path, config=config)
    oe.run()
    f = open(fr"C:\Users\Owner\Google Drive\People\Ronen\results\done.bin", 'wb')
    f.write(b'foo')
    f.close()
