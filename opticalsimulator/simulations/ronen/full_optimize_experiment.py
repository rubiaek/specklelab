import os
import shutil
import datetime
import numpy as np
from opticalsimulator import VimbaCamera, RealSLMDevice
from simulations.ronen.optimize import Optimizer
from simulations.ronen.photon_scan import PhotonScanner


class OptimizingExperiment(object):
    def __init__(self, diffuser_path, optimize_iterations=200):

        self.diffuser_path = diffuser_path
        self.optimize_iterations = optimize_iterations
        self.diffuser_mask = np.load(diffuser_path)['phase_grid']
        self.fixing_phase = None

        self.dir_path = self._init_results_dir()
        shutil.copyfile(self.diffuser_path, os.path.join(self.dir_path, 'diffuser.phase'))

        self.slm1 = RealSLMDevice(1)
        self.slm2 = RealSLMDevice(2, use_mirror=True)

    def run(self):
        print('--> Pre measurments <--')
        self.slm2.alpha = 95
        self.slm2.normal()
        self.take_picture(name='blue_before.cam')

        self.slm2.alpha = 135
        self.slm2.normal()
        self.scan(name='red_before.scan', integration_time=1)

        print('--> Speckle Measurements <--')
        self.slm2.alpha = 95
        self.slm2.update_phase(self.diffuser_mask, dont_use_mirror=True)
        self.take_picture(name='blue_speckles_alpha=95.cam')

        self.slm2.alpha = 135
        self.slm2.update_phase(self.diffuser_mask, dont_use_mirror=True)
        self.take_picture(name='blue_speckles_alpha=135.cam')
        self.scan(name='red_speckles_alpha=135.scan', integration_time=5)

        print('--> Optimizing <--')
        self.slm2.alpha = 95
        self.slm2.update_phase(self.diffuser_mask, dont_use_mirror=True)
        self.fixing_phase = self.optimize(self.optimize_iterations)

        print('--> Post Measurements <--')
        self.slm2.alpha = 95
        self.slm2.update_phase(self.diffuser_mask, dont_use_mirror=True)
        self.slm1.update_phase(self.fixing_phase)
        self.take_picture(name='blue_after_optimize_alpha=95.cam')
        self.slm2.alpha = 135
        self.slm2.update_phase(self.diffuser_mask, dont_use_mirror=True)
        self.take_picture(name='blue_after_optimize_alpha=135.cam')
        self.scan(name='red_after_optimize_alpha=135', integration_time=5)

    def _init_results_dir(self):
        timestamp = datetime.datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
        dir_path = f"C:\\temp\\{timestamp}"
        os.mkdir(dir_path)
        return dir_path

    def scan(self, name, integration_time):
        start_x = 5.5
        start_y = 9
        x_pixels = 28
        y_pixels = 28
        pixel_size_x = 0.025
        pixel_size_y = 0.025
        saveto_path = os.path.join(self.dir_path, name)

        scanner = PhotonScanner(integration_time, start_x, start_y, x_pixels, y_pixels, pixel_size_x, pixel_size_y,
                                saveto_path=saveto_path)
        scanner.scan()

    def take_picture(self, name, exposure_time=400):
        cam = VimbaCamera(0, exposure_time=exposure_time)
        saveto_path = os.path.join(self.dir_path, name)
        # TODO: make_save image make a label with the exposure time
        cam.save_image(saveto_path)
        cam.close()

    def optimize(self, iterations):
        frame_around_interest_width = 3
        D = frame_around_interest_width

        exposure_time = 1000

        slm_macro_pixels = 20
        sleep_period = 0.1

        # TODO: use active_mask_slice
        # active_mask_slice = np.index_exp[470:770, 570:770]
        active_mask_slice = None

        # TODO: find this from center of mass in picture
        focus_y = 334
        focus_x = 460

        saveto_path = os.path.join(self.dir_path, 'optimization.optimize')

        o = Optimizer(is_simulation=False, slices_of_interest=np.index_exp[focus_y:focus_y + 2, focus_x:focus_x + 2],
                      output_of_interest=np.index_exp[focus_y - D:focus_y + 2 + D, focus_x - D:focus_x + 2 + D],
                      diffuser_mask=self.diffuser_mask,
                      macro_pixels_x_slm=slm_macro_pixels, macro_pixels_y_slm=slm_macro_pixels,
                      sleep_period=sleep_period, exposure_time=exposure_time,
                      active_mask_slice=active_mask_slice, saveto_path=saveto_path)
        g = o.optimize(method=Optimizer.PARTITIONING, iterations=iterations)

        for _ in g:
            pass

        return o.result.slm_phase_grid


if __name__ == "__main__":
    diffuser_path = ''
    oe = OptimizingExperiment(diffuser_path)
    oe.run()
