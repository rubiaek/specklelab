import os
import shutil
import datetime
import numpy as np
import matplotlib.pyplot as plt

from opticalsimulator.elements.realslm import RealSLMDevice
from opticalsimulator.elements.realcamera import VimbaCamera
from opticalsimulator.simulations.ronen.optimize import Optimizer
from opticalsimulator.simulations.ronen.photon_scan import PhotonScanner


class OptimizingExperiment(object):
    def __init__(self, diffuser_path, optimize_iterations=200):

        self.diffuser_path = diffuser_path
        self.optimize_iterations = optimize_iterations
        self.diffuser_mask_A = np.load(diffuser_path)['diffuser']
        self.fixing_phase = None

        self.slm1 = None
        self.slm2 = None
        self._init_slms()

        self.fig, self.axes = plt.subplots(3, 2)
        self.blue_orig = None
        self.blue_speckles = None
        self.blue_fixed = None
        self.red_orig = None
        self.red_speckles = None
        self.red_fixed = None

        self.dir_path = self._init_results_dir()
        shutil.copyfile(self.diffuser_path, os.path.join(self.dir_path, 'diffuser.diffuser'))

    def run(self):
        print('--> Pre measurments <--')
        self.slm2.alpha = 95
        self.slm2.normal()
        self.blue_orig = self.take_picture(name='blue_before.cam')
        imax = self.axes[0, 1].imshow(self.blue_orig)
        self.fig.colorbar(imax, ax=self.axes[0, 1])

        self.slm2.alpha = 135
        self.slm2.update()
        scanner1 = self.scan(name='red_before.scan', integration_time=1, quick=True)
        scanner1.plot_coincidence('Before', self.axes[0, 0])

        print('--> Speckle Measurements <--')
        self.slm2.alpha = 95
        self.slm2.update_phase_in_active(self.diffuser_mask_A)
        self.take_picture(name='blue_speckles_alpha=95.cam')

        self.slm2.alpha = 135
        self.slm2.update()
        self.take_picture(name='blue_speckles_alpha=135.cam')
        self.scan(name='red_speckles_alpha=135.scan', integration_time=1, quick=False)

        print('--> Getting Fixer Phase <--')
        self.slm2.alpha = 95
        self.slm2.update()
        self.fixing_phase = self.get_fixing_phase()

        print('--> Post Measurements <--')
        self.slm2.alpha = 95
        self.slm2.update()
        self.slm1.update_phase_in_active(self.fixing_phase)
        self.take_picture(name='blue_after_optimize_alpha=95.cam')
        self.slm2.alpha = 135
        self.slm2.update()
        self.take_picture(name='blue_after_optimize_alpha=135.cam')
        self.scan(name='red_after_optimize_alpha=135.scan', integration_time=1, quick=False)

    def _init_results_dir(self):
        timestamp = datetime.datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
        dir_path = f"C:\\temp\\{timestamp}"
        os.mkdir(dir_path)
        print(f"Results will be saved in Here: {dir_path}")
        return dir_path

    def _init_slms(self):
        self.slm1 = RealSLMDevice(1)
        self.slm2 = RealSLMDevice(2, use_mirror=True)

    def close_slms(self):
        self.slm1.close()
        self.slm2.close()

    def scan(self, name, integration_time, quick=False):
        start_x = 5.5
        start_y = 9
        x_pixels = 28
        y_pixels = 28
        pixel_size_x = 0.025
        pixel_size_y = 0.025

        if quick:
            x_pixels = 14
            y_pixels = 14
            pixel_size_x = 0.05
            pixel_size_y = 0.05

        saveto_path = os.path.join(self.dir_path, name)

        scanner = PhotonScanner(integration_time, start_x, start_y, x_pixels, y_pixels, pixel_size_x, pixel_size_y,
                                saveto_path=saveto_path)
        scanner.scan()
        return scanner

    def take_picture(self, name, exposure_time=150):
        cam = VimbaCamera(0, exposure_time=exposure_time)
        saveto_path = os.path.join(self.dir_path, name)
        # TODO: make_save image make a label with the exposure time
        im = cam.save_image(saveto_path)
        cam.close()
        return im

    def get_fixing_phase(self, do_optimize=False):
        if do_optimize:
            return self.optimize()
        else:
            # Flipping because SLMs stand opposite each other
            return 2*np.pi - np.fliplr(self.diffuser_mask_A)

    def optimize(self):
        print("Optimizing...")
        frame_around_interest_width = 3
        D = frame_around_interest_width

        exposure_time = 1000

        slm_macro_pixels = 20
        sleep_period = 0.1

        active_mask_slice = np.index_exp[240:510, 630:780]

        # TODO: find this from center of mass in picture
        focus_y = 335
        focus_x = 461

        saveto_path = os.path.join(self.dir_path, 'optimization.optimize')

        o = Optimizer(is_simulation=False, slices_of_interest=np.index_exp[focus_y:focus_y + 2, focus_x:focus_x + 2],
                      output_of_interest=np.index_exp[focus_y - D:focus_y + 2 + D, focus_x - D:focus_x + 2 + D],
                      diffuser_mask=self.diffuser_mask,
                      macro_pixels_x_slm=slm_macro_pixels, macro_pixels_y_slm=slm_macro_pixels,
                      sleep_period=sleep_period, exposure_time=exposure_time,
                      active_mask_slice=active_mask_slice, saveto_path=saveto_path)
        g = o.optimize(method=Optimizer.PARTITIONING, iterations=self.optimize_iterations)

        for _ in g:
            pass

        o.slm.close()
        o.diffuser.close()
        plt.close(o.fig)

        return o.result.slm_phase_grid


if __name__ == "__main__":
    diffuser_path = 'C:\\temp\\1.diffuser'
    oe = OptimizingExperiment(diffuser_path)
    oe.run()
