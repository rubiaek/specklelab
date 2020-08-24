import cv2
import time
import glob
import datetime

from pymba.frame import PIXELFORMAT_TO_DTYPE_CHANNELS

from opticalsimulator.elements import *
from opticalsimulator.simulations.ronen.misc_utils import spiral
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

LOGS_DIR = 'C:\\temp'


class CharacterazationResult(object):
    def __init__(self, diffuser_phase_grid=None, pixel_heat_map=None, original_speckle_pattern=None):
        self.diffuser_phase_grid = diffuser_phase_grid
        self.pixel_heat_map = pixel_heat_map
        self.original_speckle_pattern = original_speckle_pattern

    def show(self):
        fig, axes = plt.subplots()
        fig.suptitle('Results Of Characterization')

    def saveto(self, path):
        f = open(path, 'wb')
        np.savez(f,
                 diffuser_phase_grid=self.diffuser_phase_grid,
                 pixel_heat_map=self.pixel_heat_map,
                 original_speckle_pattern=self.original_speckle_pattern)
        f.close()

    def loadfrom(self, path=None):
        if path is None:
            paths = glob.glob(f"{LOGS_DIR}\\*.npz")
            for i, path in enumerate(paths):
                print(f'{i}: {path}')
            choice = int(input('which one?'))
            path = paths[choice]

        f = open(path, 'rb')
        data = np.load(f, allow_pickle=True)

        self.diffuser_phase_grid = data['diffuser_phase_grid']
        self.pixel_heat_map = data['pixel_heat_map']
        self.original_speckle_pattern = data['original_speckle_pattern']
        f.close()


class PixelCharacterizer(object):
    """
        In order to optimize the Optimizer in optimize.py we want to characterize which pixels are actually effective on first SLM.
    """
    MICRO_PIXELS_X = 1272
    MICRO_PIXELS_Y = 1024
    MAG = 60
    MACRO_PIXELS_X_SLM = int(np.round(MICRO_PIXELS_X / MAG))
    MACRO_PIXELS_Y_SLM = int(np.round(MICRO_PIXELS_Y / MAG))
    MACRO_PIXELS_X_DIFFUSER = int(np.round(MICRO_PIXELS_X / MAG))
    MACRO_PIXELS_Y_DIFFUSER = int(np.round(MICRO_PIXELS_Y / MAG))
    FIELD_PIXELS_X = 200
    FIELD_PIXELS_Y = 200
    SLICE_OF_INTEREST = np.index_exp[99:101, 99:101]
    POINTS_FOR_LOCK_IN = 20

    BORDERS = Borders(-0.010, -0.010, 0.010, 0.010)
    WAVELENGTH = 808e-9
    FOCAL_LENGTH = 0.300

    def __init__(self, is_simulation=True, slice_of_interest=None,
                 macro_pixels_x_diffuser=None, macro_pixels_y_diffuser=None,
                 macro_pixels_x_slm=None, macro_pixels_y_slm=None,
                 sleep_period=0.0, exposure_time=1000, run_name='optimizer_result'):
        """
        Some numbers:
        - sigma / macro_pixels: it is important to small enough macro_pixels, so enough of them encounter the beam waist
        """
        self.is_simulation = is_simulation
        self.slice_of_interest = slice_of_interest or self.SLICE_OF_INTEREST
        self.macro_pixels_x_diffuser = macro_pixels_x_diffuser or self.MACRO_PIXELS_X_DIFFUSER
        self.macro_pixels_y_diffuser = macro_pixels_y_diffuser or self.MACRO_PIXELS_Y_DIFFUSER
        self.macro_pixels_x_slm = macro_pixels_x_slm or self.MACRO_PIXELS_X_SLM
        self.macro_pixels_y_slm = macro_pixels_y_slm or self.MACRO_PIXELS_Y_SLM
        self.sleep_period = sleep_period
        self.exposure_time = exposure_time
        self.power_scaling_factor = 1
        self.run_name = run_name

        self.result = CharacterazationResult()

        self.fig, self.pixel_heat_map_ax = plt.subplots()

        if self.is_simulation:
            self.light_source = GaussianLightSource(sigma=0.0035, wavelength=self.WAVELENGTH)
            self.slm = SLMMask(self.BORDERS, pixels_x=self.MICRO_PIXELS_X, pixels_y=self.MICRO_PIXELS_Y)
            self.diffuser = SLMMask(self.BORDERS, pixels_x=self.MICRO_PIXELS_X, pixels_y=self.MICRO_PIXELS_Y)
            self.farfield = FourierLens(f=self.FOCAL_LENGTH)
        else:
            # TODO: some "now_oposite" param
            self.slm = RealSLMDevice(1)
            self.diffuser = RealSLMDevice(2)
            self.camera = VimbaCamera(1, exposure_time=self.exposure_time)  # micro-s

        self._init_diffuser()
        self._show_initial_speckles()

        self.pixel_heat_map = np.zeros([self.macro_pixels_y_slm, self.macro_pixels_x_slm])

    # Preparation functions
    def _init_diffuser(self):
        diffuser_mask = self._generate_diffuser_mask()
        self.diffuser.update_phase(diffuser_mask)
        # This happens only once, so why not...
        time.sleep(self.sleep_period * 3)
        self.result.diffuser_phase_grid = diffuser_mask

    def _generate_diffuser_mask(self):
        phase_mask = 2 * np.pi * np.random.rand(self.macro_pixels_y_diffuser, self.macro_pixels_x_diffuser)
        phase_mask = cv2.resize(phase_mask, (self.MICRO_PIXELS_X, self.MICRO_PIXELS_Y),
                                interpolation=cv2.INTER_AREA)

        # fig, ax = plt.subplots()
        # show_phase_mask(phase_mask, ax, 'diffuser_mask')

        return phase_mask

    def _show_initial_speckles(self):
        if self.is_simulation:
            field = self.simulate_propagation()
            im = self._field_to_powers(field)
        else:
            im = self.camera.get_image()
        fig, ax = plt.subplots()
        self.show_power(ax, im, 'Original Speckle Pattern')
        self.result.original_speckle_pattern = im

    # Optimization functions
    def characterize(self, should_spiral=True):
        try:
            pixel_number = 1
            if should_spiral:
                for i, j in spiral(self.macro_pixels_y_slm, self.macro_pixels_x_slm):
                    print(f'pixel_number: {pixel_number}/{self.macro_pixels_y_slm * self.macro_pixels_x_slm}')
                    start_time = time.time()

                    cos_amplitude = self.get_cos_amplitude(i, j)

                    self.pixel_heat_map[i, j] = cos_amplitude

                    self.update_heat_mask()  # Show on screen. and update result to be saved
                    pixel_number += 1

                    duration = round(time.time() - start_time, 2)
                    print(f'took {duration} seconds')

                    if pixel_number % 100 == 0:
                        self._save_result()

        except Exception:
            pass

        self.update_heat_mask()

    def update_heat_mask(self):
        self.show_power(self.pixel_heat_map_ax, self.pixel_heat_map, 'pixel heat map')
        self.result.pixel_heat_map = self.pixel_heat_map

    def get_cos_amplitude(self, i, j):
        powers = []
        phis = np.linspace(0, 2 * np.pi, self.POINTS_FOR_LOCK_IN)
        phis = phis[:-1]  # Don't need both 0 and 2*pi

        for phi in phis:
            power = self._phi_to_power(phi, i, j)
            powers.append(power)

        amplitude = self.fit_to_cos(phis, powers)

        return amplitude

    def _phi_to_power(self, phi, i, j):
        cur_phase = np.zeros([self.macro_pixels_y_slm, self.macro_pixels_x_slm])
        cur_phase[i, j] = phi

        phase_mask = cv2.resize(cur_phase, (self.MICRO_PIXELS_X, self.MICRO_PIXELS_Y),
                                interpolation=cv2.INTER_AREA)
        self.slm.update_phase(phase_mask)
        time.sleep(self.sleep_period)

        if self.is_simulation:
            field = self.simulate_propagation()
            powers = self._field_to_powers(field)
        else:
            powers = self.camera.get_image()
        power = self.power_at_target(powers)

        return power

    def fit_to_cos(self, phis, powers):
        popt, pcov = curve_fit(self._cos, phis, powers)
        a, w, phi, c = popt

        # TODO: remove me
        fig, ax = plt.subplots()
        ax.plot(phis, powers)
        ax.plot(phis, self._cos(phis, *popt))
        fig.show()

        return a

    def _cos(self, x, a, w, phi, c):
        return a * np.cos(w * x + phi) + c

    def power_at_target(self, powers):
        power = np.sum(powers[self.slice_of_interest].flatten())
        return power

    def _save_result(self):
        timestamp = datetime.datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
        saveto_path = f"{LOGS_DIR}\\{timestamp}_{self.run_name}.npz"
        self.result.saveto(saveto_path)

    # Simulation functions
    def simulate_propagation(self):
        assert self.is_simulation
        assert isinstance(self.slm, SLMMask)
        assert isinstance(self.diffuser, SLMMask)

        # TODO: do this once in init and deep copy each time instead of recreate
        field = create_field_grid_by_light_source(self.BORDERS, self.FIELD_PIXELS_X, self.FIELD_PIXELS_Y,
                                                  self.light_source)
        field = self.slm.prop_through(field)
        field = self.diffuser.prop_through(field)
        field = self.farfield.prop_through(field)
        return field

    def _field_to_powers(self, field):
        return np.abs(field.Es) ** 2

    # Plotting functions
    def show_power(self, ax, im, name='power'):
        ax.clear()
        ax.pcolormesh(im, shading='nearest', vmin=0)
        ax.set_title(name)
        ax.figure.show()
        ax.figure.canvas.flush_events()


if __name__ == '__main__':
    if False:  # Lab
        # This way we have enough of a speckle effect, enough exposure to see them, and the nothing (including DC)
        # isn't over exposed
        diffuser_macro_pixels = 150
        exposure_time = 1000
        slm_macro_pixels = 10
        c = PixelCharacterizer(is_simulation=False, slice_of_interest=np.index_exp[300:302, 300:302],
                               macro_pixels_x_diffuser=diffuser_macro_pixels,
                               macro_pixels_y_diffuser=diffuser_macro_pixels,
                               macro_pixels_x_slm=slm_macro_pixels,
                               macro_pixels_y_slm=slm_macro_pixels,
                               sleep_period=0.45, exposure_time=exposure_time)
        c.characterize()

    else:  # Simulation
        diffuser_macro_pixels = 150
        exposure_time = 1000
        slm_macro_pixels = 20

        c = PixelCharacterizer(is_simulation=True, slice_of_interest=np.index_exp[300:302, 300:302],
                               macro_pixels_x_diffuser=diffuser_macro_pixels,
                               macro_pixels_y_diffuser=diffuser_macro_pixels,
                               macro_pixels_x_slm=slm_macro_pixels,
                               macro_pixels_y_slm=slm_macro_pixels,
                               sleep_period=0.001)
        c.characterize()
    plt.show()
