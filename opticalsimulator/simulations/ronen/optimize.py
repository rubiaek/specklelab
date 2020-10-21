import time
import datetime
import traceback
from opticalsimulator.elements import *
from opticalsimulator.results import OptimizerResult
from opticalsimulator.simulations.ronen.misc_utils import spiral
import matplotlib.pyplot as plt
import numpy as np
import cv2

LOGS_DIR = 'C:\\temp'


class Optimizer(object):
    """
        This optimizer can work both in lab and in simulation!
        It assumes this configuration: Beam->SLM1-4f-SLM2-2f->camera.
        We use SLM2 as a diffuser, and try optimizing algorithms to use SLM1 to fix the diffusion.
        At the beginning we see a speckle pattern, and we try to get to a small spot.
        The results are saved using the OptimizerResult object.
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
    SLICES_OF_INTEREST = [np.index_exp[99:101, 99:101]]
    OUTPUT_OF_INTEREST = np.index_exp[97:105, 97:105]
    POINTS_FOR_LOCK_IN = 8

    BORDERS = Borders(-0.010, -0.010, 0.010, 0.010)
    WAVELENGTH = 808e-9
    FOCAL_LENGTH = 0.300

    PARTITIONING = 'partitioning'
    CONTINUOUS = 'continuous'

    def __init__(self, is_simulation=True, slices_of_interest=None,
                 macro_pixels_x_diffuser=None, macro_pixels_y_diffuser=None, diffuser_mask=None,
                 macro_pixels_x_slm=None, macro_pixels_y_slm=None, sleep_period=0.0,
                 exposure_time=1000,
                 run_name='optimizer_result', saveto_path=None):

        self.is_simulation = is_simulation
        self.slices_of_interest = slices_of_interest or self.SLICES_OF_INTEREST
        if not isinstance(self.slices_of_interest, list):
            self.slices_of_interest = [self.slices_of_interest]

        self.macro_pixels_x_diffuser = macro_pixels_x_diffuser or self.MACRO_PIXELS_X_DIFFUSER
        self.macro_pixels_y_diffuser = macro_pixels_y_diffuser or self.MACRO_PIXELS_Y_DIFFUSER
        self.diffuser_mask = diffuser_mask
        self.macro_pixels_x_slm = macro_pixels_x_slm or self.MACRO_PIXELS_X_SLM
        self.macro_pixels_y_slm = macro_pixels_y_slm or self.MACRO_PIXELS_Y_SLM
        self.sleep_period = sleep_period
        self.exposure_time = exposure_time
        self.power_scaling_factor = 1

        self.run_name = run_name
        self.saveto_path = saveto_path

        self.result = OptimizerResult()
        self.timestamp = datetime.datetime.now().strftime('%Y_%m_%d_%H_%M_%S')

        if self.is_simulation:
            self.fig, self.axes = plt.subplots(2, 2)
            self.orig_speckles_ax = self.axes[0, 0]
            self.best_current_full_ax = self.axes[0, 1]
            self.phase_map_ax = self.axes[1, 0]

            self.best_current_zoomed_ax = self.axes[1, 1]

            self.light_source = GaussianLightSource(sigma=0.0035, wavelength=self.WAVELENGTH)
            self.slm = SLMMask(self.BORDERS, pixels_x=self.MICRO_PIXELS_X, pixels_y=self.MICRO_PIXELS_Y)
            self.diffuser = SLMMask(self.BORDERS, pixels_x=self.MICRO_PIXELS_X, pixels_y=self.MICRO_PIXELS_Y)
            self.farfield = FourierLens(f=self.FOCAL_LENGTH)
            self.best_full_camera = BasicCamera('Best Current Full', self.best_current_full_ax)
        else:
            self.slm = RealSLMDevice(1)
            self.diffuser = RealSLMDevice(2, use_mirror=True)
            self.camera = VimbaCamera(0, exposure_time=self.exposure_time)  # micro-s

        # self._init_init_power()
        # self.show_input_field()

        self._init_diffuser(should_save=True, force_mask=self.diffuser_mask)
        self.cur_best_slm_phase = np.zeros([self.macro_pixels_y_slm, self.macro_pixels_x_slm])
        self.iter_num = 0

    # Preparation functions
    def _generate_diffuser_mask(self):
        phase_mask = 2 * np.pi * np.random.rand(self.macro_pixels_y_diffuser, self.macro_pixels_x_diffuser)
        return phase_mask

    def _init_init_power(self):
        if self.diffuser_mask:
            print("Not checking initial power because specific diffuser given")
            self.init_power = 0
            return

        print('Checking Mean initial power')
        N = 8
        powers = []
        for i in range(N):
            self._init_diffuser(should_save=False)
            im = self.get_image()
            self.show_power(self.orig_speckles_ax, im, 'Original Speckle Pattern')
            power = self.power_at_target(im)
            print(f'Power before optimization: {power}')
            powers.append(power)

        self.init_power = np.mean(powers[1:])  # Weird thing happens with first...
        print(f'Mean power before optimization: {self.init_power}')

    def _init_diffuser(self, should_save=False, force_mask=None):
        if force_mask is not None:
            diffuser_mask = force_mask
        else:
            diffuser_mask = self._generate_diffuser_mask()

        self.diffuser.update_phase_in_active(diffuser_mask)
        self.result.diffuser_phase_grid = diffuser_mask

        if should_save:
            plt.pause(0.1)
            im = self.get_image()
            self.result.original_speckle_pattern = im

            if self.is_simulation:
                self.show_power(self.orig_speckles_ax, im, 'Original Speckle Pattern')

    # Optimization functions
    def optimize(self, method='continuous', iterations: int = 1000):
        powers = [0]
        try:
            if method == self.PARTITIONING:
                mask_generator = self._partitioning()
            elif method == self.CONTINUOUS:
                mask_generator = self._continuous()
            else:
                raise NotImplemented()

            for i in range(iterations):
                mask_to_play = next(mask_generator)
                self.iter_num = i
                start_time = time.time()
                print(f'\niteration: {i}')
                power = self.find_best_phase(mask_to_play)
                powers.append(power)
                duration = round(time.time()-start_time, 2)
                print(f'took {duration} seconds')

                self.result.powers = powers
                self._save_result()

                yield powers

        except Exception:
            print('==>ERROR!<==')
            traceback.print_exc()

        self.result.powers = powers
        self._save_result(final=True)
        # self.plot_powers(powers)

    def _continuous(self):
        while True:
            for i, j in spiral(self.macro_pixels_y_slm, self.macro_pixels_x_slm):
                # new_i = (i + 2) % self.macro_pixels_y_slm
                mask_to_play = np.zeros([self.macro_pixels_y_slm, self.macro_pixels_x_slm])
                mask_to_play[i, j] = 1
                yield mask_to_play

    def _partitioning(self):
        while True:
            mask_to_play = np.random.randint(2, size=(self.macro_pixels_y_slm, self.macro_pixels_x_slm))
            yield mask_to_play

    def find_best_phase(self, mask_to_play):
        powers = []
        phis = np.linspace(0, 2 * np.pi, self.POINTS_FOR_LOCK_IN)
        phis = phis[:-1]  # Don't need both 0 and 2*pi

        for phi in phis:
            power = self._phi_to_power(phi, mask_to_play)
            powers.append(power)

        best_phi = self._get_best_phi(phis, powers)

        power = self._phi_to_power(best_phi, mask_to_play, is_best=True)

        old_max_power = np.max(powers)
        if old_max_power > power:
            best_phi = phis[np.where(np.array(powers) == old_max_power)][0]
            # print(f'=>now<=. best phi was {best_phi}')

        best_power = max(old_max_power, power)
        # Scaling factor comes from changing of exposure time
        print(f'best power: {best_power * self.power_scaling_factor}')

        self.cur_best_slm_phase += best_phi * mask_to_play
        self.cur_best_slm_phase = np.mod(self.cur_best_slm_phase, 2 * np.pi)

        return best_power * self.power_scaling_factor

    def _phi_to_power(self, phi, mask_to_play, is_best=False):
        phase_mask = self.cur_best_slm_phase.copy() + phi * mask_to_play

        self.slm.update_phase_in_active(phase_mask)

        time.sleep(self.sleep_period)

        if self.is_simulation:
            field = self.simulate_propagation()
            powers = self._field_to_powers(field)
        else:
            powers = self.camera.get_image()
        power = self.power_at_target(powers)

        if is_best and self.iter_num % 10 == 0:  # Takes an extra 0.2 seconds
            if self.is_simulation:
                self.best_zoomed_camera.show(field)

                plt.pause(0.001)
                # print(f'phi: {phi}, power: {power}')

        if is_best and self.iter_num % 30 == 0:  # Takes an extra 0.4 seconds
            if self.is_simulation:
                self.best_full_camera.show(field)

                self.show_phase_mask(phase_mask, self.phase_map_ax, 'Current phase mask')

        if is_best:
            self.result.best_result = powers
            self.result.slm_phase_grid = phase_mask

            mx = powers[self.slices_of_interest[0]].max()
            if mx > 220:
                print('Halving Exposure time!')
                exp_time = self.camera.get_exposure_time()
                if exp_time * 0.5 > 45:
                    self.camera.set_exposure_time(exp_time * 0.5)
                    self.power_scaling_factor *= 2
                else:
                    print('**At shortest exposure and still saturated... You might want to add an ND to the camera..**')

        return power

    def _get_best_phi(self, phis, powers, plot_cos=False):
        # "Lock in"
        C1 = powers * np.cos(phis)
        C = np.sum(C1)
        S1 = powers * np.sin(phis)
        S = np.sum(S1)
        A = C + 1j * S
        best_phi = np.angle(A)
        if best_phi < 0:
            best_phi += 2 * np.pi

        if plot_cos:
            fig, ax = plt.subplots()
            ax.plot(phis, powers, '*')
            ax.axvline(x=best_phi, linestyle='--')

        return best_phi

    def get_image(self):
        if self.is_simulation:
            field = self.simulate_propagation()
            im = self._field_to_powers(field)
        else:
            im = self.camera.get_image()
        return im

    def power_at_target(self, powers):
        power = 0
        for sl in self.slices_of_interest:
            power += np.sum(powers[sl].flatten())
        return power

    def _save_result(self, final=False):
        BAK = '' if final else '.BAK'
        saveto_path = self.saveto_path or f"{LOGS_DIR}\\{self.timestamp}_{self.run_name}{BAK}.optimizer"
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
    @staticmethod
    def show_phase_mask(phase_mask, ax, title='Phase Mask'):
        ax.clear()
        ax.set_title(title)
        ax.imshow(phase_mask, cmap='gray', vmin=0, vmax=2 * np.pi)
        ax.figure.show()
        ax.figure.canvas.flush_events()

    def plot_powers(self, powers):
        fig, ax = plt.subplots()
        ax.set_title("Power over Iterations")
        ax.plot(powers)
        if self.is_simulation:
            # When not simulation - it won't really work...
            ax.axhline(y=self.theoretical_power, linestyle='--')
        fig.show()

    def show_power(self, ax, im, name='power'):
        ax.clear()
        ax.pcolormesh(im, shading='nearest', vmin=0)
        ax.set_title(name)
        ax.figure.show()
        ax.figure.canvas.flush_events()

    def show_input_field(self):
        fig, ax = plt.subplots()
        cam = BasicCamera('input beam', ax)
        start_field = create_field_grid_by_light_source(self.BORDERS, self.FIELD_PIXELS_X, self.FIELD_PIXELS_Y,
                                                        self.light_source)
        cam.show(start_field)


if __name__ == '__main__':
    if True:  # Lab
        exposure_time = 500
        diffuser_macro_pixels = 5
        slm_macro_pixels = 20

        sleep_period = 0.1
        a = 334
        b = 460

        path = r"C:\temp\6.clouds"  # (cn2=1e-15, L=1500)
        diffuser_mask = np.load(path)['diffuser']
        # diffuser_mask = None

        o = Optimizer(is_simulation=False, slices_of_interest=np.index_exp[a:a+2, b:b+2],
                      macro_pixels_x_diffuser=diffuser_macro_pixels, macro_pixels_y_diffuser=diffuser_macro_pixels,
                      diffuser_mask=diffuser_mask,
                      macro_pixels_x_slm=slm_macro_pixels, macro_pixels_y_slm=slm_macro_pixels,
                      sleep_period=sleep_period, exposure_time=exposure_time,
                      run_name='kolmogorov_fixer', saveto_path=r'C:\Users\Owner\Google Drive\People\Ronen\results\temp\cn=1e-16,L=1e3.optimizer')
        g = o.optimize(method=Optimizer.PARTITIONING, iterations=(slm_macro_pixels**2)*3)

        for i in g:
            if i == 5:  # Just so there will be lines of code to break from while debugging
                pass
    else:  # Simulation
        o = Optimizer(is_simulation=True, run_name='temp',
                      macro_pixels_x_slm=20, macro_pixels_y_slm=20,
                      sleep_period=0.001)
        # o.optimize(method=Optimizer.CONTINUOUS, iterations=300)
        o.optimize(method=Optimizer.PARTITIONING, iterations=50)
    plt.show()
