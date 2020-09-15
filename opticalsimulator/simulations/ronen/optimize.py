import cv2
import time
import glob
import datetime
import traceback
from opticalsimulator.elements import *
from opticalsimulator.simulations.ronen.misc_utils import spiral
import matplotlib.pyplot as plt
import numpy as np

LOGS_DIR = 'C:\\temp'


class OptimizerResult(object):
    def __init__(self, diffuser_phase_grid=None, original_speckle_pattern=None, best_result=None,
                 slm_phase_grid=None, powers=None):
        self.diffuser_phase_grid = diffuser_phase_grid
        self.original_speckle_pattern = original_speckle_pattern
        self.best_result = best_result
        self.slm_phase_grid = slm_phase_grid
        self.powers = powers

    def show(self, show_diffuser=False):
        fig, axes = plt.subplots(2, 2)
        fig.suptitle('Results Of Optimization')

        axes[0, 0].pcolormesh(self.original_speckle_pattern, shading='nearest', vmin=0)
        axes[0, 0].set_title('Original Speckle Pattern')

        axes[0, 1].pcolormesh(self.best_result, shading='nearest', vmin=0)
        axes[0, 1].set_title('Best Result')

        axes[1, 0].imshow(self.slm_phase_grid, cmap='gray', vmin=0, vmax=2 * np.pi)
        axes[1, 0].set_title('final phase grid on SLM')

        axes[1, 1].plot(self.powers)
        axes[1, 1].set_title("Power over Iterations")

        fig.show()
        fig.canvas.flush_events()

        if show_diffuser:
            fig, ax = plt.subplots()
            ax.imshow(self.diffuser_phase_grid, cmap='gray', vmin=0, vmax=2 * np.pi)
            ax.set_title('phase grid on diffuser')
            fig.show()
            fig.canvas.flush_events()

    def saveto(self, path):
        f = open(path, 'wb')
        np.savez(f,
                 diffuser_phase_grid=self.diffuser_phase_grid,
                 original_speckle_pattern=self.original_speckle_pattern,
                 best_result=self.best_result,
                 slm_phase_grid=self.slm_phase_grid,
                 powers=self.powers)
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
        self.original_speckle_pattern = data['original_speckle_pattern']
        self.best_result = data['best_result']
        self.slm_phase_grid = data['slm_phase_grid']
        self.powers = data['powers']
        f.close()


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

    def __init__(self, is_simulation=True, slices_of_interest=None, output_of_interest=None,
                 macro_pixels_x_diffuser=None, macro_pixels_y_diffuser=None,
                 macro_pixels_x_slm=None, macro_pixels_y_slm=None, sleep_period=0.0, exposure_time=1000,
                 active_mask_slice=None, run_name='optimizer_result'):
        """
        Some numbers:
        - sigma / macro_pixels: it is important to small enough macro_pixels, so enough of them encounter the beam waist
        """
        self.is_simulation = is_simulation
        self.slices_of_interest = slices_of_interest or self.SLICES_OF_INTEREST
        if not isinstance(self.slices_of_interest, list):
            self.slices_of_interest = [self.slices_of_interest]

        self.output_of_interest = output_of_interest or self.OUTPUT_OF_INTEREST
        self.macro_pixels_x_diffuser = macro_pixels_x_diffuser or self.MACRO_PIXELS_X_DIFFUSER
        self.macro_pixels_y_diffuser = macro_pixels_y_diffuser or self.MACRO_PIXELS_Y_DIFFUSER
        self.macro_pixels_x_slm = macro_pixels_x_slm or self.MACRO_PIXELS_X_SLM
        self.macro_pixels_y_slm = macro_pixels_y_slm or self.MACRO_PIXELS_Y_SLM
        self.sleep_period = sleep_period
        self.exposure_time = exposure_time
        self.power_scaling_factor = 1
        self.active_mask_slice = active_mask_slice

        self.active_x_pixels = None
        self.active_y_pixels = None
        if self.active_mask_slice:
            self.active_x_pixels = self.active_mask_slice[1].stop - self.active_mask_slice[1].start
            self.active_y_pixels = self.active_mask_slice[0].stop - self.active_mask_slice[0].start

        self.run_name = run_name

        self.result = OptimizerResult()
        self.timestamp = datetime.datetime.now().strftime('%Y_%m_%d_%H_%M_%S')

        self.fig, self.axes = plt.subplots(2, 2)
        self.orig_speckles_ax = self.axes[0, 0]
        self.best_current_full_ax = self.axes[0, 1]
        self.phase_map_ax = self.axes[1, 0]

        self.best_current_zoomed_ax = self.axes[1, 1]

        if self.is_simulation:
            self.light_source = GaussianLightSource(sigma=0.0035, wavelength=self.WAVELENGTH)
            self.slm = SLMMask(self.BORDERS, pixels_x=self.MICRO_PIXELS_X, pixels_y=self.MICRO_PIXELS_Y)
            self.diffuser = SLMMask(self.BORDERS, pixels_x=self.MICRO_PIXELS_X, pixels_y=self.MICRO_PIXELS_Y)
            self.farfield = FourierLens(f=self.FOCAL_LENGTH)
            self.best_full_camera = BasicCamera('Best Current Full', self.best_current_full_ax)
            self.best_zoomed_camera = BasicCamera('Best Current Zoomed', self.best_current_zoomed_ax,
                                                  slice_of_interest=self.output_of_interest)
        else:
            self.slm = RealSLMDevice(1)
            self.diffuser = RealSLMDevice(2)
            self.camera = VimbaCamera(1, exposure_time=self.exposure_time)  # micro-s

        self._get_theoretical()
        self.init_power = None
        self._init_init_power()
        self._init_diffuser(should_save=True)
        # self.show_input_field()
        self.cur_best_slm_phase = np.zeros([self.macro_pixels_y_slm, self.macro_pixels_x_slm])
        self.iter_num = 0

    # Preparation functions
    def _generate_diffuser_mask(self):
        phase_mask = 2 * np.pi * np.random.rand(self.macro_pixels_y_diffuser, self.macro_pixels_x_diffuser)
        phase_mask = cv2.resize(phase_mask, (self.MICRO_PIXELS_X, self.MICRO_PIXELS_Y), interpolation=cv2.INTER_AREA)

        # fig, ax = plt.subplots()
        # show_phase_mask(phase_mask, ax, 'diffuser_mask')

        return phase_mask

    def _init_init_power(self):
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

    def _get_theoretical(self):
        """
        This function assumes the slice_of_interest is in the center of the initial gaussian beam,
        and is called before the diffuser and SLM were initiated.
        Will mostly give false results with real camera, since it usually isn't quite centered...
        """
        powers = self.get_image()
        power = self.power_at_target(powers)

        print(f'Theoretical power: {power}')
        self.theoretical_power = power

    def _init_diffuser(self, should_save=False, force_mask=None):
        if force_mask is not None:
            diffuser_mask = force_mask
        else:
            diffuser_mask = self._generate_diffuser_mask()

        self.diffuser.update_phase(diffuser_mask)
        self.result.diffuser_phase_grid = diffuser_mask

        if should_save:
            im = self.get_image()
            self.result.original_speckle_pattern = im
            self.show_power(self.orig_speckles_ax, im, 'Original Speckle Pattern')

    # Optimization functions
    def optimize(self, method='continuous', iterations: int = 1000):
        powers = [self.init_power]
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

                if self.iter_num % 20 == 0:
                    self.result.powers = powers
                    self._save_result()

                yield powers

        except Exception:
            print('==>ERROR!<==')
            traceback.print_exc()

        self.result.powers = powers
        self._save_result(final=True)
        self.plot_powers(powers)

    def _continuous(self):
        while True:
            for i, j in spiral(self.macro_pixels_y_slm, self.macro_pixels_x_slm):
                # TODO: make this move of new_i more generic for center of beam on SLM
                new_i = (i + 2) % self.macro_pixels_y_slm
                mask_to_play = np.zeros([self.macro_pixels_y_slm, self.macro_pixels_x_slm])
                mask_to_play[new_i, j] = 1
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
        cur_phase = self.cur_best_slm_phase.copy() + phi * mask_to_play

        # phase_mask = cv2.resize(cur_phase, (self.MICRO_PIXELS_X, self.MICRO_PIXELS_Y), interpolation=cv2.INTER_AREA)
        phase_mask = self._resize_to_actual_phase_mask(cur_phase)
        self.slm.update_phase(phase_mask)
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
            else:
                self.show_power(self.best_current_zoomed_ax, powers[self.output_of_interest], 'Best Current Zoomed')

            plt.pause(0.001)
            # print(f'phi: {phi}, power: {power}')

        if is_best and self.iter_num % 30 == 0:  # Takes an extra 0.4 seconds
            if self.is_simulation:
                self.best_full_camera.show(field)
            else:
                self.show_power(self.best_current_full_ax, powers, 'Best Current Full')

            self.show_phase_mask(cur_phase, self.phase_map_ax, 'Current phase mask')
            self.result.best_result = powers
            self.result.slm_phase_grid = cur_phase

        if is_best:
            mx = powers[self.output_of_interest].max()
            if mx > 210:
                print('Halving Exposure time!')
                exp_time = self.camera.get_exposure_time()
                if exp_time * 0.5 > 45:
                    self.camera.set_exposure_time(exp_time * 0.5)
                    self.power_scaling_factor *= 2
                else:
                    print('**At shortest exposure and still saturated... You might want to add an ND to the camera..**')

        return power

    def _resize_to_actual_phase_mask(self, orig_mask):
        if not self.active_mask_slice:
            phase_mask = cv2.resize(orig_mask, (self.MICRO_PIXELS_X, self.MICRO_PIXELS_Y), interpolation=cv2.INTER_AREA)
            return phase_mask
        else:
            phase_mask = cv2.resize(orig_mask, (self.active_x_pixels, self.active_y_pixels), interpolation=cv2.INTER_AREA)
            final_mask = np.zeros((self.MICRO_PIXELS_Y, self.MICRO_PIXELS_X))
            final_mask[self.active_mask_slice] = phase_mask
            return final_mask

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
        saveto_path = f"{LOGS_DIR}\\{self.timestamp}_{self.run_name}.npz{BAK}"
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
        frame_around_interest_width = 3
        D = frame_around_interest_width
        # This way we have enough of a speckle effect, enough exposure to see them, and the nothing (including DC)
        # isn't over exposed
        diffuser_macro_pixels = 40
        exposure_time = 1120
        # slm_macro_pixels = 45  # When only in slice
        slm_macro_pixels = 20
        sleep_period = 0.1
        # active_mask_slice = np.index_exp[470:770, 570:770]
        # active_mask_slice = np.index_exp[440:800, 540:800]
        active_mask_slice = None
        a = 236
        b = 228

        o = Optimizer(is_simulation=False, slices_of_interest=np.index_exp[a:a+2, b:b+2],
                      output_of_interest=np.index_exp[a-D:a+2+D, b-D:b+2+D],
                      macro_pixels_x_diffuser=diffuser_macro_pixels, macro_pixels_y_diffuser=diffuser_macro_pixels,
                      macro_pixels_x_slm=slm_macro_pixels, macro_pixels_y_slm=slm_macro_pixels,
                      sleep_period=sleep_period, exposure_time=exposure_time,
                      active_mask_slice=active_mask_slice, run_name='real3_diffuser_whole20_fixer')
        g = o.optimize(method=Optimizer.PARTITIONING, iterations=1500)

        # path = r"C:\Users\Owner\Google Drive\People\Ronen\results\2020-09-14\speckles2\speckles_try3_4pixels.phase"
        # phase_grid = np.load(path)['phase_grid']
        # o._init_diffuser(True, phase_grid)
        for i in g:
            pass
    else:  # Simulation
        o = Optimizer(is_simulation=True, run_name='temp',
                      macro_pixels_x_slm=20, macro_pixels_y_slm=20,
                      sleep_period=0.001)
        # o.optimize(method=Optimizer.CONTINUOUS, iterations=300)
        o.optimize(method=Optimizer.PARTITIONING, iterations=50)
    plt.show()
