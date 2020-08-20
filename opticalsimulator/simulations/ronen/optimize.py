from opticalsimulator.elements import *
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import cv2
import time


# TODO: make the rectangle show on top the area of interest
# TODO: the best power isn't monotonous which is disturbing. each time i have this bug....


class Optimizer(object):
    MICRO_PIXELS_X = 1272
    MICRO_PIXELS_Y = 1024
    MACRO_PIXELS_X_SLM = int(np.round(MICRO_PIXELS_X / 30))
    MACRO_PIXELS_Y_SLM = int(np.round(MICRO_PIXELS_X / 30))
    MACRO_PIXELS_X_DIFFUSER = int(np.round(MICRO_PIXELS_X / 30))
    MACRO_PIXELS_Y_DIFFUSER = int(np.round(MICRO_PIXELS_Y / 30))
    FIELD_PIXELS_X = 200
    FIELD_PIXELS_Y = 200
    _INTEREST_X = int(FIELD_PIXELS_X / 3)
    _INTEREST_Y = int(FIELD_PIXELS_Y / 3)
    _INTEREST_WIDTH = 3
    _INTEREST_HEIGHT = 3
    SLICE_OF_INTEREST = np.index_exp[_INTEREST_Y:_INTEREST_Y+_INTEREST_HEIGHT, _INTEREST_X:_INTEREST_X+_INTEREST_WIDTH]
    POINTS_FOR_LOCK_IN = 10

    BORDERS = Borders(-0.010, -0.010, 0.010, 0.010)
    WAVELENGTH = 808e-9
    FOCAL_LENGTH = 0.300

    def __init__(self, slice_of_interest=None):
        """
        Some numbers:
        - sigma / macro_pixels: it is important to small enough macro_pixels, so enough of them encounter the beam waist
        """
        self.slice_of_interest = slice_of_interest or self.SLICE_OF_INTEREST

        self.fig, self.axes = plt.subplots(2, 2)
        self.orig_ax = self.axes[0, 0]
        self._add_rectangle(self.orig_ax)
        self.cur_best_ax = self.axes[0, 1]
        self.phase_map_ax = self.axes[1, 0]
        self.current_ax = self.axes[1, 1]
        self._add_rectangle(self.current_ax)
        # self.current_ax.ticklabel_format(axis='both', style='sci', scilimits=(0, 0))

        self.light_source = GaussianLightSource(sigma=0.0035, wavelength=self.WAVELENGTH)
        self.input_camera = BasicCamera('input', self.orig_ax)
        self.slm = SLMMask(self.BORDERS, pixels_x=self.MICRO_PIXELS_X, pixels_y=self.MICRO_PIXELS_Y)
        self.diffuser = SLMMask(self.BORDERS, pixels_x=self.MICRO_PIXELS_X, pixels_y=self.MICRO_PIXELS_Y)
        self.farfield = FourierLens(f=self.FOCAL_LENGTH)
        self.output_camera = BasicCamera('output', self.current_ax)

        self._init_diffuser()
        self.start_field = create_field_grid_by_light_source(self.BORDERS, self.FIELD_PIXELS_X, self.FIELD_PIXELS_Y,
                                                             self.light_source)
        self.input_camera.show(self.start_field)

        self.cur_best_slm_phase = np.zeros([self.MACRO_PIXELS_Y_DIFFUSER, self.MACRO_PIXELS_X_DIFFUSER])

    def _add_rectangle(self, ax):
        rect = patches.Rectangle((self._INTEREST_X - 2, self._INTEREST_Y - 2),
                                 self._INTEREST_WIDTH + 4, self._INTEREST_HEIGHT + 4,
                                 linewidth=1, edgecolor='r', facecolor='none', zorder=100)
        ax.add_patch(rect)

    def _init_diffuser(self):
        diffuser_mask = self.generate_diffuser_mask()
        self.diffuser.update_phase(diffuser_mask)
        self.diffuser.update()

    def optimize(self, method='partitioning', iterations: int = 100):
        if method == 'continious':
            pass
        elif method == 'partitioning':
            for _ in range(iterations):
                mask_to_play = np.random.randint(2, size=(self.MACRO_PIXELS_Y_DIFFUSER, self.MACRO_PIXELS_X_DIFFUSER))
                self.find_best_phase(mask_to_play)

    def find_best_phase(self, mask_to_play):
        powers = []
        phis = np.linspace(0, 2*np.pi, self.POINTS_FOR_LOCK_IN)

        cur_phase = self.cur_best_slm_phase.copy()

        for phi in phis:
            cur_phase[np.where(mask_to_play)] = phi

            phase_mask = cv2.resize(cur_phase, (self.MICRO_PIXELS_X, self.MICRO_PIXELS_Y), interpolation=cv2.INTER_AREA)
            self.slm.update_phase(phase_mask)
            self.slm.update()

            field = self.simulate_propagation()
            power = self.power_at_target(field)
            # print(f'phi: {phi}, power: {power}')
            powers.append(power)

            verbose = False
            if verbose:
                self.output_camera.show(field)
                self.show_phase_mask(cur_phase, self.phase_map_ax, 'current phase mask')
                plt.pause(0.001)
                time.sleep(0.2)

        best_phi = self._get_best_phi(phis, powers)

        # Ugly code duplication...
        cur_phase[np.where(mask_to_play)] = best_phi
        phase_mask = cv2.resize(cur_phase, (self.MICRO_PIXELS_X, self.MICRO_PIXELS_Y), interpolation=cv2.INTER_AREA)
        self.slm.update_phase(phase_mask)
        self.slm.update()

        field = self.simulate_propagation()
        power = self.power_at_target(field)

        self.output_camera.show(field)
        self.show_phase_mask(cur_phase, self.phase_map_ax, 'current phase mask')
        plt.pause(0.001)

        old_max_power = np.max(powers)
        if old_max_power > power:
            best_phi = phis[np.where(np.array(powers) == old_max_power)][0]

        print(f'best power: {max(old_max_power, power)}')

        self.cur_best_slm_phase[np.where(mask_to_play)] = best_phi

    def _get_best_phi(self, phis, powers, plot_cos=False):

        # "Lock in"
        C1 = powers * np.cos(phis)
        C = np.sum(C1)
        S1 = powers * np.sin(phis)
        S = np.sum(S1)
        A = C + 1j*S
        best_phi = np.angle(A)
        if best_phi < 0:
            best_phi += 2*np.pi

        if plot_cos:
            fig, ax = plt.subplots()
            ax.plot(phis, powers, '*')
            ax.axvline(x=best_phi, linestyle='--')

        return best_phi

    def simulate_propagation(self):
        # TODO: do this once in init and deep copy each time instead of recreate
        field = create_field_grid_by_light_source(self.BORDERS, self.FIELD_PIXELS_X, self.FIELD_PIXELS_Y,
                                                  self.light_source)
        field = self.slm.prop_through(field)
        field = self.diffuser.prop_through(field)
        field = self.farfield.prop_through(field)
        return field

    def generate_diffuser_mask(self):
        phase_mask = 2 * np.pi * np.random.rand(self.MACRO_PIXELS_Y_DIFFUSER, self.MACRO_PIXELS_X_DIFFUSER)
        # phase_mask = np.array(Image.fromarray(phase_mask).resize([micro_pixels_y, micro_pixels_x]))
        phase_mask = cv2.resize(phase_mask, (self.MICRO_PIXELS_X, self.MICRO_PIXELS_Y), interpolation=cv2.INTER_AREA)

        # fig, ax = plt.subplots()
        # show_phase_mask(phase_mask, ax, 'diffuser_mask')

        return phase_mask

    @staticmethod
    def show_phase_mask(phase_mask, ax, title='phase mask'):
        ax.imshow(phase_mask, cmap='gray', vmin=0, vmax=2 * np.pi)
        ax.set_title(title)

    def power_at_target(self, field):
        power = np.sum(np.abs(field.Es[self.slice_of_interest]).flatten())
        return power


if __name__ == '__main__':
    o = Optimizer()
    o.optimize()
    plt.show()
