from opticalsimulator.elements import *
import matplotlib.pyplot as plt
import numpy as np
import cv2


class Optimizer(object):
    MICRO_PIXELS_X = 1272
    MICRO_PIXELS_Y = 1024
    MACRO_PIXELS_X_SLM = int(np.round(MICRO_PIXELS_X / 30))
    MACRO_PIXELS_Y_SLM = int(np.round(MICRO_PIXELS_X / 30))
    MACRO_PIXELS_X_DIFFUSER = int(np.round(MICRO_PIXELS_X / 30))
    MACRO_PIXELS_Y_DIFFUSER = int(np.round(MICRO_PIXELS_Y / 30))
    FIELD_PIXELS_X = 300
    FIELD_PIXELS_Y = 300

    BORDERS = Borders(-0.010, -0.010, 0.010, 0.010)
    WAVELENGTH = 808e-9
    FOCAL_LENGTH = 0.300

    def __init__(self):
        """
        Some numbers:
        - sigma / macro_pixels: it is important to small enough macro_pixels, so enough of them encounter the beam waist
        """
        self.fig, self.axes = plt.subplots(2, 2)
        self.orig_ax = self.axes[0, 0]
        self.cur_best_ax = self.axes[0, 1]
        self.phase_map_ax = self.axes[1, 0]
        self.current_ax = self.axes[1, 1]
        # self.current_ax.ticklabel_format(axis='both', style='sci', scilimits=(0, 0))

        self.light_source = GaussianLightSource(sigma=0.0035, wavelength=self.WAVELENGTH)
        self.input_camera = BasicCamera('input', self.orig_ax)
        self.slm = SLMMask(self.BORDERS, pixels_x=self.MICRO_PIXELS_X, pixels_y=self.MICRO_PIXELS_Y)
        self.diffuser = SLMMask(self.BORDERS, pixels_x=self.MICRO_PIXELS_X, pixels_y=self.MICRO_PIXELS_Y)
        self.farfield = FourierLens(wavelength=self.WAVELENGTH, f=self.FOCAL_LENGTH)
        self.output_camera = BasicCamera('output', self.current_ax)

        self._init_diffuser()
        self.start_field = create_field_grid_by_light_source(self.BORDERS, self.FIELD_PIXELS_X, self.FIELD_PIXELS_Y,
                                                             self.light_source)
        self.input_camera.show(self.start_field)

    def _init_diffuser(self):
        diffuser_mask = self.generate_diffuser_mask()
        self.diffuser.update_phase(diffuser_mask)
        self.diffuser.update()

    def optimize(self):
        field = self.simulate_propagation()
        self.output_camera.show(field)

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


if __name__ == '__main__':
    o = Optimizer()
    o.optimize()
    plt.show()
