import matplotlib.pyplot as plt
import numpy as np
import cv2


configs = {
    1: {  # SLM no. 1 with 404nm
        'correction_path': r'F:\SLM-x13138-05\deformation_correction_pattern\CAL_LSH0801946_400nm.bmp',
        'alpha': 215,  # for 404nm, taken from the data sheet
        'geometry': '1272x1024+1913+-30',
        'monitor': 0,  # If using slmpy
        'active_mask_slice': np.index_exp[260:480, 640:740]
    },
    2: {  # SLM no. 2 with 404nm
        'correction_path': r'F:\SLM-x13138-01\deformation_correction_pattern\CAL_LSH0801676_400nm.bmp',
        'alpha': 95,  # for 404nm, taken from the data sheet
        'geometry': '1272x1024+3193+-30',
        'monitor': 2,  # If using slmpy
        'active_mask_slice': np.index_exp[330:550, 340:440]
    },
    3: {  # SLM no. 2 with 808nm
        'correction_path': r'F:\SLM-x13138-01\deformation_correction_pattern\CAL_LSH0801676_700nm.bmp',
        'alpha': 270,  # for 808nm, extrapolated from the data sheet.
        'geometry': '1272x1024+3193+-30',
        'monitor': 2,  # If using slmpy
        'active_mask_slice': np.index_exp[330:550, 340:440]
    }
}

"""
SLM no.2 (01) alphas
wavelength = np.array([400, 410, 420, 430, 440, 450, 460, 470, 480, 488, 490, 500, 510, 520, 530, 532, 540, 550, 560, 570, 580, 590, 600, 610, 620, 630, 633, 640, 650, 660, 670, 680, 690, 700])
alpha = np.array([93, 100, 106, 112, 116, 121, 125, 130, 135, 138, 139, 144, 148, 152, 156, 157, 160, 164, 167, 171, 175, 178, 182, 186, 191, 195, 196, 199, 203, 207, 212, 216, 220, 223])
a, b = np.polyfit(wavelength, alpha, 1)
X = np.linspace(300, 900, 100)
Y = a*X + b
plt.figure()
plt.plot(X, Y, '*')
plt.show(block=False) 
"""

try:
    import opticalsimulator.external.slmpy as slmpy
except TypeError:
    print("Can't use slmpy")


class RealSLMDevice(object):
    def __init__(self, config_num=1, use_slmpy=False):
        # I thought using slmpy would be faster than matplotlib method - but i guess not...
        # You also shouldn't create 2 slms with slmpy - it doesn't work so well...
        self.config_num = config_num
        self.config = configs[config_num]
        self.correction: np.ndarray = plt.imread(self.config['correction_path'])

        self.pixels_y, self.pixels_x = self.correction.shape
        self.phase_grid = np.zeros(self.correction.shape)
        x = np.arange(0, self.pixels_x)
        y = np.arange(0, self.pixels_y)
        self.x_pixel_indexes, self.y_pixel_indexes = np.meshgrid(x, y)
        self.use_slmpy = use_slmpy

        if not self.use_slmpy:
            self.fig = plt.figure(f'SLM{self.config_num}-Figure', frameon=False)
            self.axes = self.fig.add_axes([0., 0., 1., 1., ])
            self.fig.canvas.toolbar.pack_forget()
            self.fig.canvas.manager.window.geometry(self.config['geometry'])
            self.axes.set_axis_off()
            self.image = self.axes.imshow(self.phase_grid, cmap='gray', vmin=0, vmax=255)
            self.fig.canvas.draw()
            self.fig.show()

            self.background = self.fig.canvas.copy_from_bbox(self.axes.bbox)
        else:
            self.slm = slmpy.SLMdisplay(monitor=self.config['monitor'])

        self.normal()

    def save_phase(self, path):
        f = open(path, 'wb')
        np.savez(f, phase_grid=self.phase_grid)
        f.close()

    def load_phase(self, path, should_update=True):
        phase_grid = np.load(path)['phase_grid']
        if should_update:
            self.update_phase(phase_grid)
        return phase_grid

    def update_phase_in_active(self, phase, active_mask_slice=None):
        active_mask_slice = active_mask_slice or self.config['active_mask_slice']

        active_x_pixels = active_mask_slice[1].stop - active_mask_slice[1].start
        active_y_pixels = active_mask_slice[0].stop - active_mask_slice[0].start

        phase_mask = cv2.resize(phase, (active_x_pixels, active_y_pixels), interpolation=cv2.INTER_AREA)
        final_mask = np.zeros(self.correction.shape)
        final_mask[active_mask_slice] = phase_mask
        self.update_phase(final_mask)

    def update_phase(self, phase):
        """" phase between 0-2*pi"""
        if phase.shape != self.correction.shape:
            print(f"Tried to update phase on SLM with wrong shape of {phase.shape}. "
                  f"Reshaping to {self.correction.shape}")
            phase = cv2.resize(phase, (self.correction.shape[1], self.correction.shape[0]),
                               interpolation=cv2.INTER_AREA)
        self.phase_grid = phase
        self.update()

    def update(self):
        # Calculating image to send to the SLM (see data sheet for an example)
        phase = np.mod(self.phase_grid * 255 / (2 * np.pi) + self.correction, 256)
        phase = phase * self.config['alpha'] / 255

        if self.config['alpha'] > 255:
            middle = (self.config['alpha'] + 255) / 2
            phase[np.logical_and((255 < phase), (phase < middle))] = 255
            phase[np.logical_and((middle < phase), (phase < self.config['alpha']))] = 0

        phase = np.uint8(phase)

        if self.use_slmpy:
            self.slm.updateArray(phase)
        else:
            # restore background
            self.fig.canvas.restore_region(self.background)
            self.image.set_data(phase)

            # redraw just the points
            self.axes.draw_artist(self.image)

            # fill in the axes rectangle
            self.fig.canvas.blit(self.axes.bbox)

        plt.pause(0.001)

    def normal(self):
        phase = np.zeros(self.correction.shape)
        self.update_phase(phase)

    def pi_step(self, x):
        phase = np.zeros(self.correction.shape)
        phase[:, x:] = np.pi
        self.update_phase(phase)

    def pi_step_y(self, y):
        phase = np.zeros(self.correction.shape)
        phase[y:, :] = np.pi
        self.update_phase(phase)

    def rand_range(self, min_x=None, max_x=None, min_y=None, max_y=None):
        phase = np.zeros(self.correction.shape)
        min_x = min_x or 0
        min_y = min_y or 0
        max_x = max_x or self.correction.shape[1]
        max_y = max_y or self.correction.shape[0]
        phase[min_y:max_y, min_x:max_x] = 2 * np.pi * np.random.rand(max_y-min_y, max_x-min_x)
        self.update_phase(phase)

    def not_rand_range(self, min_x=None, max_x=None, min_y=None, max_y=None):
        phase = 2 * np.pi * np.random.rand(self.correction.shape[0], self.correction.shape[1])
        min_x = min_x or 0
        min_y = min_y or 0
        max_x = max_x or self.correction.shape[1]
        max_y = max_y or self.correction.shape[0]
        phase[min_y:max_y, min_x:max_x] = 0
        self.update_phase(phase)

    def set_diffuser(self, macro_pixels, active_mask_slice=None):
        active_mask_slice = active_mask_slice or self.config['active_mask_slice']
        orig_mask = 2 * np.pi * np.random.rand(macro_pixels, macro_pixels)

        active_x_pixels = active_mask_slice[1].stop - active_mask_slice[1].start
        active_y_pixels = active_mask_slice[0].stop - active_mask_slice[0].start

        phase_mask = cv2.resize(orig_mask, (active_x_pixels, active_y_pixels), interpolation=cv2.INTER_AREA)
        final_mask = np.zeros(self.correction.shape)
        final_mask[active_mask_slice] = phase_mask
        self.update_phase(final_mask)

    def set_diffuser2(self, sigma):
        """
        Creates a smooth and realistic diffuser phase mask.
        This method is more realistic then the macro-pixel method since macro-pixels approach has
        non-physical discontinuities (jumps) in the phase mask.
        This approach uses something similar to Gerchberg-Saxton algorithm.
        It is base on a code Ohad Lib wrote.
        """
        N_x = self.pixels_x
        N_y = self.pixels_y
        # dx = slm_device.pixel_size_x
        # dy = slm_device.pixel_size_y
        dx = 12.5e-3
        dy = 12.5e-3
        # The spacing between neighboring cells in the frequency grid
        # df_x = 1/(N_x*dx)
        # df_y = 1/(N_y*dy)
        f_x = np.fft.fftshift(np.fft.fftfreq(N_x, dx))
        f_y = np.fft.fftshift(np.fft.fftfreq(N_y, dy))
        f_Xs, f_Ys = np.meshgrid(f_x, f_y)

        # Power spectrum (von Karman) (What?)
        PSD = np.exp(-(f_Xs ** 2 + f_Ys ** 2) / (2 * sigma ** 2))
        PSD[int(N_y / 2), int(N_x / 2)] = 0  # removing the zero freq term
        # print(f_Xs[int(N_y / 2), int(N_x / 2)], f_Ys[int(N_y / 2), int(N_x / 2)])
        rand_spectrum = (np.random.randn(N_y, N_x) + 1j * np.random.randn(N_y, N_x)) * np.sqrt(PSD)
        ifft = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(rand_spectrum), norm='ortho'))
        self.update_phase(np.angle(ifft))

    def set_mirror(self, m, angle=0):
        """
        :param m: amount of pi's in linear tilt
        :param angle: 0 is up, in radians
        :return:
        """
        X = np.linspace(0, m * np.pi, self.correction.shape[1])
        Y = np.linspace(0, m * np.pi, self.correction.shape[0])
        Xs, Ys = np.meshgrid(X, Y)
        phase = np.sin(angle) * Xs + np.cos(angle) * Ys
        self.update_phase(phase)
        return phase

    def set_mirror_in_active(self, m=50, angle=0, active_mask_slice=None):
        active_mask_slice = active_mask_slice or self.config['active_mask_slice']

        X = np.linspace(0, m * np.pi, self.correction.shape[1])
        Y = np.linspace(0, m * np.pi, self.correction.shape[0])
        Xs, Ys = np.meshgrid(X, Y)
        phase = np.sin(angle) * Xs + np.cos(angle) * Ys
        self.update_phase_in_active(phase, active_mask_slice)

