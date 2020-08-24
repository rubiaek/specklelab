import matplotlib.pyplot as plt
import numpy as np

configs = {
    1: {  # SLM no. 1 with 404nm
        'correction_path': r'F:\SLM-x13138-05\deformation_correction_pattern\CAL_LSH0801946_400nm.bmp',
        'alpha': 215,  # for 404nm, taken from the data sheet
        'geometry': '1272x1024+1913+-30'},
    2: {  # SLM no. 2 with 404nm
        'correction_path': r'F:\SLM-x13138-01\deformation_correction_pattern\CAL_LSH0801676_400nm.bmp',
        'alpha': 95,  # for 404nm, taken from the data sheet
        'geometry': '1272x1024+3193+-30'},
    3: {  # SLM no. 2 with 808nm
        'correction_path': r'F:\SLM-x13138-01\deformation_correction_pattern\CAL_LSH0801676_700nm.bmp',
        'alpha': 270,  # for 808nm, extrapulated from the data sheet.
        'geometry': '1272x1024+3193+-30'
    }
}

"""
SLM no.2 (01) alphas
wavelength = np.array([400, 410, 420, 430, 440, 450, 460, 470, 480, 488, 490, 500, 510, 520, 530, 532, 540, 550, 560, 570, 580, 590, 600, 610, 620, 630, 633, 640, 650, 660, 670, 680, 690, 700])
alpha = np.array([93, 100, 106, 112, 116, 121, 125, 130, 135, 138, 139, 144, 148, 152, 156, 157, 160, 164, 167, 171, 175, 178, 182, 186, 191, 195, 196, 199, 203, 207, 212, 216, 220, 223])
a, b = np.polyfit(wavelength, alpha, 1)
X = np.linspace(300, 900, 100)
Y = a*X + b
plt.plot(X, Y)
plt.show(block=False) 
"""


class RealSLMDevice(object):
    def __init__(self, config_num=1):
        self.config_num = config_num
        self.config = configs[config_num]
        self.correction: np.ndarray = plt.imread(self.config['correction_path'])

        self.pixels_y, self.pixels_x = self.correction.shape
        self.phase_grid = np.zeros(self.correction.shape)
        x = np.arange(0, self.pixels_x)
        y = np.arange(0, self.pixels_y)
        self.x_pixel_indexes, self.y_pixel_indexes = np.meshgrid(x, y)

        # TODO: Add sizes of pixel

        self.fig = plt.figure(f'SLM{self.config_num}-Figure', frameon=False)
        self.axes = self.fig.add_axes([0., 0., 1., 1., ])
        self.fig.canvas.toolbar.pack_forget()
        self.fig.canvas.manager.window.geometry(self.config['geometry'])
        self.axes.set_axis_off()
        self.update_phase(0)

    def update_phase(self, phase):
        """" phase between 0-2*pi"""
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
        self.axes.clear()
        self.axes.imshow(phase, cmap='gray', vmin=0, vmax=255)
        self.fig.show()
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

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
