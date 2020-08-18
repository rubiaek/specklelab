import matplotlib.pyplot as plt
import numpy as np

configs = {1: {  # SLM no. 1 with 404nm
    'correction_path': r'F:\SLM-x13138-05\deformation_correction_pattern\CAL_LSH0801946_400nm.bmp',
    'alpha': 215,  # for 404nm, taken from the data sheet
    'geometry': '1272x1024+1913+-30'
},
            2: {  # SLM no. 2 with 404nm
    'correction_path': r'F:\SLM-x13138-01\deformation_correction_pattern\CAL_LSH0801676_400nm.bmp',
    'alpha': 95,  # for 404nm, taken from the data sheet
    'geometry': '1272x1024+3193+-30'
}
}


class RealSLMDevice(object):
    def __init__(self, config_num=1):
        self.config_num = config_num
        self.correction: np.ndarray = plt.imread(configs[self.config_num]['correction_path'])

        self.pixels_y, self.pixels_x = self.correction.shape
        self.phase_grid = np.zeros(self.correction.shape)
        x = np.arange(0, self.pixels_x)
        y = np.arange(0, self.pixels_y)
        self.x_pixel_indexes, self.y_pixel_indexes = np.meshgrid(x, y)

        # TODO: Add sizes of pixel

        self.fig = plt.figure(f'SLM{self.config_num}-Figure', frameon=False)
        self.axes = self.fig.add_axes([0., 0., 1., 1., ])
        self.fig.canvas.toolbar.pack_forget()
        self.fig.canvas.manager.window.geometry(configs[self.config_num]['geometry'])
        self.axes.set_axis_off()
        self.update_phase(0)

    def update_phase(self, phase):
        """" phase between 0-2*pi"""
        self.phase_grid = phase
        self.update()

    def update(self):
        # Calculating image to send to the SLM (see data sheet for an example)
        phase = np.mod(self.phase_grid * 255 / (2 * np.pi) + self.correction, 256)
        phase = phase * configs[self.config_num]['alpha'] / 255
        phase = np.uint8(phase)
        self.axes.clear()
        self.axes.imshow(phase, cmap='gray', vmin=0, vmax=255)
        self.fig.show()
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
