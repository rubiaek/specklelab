import wx
import threading
import numpy as np 
import matplotlib.pyplot as plt 

from opticalsimulator.elements.general import Borders, FieldGrid, OpticalDevice


configs = {1: {
    'monitor_num' : 0,
    'correction_path' : r'F:\SLM-x13138-05\deformation_correction_pattern\CAL_LSH0801946_400nm.bmp',
    'alpha' : 215,    # for 404nm, taken from the data sheet 
    'geometry' : '1272x1024+1913+-30'
}}


class RealSLMDevice(OpticalDevice):
    def __init__(self, config_num=1):
        self.config_num = config_num
        self.correction = plt.imread(configs[self.config_num]['correction_path'])

        self.fig = plt.figure(frameon=False)
        self.axes = self.fig.add_axes([0., 0., 1., 1.,])
        self.fig.canvas.toolbar.pack_forget()
        self.fig.canvas.manager.window.geometry(configs[self.config_num]['geometry'])
        self.axes.set_axis_off()
        self.update_phase(0)
        
    def update_phase(self, phase):
        ''' phase between 0-2*pi'''
        # Calculating image to send to the SLM (see data sheet for an example)
        phase = np.mod(phase*255/(2*np.pi)+self.correction, 256)
        phase = phase*configs[self.config_num]['alpha']/255
        phase = np.uint8(phase)
        self.axes.clear()
        self.axes.imshow(phase, cmap='gray', vmin=0, vmax=255)
        self.fig.show()
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
