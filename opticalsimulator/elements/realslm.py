import wx
import threading
import numpy as np 
import matplotlib.pyplot as plt 

from opticalsimulator.elements.general import Borders, FieldGrid, OpticalDevice
from opticalsimulator.elements._slmpy import SLMdisplay 
# slmpy has some stupid bugs: Because it uses WX in a different thread, each time you exit you get an error. 
#                             You can only open one SLM per script. (Also if you .close() it) 

configs = {1: {
    'monitor_num' : 0,
    'correction_path' : r'F:\SLM-x13138-05\deformation_correction_pattern\CAL_LSH0801946_400nm.bmp',
    'alpha' : 215    # for 404nm, taken from the data sheet 
}}

class RealSLMDevice(OpticalDevice):
    def __init__(self, config_num=1):
        self.config_num = config_num
        self.correction = plt.imread(configs[self.config_num]['correction_path'])
        self.slm = SLMdisplay(configs[self.config_num]['monitor_num'], isImageLock=False)
        self.slm.updateArray(self.correction)

    def update_phase(self, phase):
        ''' phase between 0-2*pi'''
        alpha=215 # 
        
        # Calculating image to send to the SLM (see data sheet for an example)
        phase = np.mod(phase*255/(2*np.pi)+self.correction, 256)
        phase = phase*configs[self.config_num]['alpha']/255
        phase = np.uint8(phase)
        self.slm.updateArray(phase)



# Using MPL
fig = plt.figure(frameon=False)
axes = fig.add_axes([0., 0., 1., 1.,])

fig.canvas.toolbar.pack_forget()
fig.canvas.manager.window.geometry('1280x1024+1912+-30')
correction = plt.imread(r'F:\SLM-x13138-05\deformation_correction_pattern\CAL_LSH0801946_400nm.bmp')
phase = np.zeros(correction.shape)
phase = np.mod(phase*255/(2*np.pi)+correction, 256)
phase = phase*215/255
phase = np.uint8(phase)
axes.set_axis_off()
axes.imshow(phase, cmap='gray', vmin=0, vmax=255)
fig.show()

# mpl.rcParams['toolbar'] = 'None' 
# fig, axes = fig, ax = plt.subplots()
# fig.canvas.toolbar.pack_forget()
# fig.canvas.manager.window
# NOT WORK fig.canvas.window().statusBar().setVisible(False) # Remove status bar (bottom bar)
# fig.canvas.manager.window.setGeometry(50,100,640, 545)
# fig.canvas.manager.full_screen_toggle()
# ax.axis("off")

# Using TK? 
# import tkinter
# root = tkinter.Tk()
# root.geometry('1272x1024+1920+-30')
# Seems to be hard to control every pixel...
