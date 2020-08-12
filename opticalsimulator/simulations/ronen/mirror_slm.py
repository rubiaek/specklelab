import os; import sys; sys.path.append(os.path.abspath('..'))
from opticalsimulator.elements import * 

import numpy as np 
import matplotlib.pyplot as plt 
import time 


def main(slm, cam):
    angle = np.pi/4
    for m in range(1, 200, 20):
        phase = get_mirror_phase(m, angle, slm.correction.shape[1], slm.correction.shape[0])
        time.sleep(0.2)
        cam.show_image()
        plt.pause(0.0001)  # Note this correction
        slm.update_phase(phase)


def lab():
    slm = RealSLMDevice()
    cam = VimbaCamera(1)
    main(slm, cam)


def simulate():
    pass


def get_mirror_phase(m, angle, sizex, sizey):
    x = np.linspace(0, m*np.pi, sizex)
    y = np.linspace(0, m*np.pi, sizey)
    X, Y = np.meshgrid(x,y)
    phase = np.sin(angle)*X + np.cos(angle)*Y
    return phase 


if __name__ == "__main__":
    lab()
