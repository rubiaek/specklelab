import os; import sys; sys.path.append(os.path.abspath('..'))
from opticalsimulator.elements import * 

import numpy as np 
import matplotlib.pyplot as plt 
import time 


def main(slm, cam):
    angle = np.pi/4
    fig, ax = plt.subplots()
    for m in range(1, 200, 20):
        phase = get_mirror_phase(m, angle, slm.correction.shape[1], slm.correction.shape[0])
        time.sleep(0.2)
        im = cam.get_image()
        ax.clear()
        ax.imshow(im)
        fig.show()
        plt.pause(0.0001)  # Note this correction
        slm.update_phase(phase)


def lab():
    slm = RealSLMDevice()
    cam = VimbaCamera(1)
    main(slm, cam)


def simulate():
    fig, axes = plt.subplots(1, 2)

    borders = Borders(-1, -1, 1, 1)
    light_source = GaussianLightSource(sigma=0.3)
    field = create_field_grid_by_light_source(borders, 600, 600, light_source)

    input_camera = BasicCamera('input', axes[0])
    input_camera.apply(field)

    mask_border = Borders(-1, -1, 1, 1)  # TODO: Play with this!
    pixels_x = 1272
    pixels_y = 1024
    slm = SLMMask(mask_border, pixels_x=pixels_x, pixels_y=pixels_y)
    field = slm.prop_through(field)
    slm.update_phase(get_mirror_phase(7, np.pi/4, pixels_x, pixels_y))
    # TODO: Now go through fourier lense
    output_camera = BasicCamera('output', axes[1])
    output_camera.apply(field)

    plt.show()


def get_mirror_phase(m, angle, sizex, sizey):
    x = np.linspace(0, m*np.pi, sizex)
    y = np.linspace(0, m*np.pi, sizey)
    X, Y = np.meshgrid(x,y)
    phase = np.sin(angle)*X + np.cos(angle)*Y
    return phase 


if __name__ == "__main__":
    simulate()
