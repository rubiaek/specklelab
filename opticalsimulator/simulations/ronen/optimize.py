from opticalsimulator.elements import *
import matplotlib.pyplot as plt
import numpy as np


def main():
    fig, axes = plt.subplots(2, 2)
    orig_ax = axes[0, 0]
    cur_best_ax = axes[0, 1]
    phase_map_ax = axes[1, 0]
    current_ax = axes[1, 1]

    borders = Borders(-2, -2, 2, 2)
    light_source = GaussianLightSource(sigma=0.3)
    input_camera = BasicCamera('input', orig_ax)
    output_camera = BasicCamera('output', current_ax)

    slm = SLMMask(borders, pixels_x=1272, pixels_y=1024)
    diffuser = SLMMask(borders, pixels_x=1272, pixels_y=1024)


if __name__ == '__main__':
    main()
