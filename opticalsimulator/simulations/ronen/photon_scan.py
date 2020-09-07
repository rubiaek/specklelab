from opticalsimulator import RealSLMDevice
from opticalsimulator.lab_games import ThorLabsMotors
from opticalsimulator.lab_games.photon_counter import PhotonCounter

import numpy as np
import matplotlib.pyplot as plt

from opticalsimulator.simulations.ronen.misc_utils import my_mesh


def main():
    # Do this in another parallel script / ipython
    # slm1 = RealSLMDevice(1)
    # slm2 = RealSLMDevice(3)
    # plt.pause(0.05)

    print('getting motors...')
    ms = ThorLabsMotors()

    print('getting photon counter...')
    ph = PhotonCounter(integration_time=1)

    best_x = 9.1
    best_y = 8.85

    x_pixels = 20
    y_pixels = 5
    pixel_size_x = 0.03
    pixel_size_y = 0.07

    # start_x = 8.6
    # start_y = 8.27
    start_x = best_x - (x_pixels*pixel_size_x) / 2
    start_y = best_y - (y_pixels*pixel_size_y) / 2


    single1s = np.zeros((y_pixels, x_pixels))
    single2s = np.zeros((y_pixels, x_pixels))
    coincidences = np.zeros((y_pixels, x_pixels))

    print('Moving to starting position...')
    ms.move_x_absolute(start_x)
    ms.move_y_absolute(start_y)

    try:
        print('starting scan')
        for i in range(y_pixels):
            for j in range(x_pixels):
                ms.move_x_relative(pixel_size_x)
                single1s[i, j], single2s[i, j], coincidences[i, j] = ph.read_interesting()
                print(f'{i}, {j}: {single1s[i, j]}, {single2s[i, j]}, {coincidences[i, j]}')

            ms.move_y_relative(pixel_size_y)
            ms.move_x_absolute(start_x)
    except Exception as e:
        print('Exception occured')
        print(e)
    ms.close()
    ph.close()

    fig, axes = plt.subplots(1, 2)
    X = np.linspace(start_x, start_x+x_pixels*pixel_size_x, x_pixels)
    Y = np.linspace(start_y, start_y+y_pixels*pixel_size_y, y_pixels)
    xx, yy = np.meshgrid(X, Y)
    im0 = axes[0].pcolormesh(xx, yy, single1s, shading='nearest', vmin=0)
    im1 = axes[1].pcolormesh(xx, yy, single2s, shading='nearest', vmin=0)
    fig.suptitle('single counts')

    fig.colorbar(im0, ax=axes[0])
    fig.colorbar(im1, ax=axes[1])
    fig.show()

    fig, ax = plt.subplots()
    my_mesh(X, Y, coincidences, ax)

    # im2 = ax.pcolormesh(xx, yy, coincidences, shading='nearest', vmin=0)
    # fig.colorbar(im2, ax=ax)
    fig.show()
    return coincidences


if __name__ == '__main__':
    coincidences = main()
    plt.show()
