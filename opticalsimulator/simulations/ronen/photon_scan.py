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
    ph = PhotonCounter(integration_time=0.5)

    best_x = 9.1
    best_y = 8.9

    x_pixels = 8
    y_pixels = 3
    pixel_size_x = 0.05
    pixel_size_y = 0.05

    start_x = 8.9
    start_y = 8.85
    # start_x = best_x - ((x_pixels-1)*pixel_size_x) / 2
    # start_y = best_y - ((y_pixels-1)*pixel_size_y) / 2

    X = np.linspace(start_x, start_x+(x_pixels-1)*pixel_size_x, x_pixels)
    Y = np.linspace(start_y, start_y+(y_pixels-1)*pixel_size_y, y_pixels)

    single1s = np.zeros((y_pixels, x_pixels))
    single2s = np.zeros((y_pixels, x_pixels))
    coincidences = np.zeros((y_pixels, x_pixels))

    print('Moving to starting position...')
    ms.move_x_absolute(start_x)
    ms.move_y_absolute(start_y)

    try:
        print('starting scan')
        count = 0
        for i in range(y_pixels):
            for j in range(x_pixels):
                ms.move_x_relative(pixel_size_x)
                single1s[i, j], single2s[i, j], coincidences[i, j] = ph.read_interesting()
                print(f'{i}, {j}: {single1s[i, j]}, {single2s[i, j]}, {coincidences[i, j]}')

                count += 1
                if count % 5 == 0:
                    plt.close(1338)
                    fig, ax = plt.subplots(num=1338)
                    my_mesh(X, Y, coincidences, ax)
                    fig.show()
                    plt.pause(0.03)

            ms.move_y_relative(pixel_size_y)
            ms.move_x_absolute(start_x)
    except Exception as e:
        print('Exception occured')
        print(e)
    ms.close()
    ph.close()

    should = False
    if should:
        fig, axes = plt.subplots(1, 2)
        xx, yy = np.meshgrid(X, Y)
        im0 = axes[0].pcolormesh(xx, yy, single1s, shading='nearest', vmin=0)
        im1 = axes[1].pcolormesh(xx, yy, single2s, shading='nearest', vmin=0)
        fig.suptitle('single counts')

        fig.colorbar(im0, ax=axes[0])
        fig.colorbar(im1, ax=axes[1])
        fig.show()

    plt.close(1338)
    fig, ax = plt.subplots()
    my_mesh(X, Y, coincidences, ax)

    fig.show()
    return coincidences


if __name__ == '__main__':
    coincidences = main()
    plt.show()
