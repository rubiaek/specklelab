from opticalsimulator import RealSLMDevice
from opticalsimulator.lab_games import ThorLabsMotors
from opticalsimulator.lab_games.photon_counter import PhotonCounter

import numpy as np
import matplotlib.pyplot as plt


def main():
    print('safdasdasd')
    slm1 = RealSLMDevice(1)
    slm2 = RealSLMDevice(3)
    plt.pause(0.05)

    ms = ThorLabsMotors()
    ph = PhotonCounter(integration_time=0.5)

    # best_x = 9.1
    # nest_y = 8.77
    start_x = 8.8
    start_y = 8.5
    x_pixels = 5
    y_pixels = 5
    pixel_size = 0.1

    ms.move_x_absolute(start_x)
    ms.move_y_absolute(start_y)
    single1s = np.zeros((x_pixels, y_pixels))
    single2s = np.zeros((x_pixels, y_pixels))
    coincidences = np.zeros((x_pixels, y_pixels))

    for j in range(y_pixels):
        ms.move_y_relative(pixel_size)
        for i in range(x_pixels):
            ms.move_x_relative(pixel_size)
            single1s[j, i], single2s[j, i], coincidences[j, i] = ph.read_interesting()
            print(single1s[j, i], single2s[j, i], coincidences[j, i])

        ms.move_x_absolute(start_x)

    ms.close()
    ph.close()

    fig, axes = plt.subplots(1, 3)
    X = np.linspace(start_x, start_x+x_pixels*pixel_size, x_pixels)
    Y = np.linspace(start_y, start_y+y_pixels*pixel_size, y_pixels)
    xx, yy = np.meshgrid(X, Y)
    im0 = axes[0].pcolormesh(xx, yy, single1s, shading='nearest', vmin=0)
    im1 = axes[1].pcolormesh(xx, yy, single2s, shading='nearest', vmin=0)
    im2 = axes[2].pcolormesh(xx, yy, coincidences, shading='nearest', vmin=0)

    fig.colorbar(im0, ax=axes[0])
    fig.colorbar(im1, ax=axes[1])
    fig.colorbar(im2, ax=axes[2])
    fig.show()


if __name__ == '__main__':
    main()
    print('safd')
    plt.show()
