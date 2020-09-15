import time
import glob
import datetime

from opticalsimulator.lab_games import ThorLabsMotors
from opticalsimulator.lab_games.photon_counter import PhotonCounter

import numpy as np
import matplotlib.pyplot as plt

from opticalsimulator.simulations.ronen.misc_utils import my_mesh
LOGS_DIR = "C:\\temp"


class ScanResult(object):
    def __init__(self, coincidences=None, single1s=None, single2s=None, X=None, Y=None):
        self.coincidences = coincidences
        self.single1s = single1s
        self.single2s = single2s
        self.X = X
        self.Y = Y

    def show(self, show_singles=False):
        fig, ax = plt.subplots()
        ax.set_title('Coincidences')
        my_mesh(self.X, self.Y, self.coincidences, ax)
        ax.invert_yaxis()
        fig.show()

        if show_singles:
            fig, axes = plt.subplots(1, 2)
            my_mesh(self.X, self.Y, self.single1s, axes[0])
            my_mesh(self.X, self.Y, self.single1s, axes[1])
            axes[0].invert_yaxis()
            axes[1].invert_yaxis()
            axes[0].set_title('Single counts 1')
            axes[1].set_title('Single counts 2')
            fig.show()

    def saveto(self, path):
        f = open(path, 'wb')
        np.savez(f,
                 coincidences=self.coincidences,
                 single1s=self.single1s,
                 single2s=self.single2s,
                 X=self.X,
                 Y=self.Y)
        f.close()

    def loadfrom(self, path=None, BAK=True):
        if path is None:
            BAK = '' if not BAK else '.BAK'
            paths = glob.glob(f"{LOGS_DIR}\\*scan*.npz*")
            for i, path in enumerate(paths):
                print(f'{i}: {path}')
            choice = int(input('which one?'))
            path = paths[choice]

        f = open(path, 'rb')
        data = np.load(f, allow_pickle=True)
        self.coincidences = data['coincidences']
        self.single1s = data['single1s']
        self.single2s = data['single2s']
        self.X = data['X']
        self.Y = data['Y']

        f.close()


class PhotonScanner(object):
    best_x = 9.1
    best_y = 8.9

    def __init__(self, integration_time, start_x, start_y, x_pixels, y_pixels, pixel_size_x, pixel_size_y, run_name='_scan'):
        self.start_x = start_x or self.best_x - ((x_pixels-1)*pixel_size_x) / 2
        self.start_y = start_y or self.best_y - ((y_pixels-1)*pixel_size_y) / 2

        self.x_pixels = x_pixels
        self.y_pixels = y_pixels
        self.pixel_size_x = pixel_size_x
        self.pixel_size_y = pixel_size_y

        self.integration_time = integration_time
        self.run_name = run_name

        self.X = np.linspace(self.start_x, self.start_x+(self.x_pixels-1)*self.pixel_size_x, self.x_pixels)
        self.Y = np.linspace(self.start_y, self.start_y+(self.y_pixels-1)*self.pixel_size_y, self.y_pixels)
        self.Y = self.Y[::-1]

        self.single1s = np.zeros((self.y_pixels, self.x_pixels))
        self.single2s = np.zeros((self.y_pixels, self.x_pixels))
        self.coincidences = np.zeros((self.y_pixels, self.x_pixels))

        self.result = ScanResult(X=self.X, Y=self.Y)
        self.timestamp = datetime.datetime.now().strftime('%Y_%m_%d_%H_%M_%S')

    def scan(self):
        print('getting motors...')
        ms = ThorLabsMotors()

        print('getting photon counter...')
        ph = PhotonCounter(integration_time=self.integration_time)

        print('Moving to starting position...')
        ms.move_x_absolute(self.start_x)
        ms.move_y_absolute(self.start_y)

        try:
            print('starting scan')
            count = 0
            for i in range(self.y_pixels):
                for j in range(self.x_pixels):
                    ms.move_x_relative(self.pixel_size_x)
                    self.single1s[i, j], self.single2s[i, j], self.coincidences[i, j] = ph.read_interesting()
                    print(f'{i}, {j}: {self.single1s[i, j]}, {self.single2s[i, j]}, {self.coincidences[i, j]}')

                    count += 1
                    if count % 5 == 0:
                        self.result.coincidences = self.coincidences
                        self.result.single1s = self.single1s
                        self.result.single2s = self.single2s
                        self._save_result()
                        plt.close(1338)
                        fig, ax = plt.subplots(num=1338)
                        my_mesh(self.X, self.Y, self.coincidences, ax)
                        # ax.invert_yaxis()  # TODO: pretty sure not needed, because Vimba also does it
                        fig.show()
                        fig.savefig(f"C:\\temp\\{self.timestamp}coincidence.png")
                        plt.pause(0.03)

                ms.move_y_relative(self.pixel_size_y)
                ms.move_x_absolute(self.start_x)

            self.result.coincidences = self.coincidences
            self.result.single1s = self.single1s
            self.result.single2s = self.single2s
            self._save_result(final=True)

        except Exception as e:
            print('Exception occurred')
            print(e)
        ms.close()
        ph.close()

        return self.single1s, self.single2s, self.coincidences

    def _save_result(self, final=False):
        BAK = '' if final else '.BAK'
        saveto_path = f"{LOGS_DIR}\\{self.timestamp}_scan{self.run_name}.npz{BAK}"
        print(f'saving result final={final}, path = {saveto_path}')
        self.result.saveto(saveto_path)

    def plot(self, mat):
        fig, ax = plt.subplots()
        my_mesh(self.X, self.Y, mat, ax)
        ax.set_title('Coincidence')

    def plot_coincidence(self):
        plt.close(1338)
        fig, ax = plt.subplots()
        my_mesh(self.X, self.Y, self.coincidences, ax)
        ax.invert_yaxis()
        fig.show()
        fig.savefig(f"C:\\temp\\{time.time()}coincidence.png")

    def plot_singles(self):
        fig, axes = plt.subplots(1, 2)
        xx, yy = np.meshgrid(self.X, self.Y)
        im0 = axes[0].pcolormesh(xx, yy, self.single1s, shading='nearest', vmin=0)
        im1 = axes[1].pcolormesh(xx, yy, self.single2s, shading='nearest', vmin=0)
        fig.suptitle('single counts')

        fig.colorbar(im0, ax=axes[0])
        fig.colorbar(im1, ax=axes[1])
        axes[0].invert_yaxis()
        axes[1].invert_yaxis()
        fig.show()


if __name__ == '__main__':
    best_x = 6.3
    best_y = 8.825

    integration_time = 2
    start_x = 5.9
    start_y = 8.6
    x_pixels = 32  # 16
    y_pixels = 30  # 15
    pixel_size_x = 0.025
    pixel_size_y = 0.025

    scanner = PhotonScanner(integration_time, start_x, start_y, x_pixels, y_pixels, pixel_size_x, pixel_size_y,
                            run_name='_speckles3_4pixels')
    single1s, single2s, coincidences = scanner.scan()
    scanner.plot_coincidence()
    plt.show()
    input('are you done?')
