import datetime
import logging
import logging.handlers
import os
import time

import matplotlib.pyplot as plt
import numpy as np

from opticalsimulator import Borders
from opticalsimulator.lab_games.motor import ThorLabsMotors
from opticalsimulator.lab_games.photon_counter import PhotonCounter
from opticalsimulator.results import ScanResult
from opticalsimulator.simulations.ronen.misc_utils import my_mesh

LOGS_DIR = "C:\\temp"
RESULTS_BASE_DIR = r"C:\Users\Owner\Google Drive\People\Alon"

logger = logging.getLogger('lab.photon_scanner')


def initialize_logger(results_dir):
    formatter = logging.Formatter('%(asctime)s-%(name)s-%(levelname)s: %(message)s', datefmt='%H:%M:%S')
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    logs_dir = os.path.join(results_dir, 'logs')
    if not os.path.exists(logs_dir):
        os.mkdir(logs_dir)
    file_handler = logging.handlers.RotatingFileHandler(os.path.join(logs_dir, 'log.txt'),
                                                        maxBytes=int(1e5), backupCount=20)
    file_handler.setFormatter(formatter)

    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)

    stream_handler.setLevel('DEBUG')
    file_handler.setLevel('DEBUG')
    logger.setLevel('DEBUG')


class PhotonScanner(object):
    best_x = 5.85
    best_y = 9.75

    def __init__(self, integration_time, start_x, start_y, x_pixels, y_pixels, pixel_size_x, pixel_size_y,
                 run_name='_scan', results_dir=None):
        self.start_x = start_x or self.best_x - ((x_pixels - 1) * pixel_size_x) / 2
        self.start_y = start_y or self.best_y - ((y_pixels - 1) * pixel_size_y) / 2

        self.x_pixels = x_pixels
        self.y_pixels = y_pixels
        self.pixel_size_x = pixel_size_x
        self.pixel_size_y = pixel_size_y

        self.integration_time = integration_time

        self.X = np.linspace(self.start_x, self.start_x + (self.x_pixels - 1) * self.pixel_size_x, self.x_pixels)
        self.Y = np.linspace(self.start_y, self.start_y + (self.y_pixels - 1) * self.pixel_size_y, self.y_pixels)
        self.Y = self.Y[::-1]

        self.single1s = np.zeros((self.y_pixels, self.x_pixels))
        self.single2s = np.zeros((self.y_pixels, self.x_pixels))
        self.coincidences = np.zeros((self.y_pixels, self.x_pixels))

        self.result = ScanResult(X=self.X, Y=self.Y, integration_time=self.integration_time)
        self.timestamp = datetime.datetime.now().strftime('%Y_%m_%d_%H_%M_%S')

        self.run_name = run_name
        self.results_dir = results_dir or LOGS_DIR
        # initialize_logger(self.results_dir)
        self.scan_path = os.path.join(self.results_dir, self.run_name)

        scanning_borders = Borders(self.start_x, self.start_y,
                                   self.start_x + self.pixel_size_x * self.x_pixels,
                                   self.start_y + self.pixel_size_y * self.y_pixels)
        logger.debug(f'Scanning area: {scanning_borders}')
        logger.debug(f'pixel size ({self.pixel_size_x}, {self.pixel_size_y})')
        logger.debug(f'pixels: {self.x_pixels}X{self.y_pixels}')
        logger.debug(f'Integration time: {self.integration_time}secs')
        logger.debug(f'scan results path: {self.scan_path}')

    def scan(self):
        logger.info('getting motors...')
        ms = ThorLabsMotors()

        logger.info('getting photon counter...')
        ph = PhotonCounter(integration_time=self.integration_time)

        logger.info('Moving to starting position...')
        ms.move_x_absolute(self.start_x)
        ms.move_y_absolute(self.start_y)

        try:
            logger.info('starting scan')
            count = 0
            start_time = time.time()
            for i in range(self.y_pixels):
                for j in range(self.x_pixels):
                    ms.move_x_relative(self.pixel_size_x)
                    self.single1s[i, j], self.single2s[i, j], self.coincidences[i, j] = ph.read_interesting()
                    duration_till_now = time.time() - start_time
                    logger.debug(f'dur: {int(duration_till_now)}. pix: {i}, {j}. Singles1: {self.single1s[i, j]}. '
                                 f'Singles2: {self.single2s[i, j]}. Coincidence: {self.coincidences[i, j]}.')

                    count += 1
                    if count % 5 == 0:
                        self.result.coincidences = self.coincidences
                        self.result.single1s = self.single1s
                        self.result.single2s = self.single2s
                        self._save_result()

                    # In case you want it tp flash once in a while... Better to just look at result file with
                    # another ipython so it will be interactive and not "not responding"...
                    if count % 40000 == 0:
                        plt.close(1338)
                        fig, ax = plt.subplots(num=1338)
                        my_mesh(self.X, self.Y, self.coincidences, ax)
                        fig.show()
                        fig.savefig(f"C:\\temp\\{self.timestamp}coincidence.png")
                    plt.pause(0.03)  # Have plot interact a bit on every move

                ms.move_y_relative(self.pixel_size_y)
                ms.move_x_absolute(self.start_x)

            self.result.coincidences = self.coincidences
            self.result.single1s = self.single1s
            self.result.single2s = self.single2s
            self._save_result(final=True)

        finally:
            logger.debug('closing motors')
            ms.close()
            logger.debug('closing photon counter')
            ph.close()

        return self.single1s, self.single2s, self.coincidences

    def _save_result(self, final=False):
        logger.debug(f'saving result final={final}')
        self.result.saveto(self.scan_path)

    def plot(self, mat):
        fig, ax = plt.subplots()
        my_mesh(self.X, self.Y, mat, ax)
        ax.set_title('Coincidence')

    def plot_coincidence(self, name):
        plt.close(1338)
        fig, ax = plt.subplots()
        my_mesh(self.X, self.Y, self.coincidences, ax)
        # ax.invert_yaxis()
        fig.show()
        fig.savefig(f"C:\\temp\\{time.time()}{name}.png")

    def plot_singles(self):
        fig, axes = plt.subplots(1, 2)
        xx, yy = np.meshgrid(self.X, self.Y)
        im0 = axes[0].pcolormesh(xx, yy, self.single1s, shading='nearest', vmin=0)
        im1 = axes[1].pcolormesh(xx, yy, self.single2s, shading='nearest', vmin=0)
        fig.suptitle('single counts')

        fig.colorbar(im0, ax=axes[0])
        fig.colorbar(im1, ax=axes[1])
        # axes[0].invert_yaxis()
        # axes[1].invert_yaxis()
        fig.show()


def run_script():
    # best_x = 5.85
    # best_y = 9.75
    # best_x = 7.7
    # best_y = 7.8
    best_x = 7.025
    best_y = 8.6

    x_pixels, y_pixels = 20, 35
    pixel_size_x, pixel_size_y = 0.05, 0.05

    integration_time = 35

    start_x = best_x - pixel_size_x * x_pixels / 2
    start_y = best_y - pixel_size_y * y_pixels / 2

    total_seconds = x_pixels * y_pixels * integration_time
    total_time = datetime.timedelta(seconds=total_seconds)
    print(f'Total running time will be ~ {total_time}')
    print('You have 3 seconds to abort')
    time.sleep(3)

    timestamp = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    results_dir = os.path.join(RESULTS_BASE_DIR, timestamp)
    os.mkdir(results_dir)
    print(f'results dir: {results_dir}')

    initialize_logger(results_dir)

    name = 'bessel.scan'

    scanner = PhotonScanner(integration_time, start_x, start_y, x_pixels, y_pixels, pixel_size_x, pixel_size_y,
                            run_name=name, results_dir=results_dir)

    single1s, single2s, coincidences = scanner.scan()
    scanner.plot_coincidence(name)
    plt.show()


if __name__ == '__main__':
    run_script()
