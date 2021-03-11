import contextlib
import logging.handlers
import os

import matplotlib.pyplot as plt
import numpy as np
from opticalsimulator import Borders
from opticalsimulator.lab_games.motor import ThorLabsMotors
from opticalsimulator.lab_games.photon_counter import PhotonCounter
from opticalsimulator.simulations.alon.scanner import gridscan, griditerators
from opticalsimulator.simulations.alon.scanner.griditerators import GridIterator
from opticalsimulator.simulations.alon.scanner.gridscan import GridScan

logger = logging.getLogger('lab.scanner')


class SimpleScanner(object):
    def __init__(self, motors: ThorLabsMotors, photon_counter: PhotonCounter, scan: GridScan, scan_path: str,
                 iterator: GridIterator):
        self.motors = motors
        self.photon_counter = photon_counter
        self.data = scan
        self.scan_path = scan_path
        self.iterator = iterator

    def scan(self):
        ph = self.photon_counter
        ms = self.motors

        count = 0
        for x_index, y_index, z_index in self.iterator.iterate():
            if self.data.coincidences[z_index, y_index, x_index] > 0:
                logger.debug(f'Skipping ({x_index}, {y_index})')
                continue

            x = self.data.xs[x_index]
            y = self.data.ys[y_index]
            z = self.data.zs[z_index]
            ms.move_x_absolute(x)
            ms.move_y_absolute(y)
            ms.move_z_absolute(z)

            s1, s2, coincidence = ph.read_interesting()
            self.data.single1s[z_index, y_index, x_index] = s1
            self.data.single2s[z_index, y_index, x_index] = s2
            self.data.coincidences[z_index, y_index, x_index] = coincidence

            logger.debug(f'pix: ({x_index}, {y_index}). Singles1: {s1:.3f}. '
                         f'Singles2: {s2:.3f}. Coincidence: {coincidence:.3f}.')

            count += 1
            if count % 5 == 0:
                logger.debug('Saving result')
                self.data.save(self.scan_path)

            plt.pause(0.03)  # Have plot interact a bit on every move

        logger.debug('Saving result')
        self.data.save(self.scan_path)
        logger.info('Done scanning')


def scan_XY(integration_time, start_x, start_y, x_pixels, y_pixels, pixel_size_x, pixel_size_y, z,
            run_name, results_dir, order='x+y+z+'):
    with get_photon_motors(integration_time) as (ph, ms):
        logger.info('starting scan')

        results_dir = results_dir
        scan_path = os.path.join(results_dir, run_name)

        scanning_borders = Borders(start_x, start_y,
                                   start_x + pixel_size_x * x_pixels,
                                   start_y + pixel_size_y * y_pixels)
        logger.debug(f'Scanning area: {scanning_borders}')
        logger.debug(f'Center at {scanning_borders.center_x}X{scanning_borders.center_y}')
        logger.debug(f'pixel_size {pixel_size_x}X{pixel_size_y}')
        logger.debug(f'pixels: {x_pixels}X{y_pixels}')
        logger.debug(f'z={z}')
        logger.debug(f'Integration time: {integration_time}[s]')
        logger.debug(f'scan results path: {scan_path}')

        xs = start_x + pixel_size_x * np.arange(x_pixels)
        ys = start_y + pixel_size_y * np.arange(y_pixels)
        scan = gridscan.create_empty_grid_scan(xs, ys, [z], integration_time)

        if order == 'spiral':
            iterator = griditerators.SpiralIterator(x_pixels, y_pixels, 1)
        else:
            iterator = griditerators.AxisIterator(x_pixels, y_pixels, 1, order)

        scanner = SimpleScanner(ms, ph, scan, scan_path, iterator)
        scanner.scan()


@contextlib.contextmanager
def get_photon_motors(integration_time):
    ms = None
    ph = None
    try:
        logger.info('getting motors...')
        ms = ThorLabsMotors()

        logger.info('getting photon counter...')
        ph = PhotonCounter(integration_time=integration_time)
        yield ph, ms
    finally:
        if ms:
            logger.debug('closing motors')
            ms.close()
        if ph:
            logger.debug('closing photon counter')
            ph.close()
