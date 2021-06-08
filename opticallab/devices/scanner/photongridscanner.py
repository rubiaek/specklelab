import contextlib
import logging.handlers
import os
import typing

import matplotlib.axes
import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np

from opticallab.devices.motor import ThorLabsMotors
from opticallab.devices.photon_counter import PhotonCounter
from opticallab.devices.scanner import griditerators, gridscan
from opticallab.devices.scanner.griditerators import GridIterator
from opticallab.devices.scanner.gridscan import GridScan
from opticallab.opticalsimulator.general import Borders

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
    scan_XYZ(integration_time, start_x, start_y, x_pixels, y_pixels, pixel_size_x, pixel_size_y, [z],
             run_name, results_dir, order)


def scan_XYZ(integration_time, start_x, start_y, x_pixels, y_pixels, pixel_size_x, pixel_size_y, zs,
             run_name, results_dir, order='x+y+z+'):
    with get_photon_motors(integration_time) as (ph, ms):
        logger.info('Start scanning')

        results_dir = results_dir
        scan_path = os.path.join(results_dir, run_name)

        scanning_borders = Borders(start_x, start_y,
                                   start_x + pixel_size_x * x_pixels,
                                   start_y + pixel_size_y * y_pixels)
        logger.debug(f'Scanning area: {scanning_borders}')
        logger.debug(f'Center at {scanning_borders.center_x}X{scanning_borders.center_y}')
        logger.debug(f'pixel_size {pixel_size_x}X{pixel_size_y}')
        logger.debug(f'pixels: {x_pixels}X{y_pixels}')
        logger.debug(f'zs={zs}')
        logger.debug(f'Integration time: {integration_time}[s]')
        logger.info(f'scan results path: {scan_path}')
        print('scan results path: ')
        print(scan_path)

        xs = start_x + pixel_size_x * np.arange(x_pixels)
        ys = start_y + pixel_size_y * np.arange(y_pixels)
        scan = gridscan.create_empty_grid_scan(xs, ys, zs, integration_time)
        scan.save(scan_path)

        zs_pixels = len(zs)
        if order == 'spiral':
            iterator = griditerators.SpiralIterator(x_pixels, y_pixels, zs_pixels)
        else:
            iterator = griditerators.AxisIterator(x_pixels, y_pixels, zs_pixels, order)

        scanner = SimpleScanner(ms, ph, scan, scan_path, iterator)
        scanner.scan()


def continue_scan(scan_path):
    scan = gridscan.load_results(scan_path)

    with get_photon_motors(scan.integration_time) as (ph, ms):
        logger.info('Start scanning')

        logger.info(f'scan results path: {scan_path}')
        print('scan results path: ')
        print(scan_path)

        iterator = griditerators.AxisIterator(len(scan.xs), len(scan.ys), len(scan.zs), 'x+y+z+')

        scanner = SimpleScanner(ms, ph, scan, scan_path, iterator)
        scanner.scan()


def show_XY_results(path, show_singles=False, show_scan_dots=False, title='') -> typing.Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
    scan = gridscan.load_results(path)
    fig, ax = plt.subplots()
    assert isinstance(ax, matplotlib.axes.Axes)
    ax.set_title(f'Coincidences {title}')
    _mesh_plot(ax, scan.xs, scan.ys, scan.coincidences[0, :, :], show_scan_dots=show_scan_dots)
    fig.show()

    if show_singles:
        fig, axes = plt.subplots(1, 2)
        _mesh_plot(axes[0], scan.xs, scan.ys, scan.single1s[0, :, :])
        _mesh_plot(axes[1], scan.xs, scan.ys, scan.single2s[0, :, :])

        axes[0].set_title(f'Single counts 1 {title}')
        axes[1].set_title(f'Single counts 2 {title}')
        fig.show()
    return fig, ax


def show_XYZ_results(path, flip_Z=False) -> typing.Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
    scan = gridscan.load_results(path)

    num_of_plots = len(scan.zs)
    rows = int(np.sqrt(num_of_plots))
    cols = int(np.round(num_of_plots / rows))

    if num_of_plots - rows * cols >= 1:
        cols += 1
    # fig, axes = plt.subplots(rows, cols)
    fig, axes = plt.subplots(rows, cols)

    max_z = scan.zs[-1]

    for i, z in enumerate(scan.zs):
        if flip_Z:
            ax = axes.flat[-i - 1]
            z_label = f'z={max_z - z}'
        else:
            ax = axes.flat[i]
            z_label = f'z={z}'
        assert isinstance(ax, matplotlib.axes.Axes)

        ax.set_title(z_label)
        _mesh_plot(ax, scan.xs, scan.ys, scan.coincidences[i, :, :])
    fig.show()

    return fig, axes


def show_z_propagation(scan, light_baseline=0.0) -> typing.Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
    if isinstance(scan, str):
        scan = gridscan.load_results(scan)
    fig, ax = plt.subplots()
    assert isinstance(ax, matplotlib.axes.Axes)
    intensity = scan.coincidences[:, :, 0] - light_baseline
    im = ax.pcolorfast(scan.ys, scan.zs, intensity, vmin=0)
    ax.figure.colorbar(im, ax=ax)

    ax.set_title('Propagation')
    ax.set_xlabel('x [mm]')
    ax.set_ylabel('z [mm]')

    return fig, ax


def _mesh_plot(ax, xs, ys, data, c_label=None, show_scan_dots=False):
    # im = ax.pcolormesh(xs, ys, data, vmin=0, shading='auto')
    # The good thing about pcolorfast is that the values are shown in text when the mouse hovers on a pixel
    # Yet, pcolorfast does not support shading='nearest'

    xx = np.append(xs, xs[-1] + xs[1] - xs[0])
    yy = np.append(ys, ys[-1] + ys[1] - ys[0])
    im = ax.pcolorfast(xx, yy, data, vmin=0)

    # im = ax.pcolormesh(xs, ys, data, vmin=0, shading='nearest')

    if show_scan_dots:
        Xs, Ys = np.meshgrid(xs, ys)
        ax.plot(Xs.flat, Ys.flat, '.')  # This shows which point was actually measured

    # This is useful for the image to be the same as in the camera
    # ax.invert_yaxis()
    ax.invert_xaxis()

    cbar = ax.figure.colorbar(im, ax=ax)
    if c_label:
        cbar.set_label(c_label)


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
