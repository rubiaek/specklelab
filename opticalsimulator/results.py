import glob
import pyperclip

import numpy as np
import matplotlib.pyplot as plt

from opticalsimulator.simulations.ronen.misc_utils import my_mesh

LOGS_DIR = "C:\\temp"


class OptimizerResult(object):
    def __init__(self, diffuser_phase_grid=None, original_speckle_pattern=None, best_result=None,
                 slm_phase_grid=None, powers=None):
        self.diffuser_phase_grid = diffuser_phase_grid
        self.original_speckle_pattern = original_speckle_pattern
        self.best_result = best_result
        self.slm_phase_grid = slm_phase_grid
        self.powers = powers

    def show(self, show_diffuser=False):
        fig, axes = plt.subplots(2, 2)
        fig.suptitle('Results Of Optimization')

        axes[0, 0].pcolormesh(self.original_speckle_pattern, shading='nearest', vmin=0)
        axes[0, 0].set_title('Original Speckle Pattern')

        axes[0, 1].pcolormesh(self.best_result, shading='nearest', vmin=0)
        axes[0, 1].set_title('Best Result')

        axes[1, 0].imshow(self.slm_phase_grid, cmap='gray', vmin=0, vmax=2 * np.pi)
        axes[1, 0].set_title('final phase grid on SLM')

        axes[1, 1].plot(self.powers)
        axes[1, 1].set_title("Power over Iterations")

        fig.show()
        fig.canvas.flush_events()

        if show_diffuser:
            fig, ax = plt.subplots()
            ax.imshow(self.diffuser_phase_grid, cmap='gray', vmin=0, vmax=2 * np.pi)
            ax.set_title('phase grid on diffuser')
            fig.show()
            fig.canvas.flush_events()

    def saveto(self, path):
        f = open(path, 'wb')
        np.savez(f,
                 diffuser_phase_grid=self.diffuser_phase_grid,
                 original_speckle_pattern=self.original_speckle_pattern,
                 best_result=self.best_result,
                 slm_phase_grid=self.slm_phase_grid,
                 powers=self.powers)
        f.close()

    def loadfrom(self, path=None):
        if path is None:
            paths = glob.glob(f"{LOGS_DIR}\\*.npz")
            for i, path in enumerate(paths):
                print(f'{i}: {path}')
            choice = int(input('which one?'))
            path = paths[choice]

        f = open(path, 'rb')
        data = np.load(f, allow_pickle=True)

        self.diffuser_phase_grid = data['diffuser_phase_grid']
        self.original_speckle_pattern = data['original_speckle_pattern']
        self.best_result = data['best_result']
        self.slm_phase_grid = data['slm_phase_grid']
        self.powers = data['powers']
        f.close()


class ScanResult(object):
    def __init__(self, coincidences=None, single1s=None, single2s=None, X=None, Y=None, integration_time=None):
        self.coincidences = coincidences
        self.single1s = single1s
        self.single2s = single2s
        self.X = X
        self.Y = Y
        self.integration_time = integration_time

    def show(self, show_singles=False, title=''):
        fig, ax = plt.subplots()
        ax.set_title(f'Coincidences {title}')
        my_mesh(self.X, self.Y, self.coincidences, ax)
        ax.invert_xaxis()
        fig.show()

        if show_singles:
            fig, axes = plt.subplots(1, 2)
            my_mesh(self.X, self.Y, self.single1s, axes[0])
            my_mesh(self.X, self.Y, self.single2s, axes[1])
            # TODO RSS: make sure
            axes[0].invert_xaxis()
            axes[1].invert_xaxis()
            axes[0].set_title(f'Single counts 1 {title}')
            axes[1].set_title(f'Single counts 2 {title}')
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
        elif path == 0:
            path = pyperclip.paste()

        path = path.strip('"')
        path = path.strip("'")

        f = open(path, 'rb')
        data = np.load(f, allow_pickle=True)
        self.coincidences = data['coincidences']
        self.single1s = data['single1s']
        self.single2s = data['single2s']
        self.X = data['X']
        self.Y = data['Y']

        f.close()


class RedOptimizerResult(object):
    def __init__(self, blue_powers=None, red_powers=None):
        self.blue_powers = blue_powers  # List of powers
        self.red_powers = red_powers  # List of tuples (index, power)

    def show(self):
        x_blue = np.arange(1, len(self.blue_powers) + 1)
        fig, ax = plt.subplots()
        ax.set_title('optimization of red and blue')
        ax.plot(x_blue, self.blue_powers, color='blue')
        ax.set_xlabel('iterations')
        ax.set_ylabel('blue power')
        ax2 = ax.twinx()
        ax2.plot(self.red_powers[:, 0], self.red_powers[:, 1], color='red', marker='*')
        ax2.set_ylabel('red power')
        fig.show()

    def saveto(self, path):
        f = open(path, 'wb')
        np.savez(f,
                 blue_powers=self.blue_powers,
                 red_powers=self.red_powers)
        f.close()

    def loadfrom(self, path=None):
        if path is None:
            paths = glob.glob(f"{LOGS_DIR}\\*red_blue*.npz*")
            for i, path in enumerate(paths):
                print(f'{i}: {path}')
            choice = int(input('which one?'))
            path = paths[choice]

        f = open(path, 'rb')
        data = np.load(f, allow_pickle=True)
        self.red_powers = data['red_powers']
        self.blue_powers = data['blue_powers']
        f.close()
