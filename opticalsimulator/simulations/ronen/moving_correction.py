import numpy as np
import matplotlib.pyplot as plt
import traceback
import time
import glob
import pyperclip
from opticalsimulator.lab_games.photon_counter import PhotonCounter
from opticalsimulator.lab_games.motor import ThorLabsMotors
from opticalsimulator.simulations.ronen.optimize import Optimizer

LOGS_DIR = "C:\\temp"


class DynamicDiffuserResult(object):
    def __init__(self, N1=None, N2=None, N3=None, red_powers=None, blue_powers=None):
        self.N1 = N1
        self.N2 = N2
        self.N3 = N3
        self.red_powers = red_powers
        self.blue_powers = blue_powers

    def show(self, title=''):
        fig, ax = plt.subplots()
        ax.set_title(f'Power at focus {title}')
        plt.plot(self.red_powers)
        ax.axvline(x=self.N1, linestyle='--')
        ax.axvline(x=self.N1+self.N2, linestyle='--')
        ax.axvline(x=self.N1+self.N2+self.N3, linestyle='--')
        fig.show()

        return fig, ax

    def saveto(self, path):
        try:
            f = open(path, 'wb')
            np.savez(f,
                     N1=self.N1,
                     N2=self.N2,
                     N3=self.N3,
                     red_powers=self.red_powers,
                     blue_powers=self.blue_powers)
            f.close()
        except Exception as e:
            print("ERROR!!")
            print(e)
            traceback.print_exc()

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
        self.N1 = data['N1']
        self.N2 = data['N2']
        self.N3 = data['N3']
        self.red_powers = data['red_powers']
        self.blue_powers = data['blue_powers']

        f.close()


def set_location():
    ms = ThorLabsMotors()
    best_x = 5.87
    best_y = 9.32
    ms.move_x_absolute(best_x)
    ms.move_y_absolute(best_y)
    ms.close()


def get_optimizer():
    # TODO: make this like in lab computer
    exposure_time = 4000
    slm_macro_pixels = 10

    sleep_period = 0.01
    a = 333
    b = 460

    # This is just a placeholder. actuall diffuser is changing, so this is kind of redundant...
    diffuser_mask = 2*np.pi*np.random.rand(3, 3)
    path = fr'C:\Users\Owner\Google Drive\People\Ronen\results\temp\\{int(time.time())}dynamic_diffuser.optimizer'
    o = Optimizer(is_simulation=False, slices_of_interest=np.index_exp[a:a + 2, b:b + 2],
                  diffuser_mask=diffuser_mask,
                  macro_pixels_x_slm=slm_macro_pixels, macro_pixels_y_slm=slm_macro_pixels,
                  sleep_period=sleep_period, exposure_time=exposure_time,
                  run_name='kolmogorov_fixer', saveto_path=path)

    return o


def main():
    set_location()
    N1 = 50
    N2 = 1500
    N3 = 1000
    integration_time = 3

    path = fr'C:\Users\Owner\Google Drive\People\Ronen\results\temp\\{int(time.time())}dynamic_diffuser.ddr'

    ph = PhotonCounter(integration_time=integration_time)
    result = DynamicDiffuserResult(N1=N1, N2=N2, N3=N3)
    result.red_powers = []

    o = get_optimizer()
    g = o.optimize(method=Optimizer.PARTITIONING, iterations=(o.macro_pixels_x_slm ** 2) * 200)

    # TODO: make this more time dt consistent?
    for i in range(N1):
        print(f"N1: {i}")
        _, _, power = ph.read_interesting()
        result.red_powers.append(power)
        result.saveto(path)

    for i in range(N2):
        print(f"N2: {i}")
        result.blue_powers = next(g)
        _, _, power = ph.read_interesting()
        result.red_powers.append(power)
        result.saveto(path)

    for i in range(N3):
        print(f"N3: {i}")
        _, _, power = ph.read_interesting()
        result.red_powers.append(power)
        result.saveto(path)


if __name__ == "__main__":
    main()
