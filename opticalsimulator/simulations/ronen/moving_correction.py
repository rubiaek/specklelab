import numpy as np
import time
from opticalsimulator.lab_games.photon_counter import PhotonCounter
from opticalsimulator.lab_games.motor import ThorLabsMotors
from opticalsimulator.simulations.ronen.optimize import Optimizer
from opticalsimulator.results import DynamicDiffuserResult

LOGS_DIR = "C:\\temp"

START_TIME = time.time()


def get_time():
    return int(time.time() - START_TIME)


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


def get_blue_power(o):
    im = o.get_image()
    power = o.power_at_target(im) * o.power_scaling_factor
    return power


def main():
    set_location()
    N1 = 30
    N2 = 50
    N3 = 50
    integration_time = 10

    path = fr'C:\Users\Owner\Google Drive\People\Ronen\results\temp\\{int(time.time())}dynamic_diffuser.ddr'

    ph = PhotonCounter(integration_time=integration_time)
    result = DynamicDiffuserResult(N1=N1, N2=N2, N3=N3)
    result.red_powers = []
    result.blue_powers = []

    o = get_optimizer()
    g = o.optimize(method=Optimizer.PARTITIONING, iterations=(o.macro_pixels_x_slm ** 2) * 200)

    RED_SAMPLE_DIST = 5

    for i in range(N1):
        print(f"N1: {i}")
        result.blue_powers.append((get_time(), get_blue_power(o)))

        _, _, power = ph.read_interesting()
        result.red_powers.append((get_time(), power))
        result.saveto(path)

    for i in range(N2):
        print(f"N2: {i}")
        next(g)
        result.blue_powers.append((get_time(), get_blue_power(o)))
        if i % RED_SAMPLE_DIST == 0:
            _, _, power = ph.read_interesting()
            result.red_powers.append((get_time(), power))
            result.saveto(path)

    for i in range(N3):
        print(f"N3: {i}")
        result.blue_powers.append((get_time(), get_blue_power(o)))

        _, _, power = ph.read_interesting()
        result.red_powers.append((get_time(), power))
        result.saveto(path)


if __name__ == "__main__":
    main()
