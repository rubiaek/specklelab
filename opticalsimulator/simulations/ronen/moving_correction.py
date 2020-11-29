import numpy as np
import time
from opticalsimulator.lab_games.photon_counter import PhotonCounter
from opticalsimulator.lab_games.motor import ThorLabsMotors
from opticalsimulator.simulations.ronen.optimize import Optimizer
from opticalsimulator.results import DynamicDiffuserResult

LOGS_DIR = "C:\\temp"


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
    N2 = 200
    N3 = 100
    integration_time = 10

    path = fr'C:\Users\Owner\Google Drive\People\Ronen\results\temp\\{int(time.time())}dynamic_diffuser.ddr'

    ph = PhotonCounter(integration_time=integration_time)
    result = DynamicDiffuserResult(N1=N1, N2=N2, N3=N3)
    result.red_powers = []

    o = get_optimizer()
    g = o.optimize(method=Optimizer.PARTITIONING, iterations=(o.macro_pixels_x_slm ** 2) * 200)

    RED_SAMPLE_DIST = 5

    # TODO: make this more time dt consistent?
    for i in range(N1):
        print(f"N1: {i}")
        if i % RED_SAMPLE_DIST == 0:
            _, _, power = ph.read_interesting()
            result.red_powers.append(power)
            result.saveto(path)
        else:
            result.red_powers.append(result.red_powers[-1])

    for i in range(N2):
        print(f"N2: {i}")
        result.blue_powers = next(g)
        if i % RED_SAMPLE_DIST == 0:
            _, _, power = ph.read_interesting()
            result.red_powers.append(power)
            result.saveto(path)
        else:
            result.red_powers.append(result.red_powers[-1])

    for i in range(N3):
        print(f"N3: {i}")
        im = o.get_image()
        power = o.power_at_target(im) * o.power_scaling_factor
        result.blue_powers.append(power)

        if i % RED_SAMPLE_DIST == 0:
            _, _, power = ph.read_interesting()
            result.red_powers.append(power)
            result.saveto(path)
        else:
            result.red_powers.append(result.red_powers[-1])


if __name__ == "__main__":
    main()
