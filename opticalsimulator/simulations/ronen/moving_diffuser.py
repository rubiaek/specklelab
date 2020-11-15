import time
from opticalsimulator.elements.realslm import RealSLMDevice
from opticalsimulator.simulations.ronen.new_simulations.get_kolmogorov import get_kolmogorov

ITER_TIME = 2.5
ITERS_PER_PIXEL_MOTION = 20
SLEEP_BETWEEN = ITER_TIME * ITERS_PER_PIXEL_MOTION


def main():
    # Diffuser
    slm2 = RealSLMDevice(2, use_mirror=True)

    MUL_X = 10
    MUL_Y = 10

    cn2 = 1e-15
    L = 1e3

    A = get_kolmogorov(N_x=slm2.active_x_pixels * MUL_X, N_y=slm2.active_y_pixels * MUL_Y,
                       pixel_size_x=slm2.pixel_size_x,
                       pixel_size_y=slm2.pixel_size_y,
                       cn2=cn2, L=L)

    i = 0
    while True:
        phase = A[i: i+slm2.active_y_pixels, i: i+slm2.active_x_pixels]
        slm2.update_phase_in_active(phase)
        SLEEP_BETWEEN = 0.2
        time.sleep(SLEEP_BETWEEN)
        i += 1


if __name__ == "__main__":
    main()
