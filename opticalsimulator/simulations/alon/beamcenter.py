import time

import numpy as np
from matplotlib import pyplot as plt

from opticalsimulator import SLMDevice, Borders, RealSLMDevice, VimbaCamera
from opticalsimulator.simulations.alon import slmsimulators


class StepSLMDevice(SLMDevice):
    def __init__(self):
        self.x_step = 0

    def get_phases(self, xs, ys):
        return np.pi * (xs > self.x_step)


def find_beam_center_using_step_phase():
    camera_size = 0.05
    roi = Borders(-camera_size/2, -camera_size/2, camera_size/2, camera_size/2)
    slm_device = StepSLMDevice()
    fig, axes = plt.subplots(3, 5)
    for x, ax in zip(np.linspace(-1, 1, 15), axes.flat):
        slm_device.x_step = x
        simulator = slmsimulators.SLMSimulator(slm_device, ax, roi)
        simulator.simulate()
        ax.set_title(f'x={x}')

    plt.show()


class RealSLMDeviceAdapter(object):
    def __init__(self):
        self.device = RealSLMDevice()
        self.phase_map = np.zeros((1024, 1272))

    def put_x_step(self, x):
        x = int(x)
        self.phase_map[:x] = 0
        self.phase_map[x:] = np.pi
        self.device.update_phase(self.phase_map)
        time.sleep(0.2)


def find_beam_center_using_step_phase_in_lab():
    fig, axes = plt.subplots(3, 5)
    slm_device = RealSLMDeviceAdapter()
    camera = VimbaCamera(1)
    for x, ax in zip(np.linspace(0, 1024, 4), axes.flat):
        slm_device.put_x_step(int(x))
        ax.set_title(f'x={int(x)}')
        im = camera.get_image()
        ax.imshow(im, vmin=0, vmax=255)

    plt.show()


def main():
    # find_beam_center_using_step_phase()
    find_beam_center_using_step_phase_in_lab()


if __name__ == '__main__':
    main()
