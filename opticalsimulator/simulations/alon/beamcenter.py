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
    roi = Borders(-camera_size / 2, -camera_size / 2, camera_size / 2, camera_size / 2)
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
        self.phase_map[:, x:] = 0
        self.phase_map[:, :x] = np.pi
        self.update_phase_map()

    def put_x_strip(self, start_x, end_x):
        start_x = int(start_x)
        end_x = int(end_x)
        self.phase_map[:, :] = 0
        self.phase_map[:, start_x:end_x] = np.pi
        self.update_phase_map()

    def put_y_step(self, y):
        y = int(y)
        self.phase_map[y:, :] = np.pi
        self.phase_map[:y, :] = 0
        self.update_phase_map()

    def put_y_strip(self, start_y, end_y):
        start_y = int(start_y)
        end_y = int(end_y)
        self.phase_map[:, :] = np.pi
        self.phase_map[start_y:end_y, :] = 0
        self.update_phase_map()

    def update_phase_map(self):
        self.device.update_phase(self.phase_map)
        time.sleep(0.2)


def find_beam_center_using_step_phase_in_lab_x():
    fig, axes = plt.subplots(3, 5)
    slm_device = RealSLMDeviceAdapter()
    # roi = Borders(360, 260, 450, 320)
    roi = Borders(0, 0, 640, 480)

    camera = VimbaCamera(1, borders=roi)
    # for x, ax in zip(np.linspace(0, 1272, 15), axes.flat):
    # for x, ax in zip(np.linspace(600, 700, 15), axes.flat):
    for x, ax in zip(np.linspace(630, 670, 15), axes.flat):
        slm_device.put_x_step(int(x))
        ax.set_title(f'x={int(x)}')
        im = camera.get_image()
        ax.imshow(im, vmin=0, vmax=255)

    plt.show()


def find_beam_center_using_step_phase_in_lab_y():
    fig, axes = plt.subplots(3, 5)
    slm_device = RealSLMDeviceAdapter()
    # roi = Borders(360, 260, 450, 320)
    roi = Borders(0, 0, 440, 344)

    with VimbaCamera(1, borders=roi) as camera:
        for y, ax in zip(np.linspace(0, 1024, 15), axes.flat):
        # for y, ax in zip(np.linspace(250, 300, 15), axes.flat):
            slm_device.put_y_step(int(y))
            ax.set_title(f'y={int(y)}')
            im = camera.get_image()
            ax.imshow(im, vmin=0, vmax=255)

    plt.show()


def tests():
    slm_device = RealSLMDeviceAdapter()
    # slm_device.put_x_step(1272)
    slm_device.put_x_step(600)
    plt.show()


def main():
    # find_beam_center_using_step_phase()
    find_beam_center_using_step_phase_in_lab_x()
    # tests()



if __name__ == '__main__':
    main()
