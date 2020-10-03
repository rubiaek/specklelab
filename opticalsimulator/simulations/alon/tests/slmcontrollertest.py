import numpy as np
from matplotlib import pyplot as plt

from opticalsimulator import Borders
from opticalsimulator.simulations.alon.slm.monitordevice import MonitorSLMDevice
from opticalsimulator.simulations.alon.slm.sizeadapterdevice import SizeAdapterDevice
from opticalsimulator.simulations.alon.slm.slmcontroller import SLMController


def test_angular_spectrum_method():
    pixel_size = 12.5e-3
    outer_device = MonitorSLMDevice(800, 600, pixel_size, pixel_size, 100, 40, 400, 'slm1',
                                    allow_wavelength_overflow=False)

    # device.phase_grid = (np.pi * 2) / 10 * device.x_pixel_indexes
    device = SizeAdapterDevice(outer_device, Borders(10, 20, 700, 500))
    controller = SLMController(device)
    controller.put_angular_spectrum_method(25, 633e-6, 300)


def test_plot_phases():
    pixel_size = 12.5e-3
    outer_device = MonitorSLMDevice(800, 600, pixel_size, pixel_size, 100, 40, 400, 'slm1',
                                    allow_wavelength_overflow=False)

    # device.phase_grid = (np.pi * 2) / 10 * device.x_pixel_indexes
    device = SizeAdapterDevice(outer_device, Borders(10, 20, 700, 500))
    controller = SLMController(device)
    controller.plot_phase_mask()


def test_resize():
    pixel_size = 12.5e-3
    outer_device = MonitorSLMDevice(800, 600, pixel_size, pixel_size, 100, 40, 400, 'slm1',
                                    allow_wavelength_overflow=False)

    device = SizeAdapterDevice(outer_device, Borders(10, 20, 700, 500))
    controller = SLMController(device)
    controller.resize_and_put(np.random.random((5, 3)) * 2 * np.pi)


def main():
    # test_angular_spectrum_method()
    # test_plot_phases()
    test_resize()
    plt.show()


if __name__ == '__main__':
    main()
