import numpy as np
from matplotlib import pyplot as plt

from opticalsimulator import Borders
from opticalsimulator.simulations.alon.slm.monitordevice import MonitorSLMDevice
from opticalsimulator.simulations.alon.slm.sizeadapterdevice import SizeAdapterDevice


def test_monitor_device():
    device = MonitorSLMDevice(200, 400, 3, 3, 100, 40, 400, 'slm1')
    device.phase_grid = (np.pi * 2) / 10 * device.x_pixel_indexes
    device.update()


def test_size_adapter_same_size():
    outer_device = MonitorSLMDevice(800, 600, 3, 3, 100, 40, 400, 'slm1')

    # device.phase_grid = (np.pi * 2) / 10 * device.x_pixel_indexes
    device = SizeAdapterDevice(outer_device, Borders(10, 20, 200, 300))
    device.phase_grid = (np.pi * 2) / 10 * device.y_pixel_indexes
    device.update()


def test_size_adapter_macro_pixels():
    outer_device = MonitorSLMDevice(800, 600, 3, 3, 100, 40, 400, 'slm1')
    # device.phase_grid = (np.pi * 2) / 10 * device.x_pixel_indexes
    device = SizeAdapterDevice(outer_device, Borders(10, 20, 10 + 200, 20 + 300), 30, 10)
    device.phase_grid = (np.pi * 2) / 10 * device.x_pixel_indexes
    device.update()


def test_close():
    device = MonitorSLMDevice(200, 400, 3, 3, 100, 40, 400, 'slm1')
    device.phase_grid = (np.pi * 2) / 10 * device.x_pixel_indexes
    device.update()
    plt.pause(1)
    device.close()


def test_wavelength_overflow():
    device1 = MonitorSLMDevice(800, 600, 3, 3, 100, 40, 400, 'slm1 - NO overflow')
    device2 = MonitorSLMDevice(800, 600, 3, 3, 100, 40, 400, 'slm2 - WITH overflow', allow_wavelength_overflow=True)
    device1.phase_grid = (np.pi * 2) / 10 * device1.x_pixel_indexes
    device2.phase_grid = (np.pi * 2) / 10 * device2.x_pixel_indexes
    device1.update()
    device2.update()


def main():
    # mpl.use('TkAgg')
    # test_monitor_device()
    # test_size_adapter_same_size()
    # test_size_adapter_macro_pixels()
    # test_close()
    test_wavelength_overflow()
    plt.show()


if __name__ == '__main__':
    main()
