import numpy as np
from matplotlib import pyplot as plt

from opticalsimulator import Borders
from opticalsimulator.simulations.alon.slm.basedevice import BaseSLMDevice
from opticalsimulator.simulations.alon.slm.monitordevice import MonitorSLMDevice
from opticalsimulator.simulations.alon.slm.sizeadapterdevice import SizeAdapterDevice
from opticalsimulator.simulations.alon.slm.slmcontroller import SLMController

configs = {
    1: {  # SLM no. 1 with 404nm
        'correction_path': r'F:\SLM-x13138-05\deformation_correction_pattern\CAL_LSH0801946_400nm.bmp',
        'alpha': 215,  # for 404nm, taken from the data sheet
        'pixels': (1272, 1024),
        'pixel_size': 12.5e-3,
        'monitor_position': (1913, -30),
        'monitor': 0,  # If using slmpy
        'active_mask_slice': np.index_exp[260:480, 640:740]
    },
    2: {  # SLM no. 2 with 404nm
        'correction_path': r'F:\SLM-x13138-01\deformation_correction_pattern\CAL_LSH0801676_400nm.bmp',
        'alpha': 95,  # for 404nm, taken from the data sheet
        'pixels': (1272, 1024),
        'pixel_size': 12.5e-3,
        'monitor_position': (3193, -30),
        'monitor': 2,  # If using slmpy
        'active_mask_slice': np.index_exp[330:550, 340:440]
    },
    3: {  # SLM no. 2 with 808nm
        'correction_path': r'F:\SLM-x13138-01\deformation_correction_pattern\CAL_LSH0801676_700nm.bmp',
        'alpha': 270,  # for 808nm, extrapolated from the data sheet.
        'pixels': (1272, 1024),
        'pixel_size': 12.5e-3,
        'monitor_position': (3193, -30),
        'monitor': 2,  # If using slmpy
        'active_mask_slice': np.index_exp[330:550, 340:440]
    }
}


def get_slm_device(config_num, active_area_only=False) -> BaseSLMDevice:
    config = configs[config_num]
    correction_pattern = load_correction_pattern(config['correction_path'])

    pixels_x, pixels_y = config['pixels']
    pixel_size = config['pixel_size']
    alpha = config['alpha']
    monitor_position_x, monitor_position_y = config['monitor_position']
    device = MonitorSLMDevice(pixels_x, pixels_y, pixel_size, pixel_size, alpha,
                              monitor_position_x, monitor_position_y, f'SLM{config_num}',
                              correction_pattern)

    if active_area_only:
        mask = config['active_mask_slice']
        borders = Borders(mask[0].start, mask[1].start, mask[0].stop, mask[1].stop)
        inner_device = SizeAdapterDevice(device, borders)
        return inner_device
    else:
        return device


def get_slm_controller(config_num, active_area_only=False) -> SLMController:
    return SLMController(get_slm_device(config_num, active_area_only))


def load_correction_pattern(path):
    return plt.imread(path)
