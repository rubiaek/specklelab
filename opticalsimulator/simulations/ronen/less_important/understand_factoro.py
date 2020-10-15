import os
import datetime
import numpy as np
from opticalsimulator import RealSLMDevice
from opticalsimulator.simulations.ronen.photon_scan import only_beam_scan


def different_methods(slm1, slm2, A):

    slm1.alpha = 215  # Normal
    slm2.alpha = 95  # Normal
    slm1.normal()
    slm2.normal()
    slm1.restore_position(); slm2.restore_position()
    only_beam_scan(saveto_path=os.path.join(dir_path, "normal.scan"))

    slm1.alpha = 215
    slm2.alpha = 95
    slm1.normal()
    slm2.update_phase_in_active(A)
    slm1.restore_position(); slm2.restore_position()
    only_beam_scan(saveto_path=os.path.join(dir_path, "speckles.scan"))

    slm1.alpha = 215
    slm2.alpha = 95
    slm1.update_phase_in_active(np.fliplr(-A))
    slm2.update_phase_in_active(A)
    slm1.restore_position(); slm2.restore_position()
    only_beam_scan(saveto_path=os.path.join(dir_path, "blue_fix.scan"), integration_time=3)

    slm1.alpha = 215
    slm2.alpha = 135
    slm1.update_phase_in_active(np.fliplr(-A))
    slm2.update_phase_in_active(A)
    slm1.restore_position(); slm2.restore_position()
    only_beam_scan(saveto_path=os.path.join(dir_path, "diffuser_135_fix.scan"), integration_time=3)

    slm1.alpha = 215
    slm2.alpha = 95
    slm1.update_phase_in_active(np.fliplr(-A)*(95/135))
    slm2.update_phase_in_active(A)
    slm1.restore_position(); slm2.restore_position()
    only_beam_scan(saveto_path=os.path.join(dir_path, "slm_factor_fix.scan"), integration_time=3)

    slm1.alpha = 151
    slm2.alpha = 95
    slm1.update_phase_in_active(np.fliplr(-A))
    slm2.update_phase_in_active(A)
    slm1.restore_position(); slm2.restore_position()
    only_beam_scan(saveto_path=os.path.join(dir_path, "slm_alpha_fix.scan"), integration_time=3)

    slm1.alpha = 215
    slm2.alpha = 95
    slm1.update_phase_in_active(np.fliplr(-A)*(135/95))
    slm2.update_phase_in_active(A)
    slm1.restore_position(); slm2.restore_position()
    only_beam_scan(saveto_path=os.path.join(dir_path, "slm_wrong_factor_fix.scan"), integration_time=3)


def find_slm1_alpha(slm1, slm2, A):
    for alpha1 in [190, 200, 210, 220, 230, 240]:
        slm1.alpha = alpha1
        slm2.alpha = 95
        slm1.update_phase_in_active(np.fliplr(-A))
        slm2.update_phase_in_active(A)
        slm1.restore_position(); slm2.restore_position()
        only_beam_scan(saveto_path=os.path.join(dir_path, f"fix_alpha={alpha1}.scan"), integration_time=5)


def find_slm1_factor(slm1, slm2, A):
    for factor in [0.6, 0.7, 0.8, 0.85, 0.9, 1, 1.1, 1.2, 1.3]:
        slm1.update_phase_in_active(np.fliplr(-A)*factor)
        slm2.update_phase_in_active(A)
        slm1.restore_position(); slm2.restore_position()
        only_beam_scan(saveto_path=os.path.join(dir_path, f"fix_factor={factor}.scan"), integration_time=5)


timestamp = datetime.datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
dir_path = fr"C:\Users\Owner\Google Drive\People\Ronen\results\{timestamp}"
os.mkdir(dir_path)

slm1 = RealSLMDevice(1)
slm2 = RealSLMDevice(2, use_mirror=True)

A = 2 * np.pi * np.random.rand(9, 9)
# different_methods(slm1, slm2, A)
find_slm1_factor(slm1, slm2, A)
