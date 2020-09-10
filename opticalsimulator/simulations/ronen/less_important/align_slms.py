import cv2
import numpy as np
import matplotlib.pyplot as plt

from opticalsimulator import RealSLMDevice


# SLM1 beam:
# rows 470 <--> 770
# cols 570 <--> 770

# SLM2 beam:
# rows 270 <--> 570
# cols 520 <--> 720


def main():
    # Doesn't work...
    slm1 = RealSLMDevice(1)
    slm2 = RealSLMDevice(2)

    phase_mask = 2 * np.pi * np.random.rand(4,4)
    phase_mask = cv2.resize(phase_mask, (200, 300), interpolation=cv2.INTER_AREA)
    anti_phase_mask = 2*np.pi - phase_mask

    z_phase = np.zeros((slm1.correction.shape[0], slm1.correction.shape[1]))

    phase1 = z_phase.copy()
    phase1[470:770, 570:770] = phase_mask

    phase2 = z_phase.copy()
    phase2[270:570, 520:720] = anti_phase_mask

    slm1.update_phase(phase1)
    slm2.update_phase(phase2)


if __name__ == '__main__':
    main()
    plt.show()
