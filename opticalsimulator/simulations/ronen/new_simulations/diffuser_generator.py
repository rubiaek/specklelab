import cv2
import numpy as np


def get_mask_diffuser_macro(micro_pixels_x, macro_pixels_x, micro_pixels_y=None, macro_pixels_y=None):
    micro_pixels_y = micro_pixels_y or micro_pixels_x
    macro_pixels_y = macro_pixels_y or macro_pixels_x
    A = 2*np.pi*np.random.rand(macro_pixels_x, macro_pixels_y)
    A2 = cv2.resize(A, (micro_pixels_x, micro_pixels_y), interpolation=cv2.INTER_NEAREST)

    return A2
