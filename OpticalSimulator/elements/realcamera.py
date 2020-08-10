from vimba import * 
import numpy as np 
import matplotlib.pyplot as plt 


class VimbaCamera(object):
with Vimba.get_instance() as vimba:
    cams = vimba.get_all_cameras()
    cam = cams[1] 
    with cam as cam:
        frame = cam.get_frame()
        im = frame.as_numpy_ndarray()[:, :, 0]
        plt.imshow(frame)
        plt.show()
