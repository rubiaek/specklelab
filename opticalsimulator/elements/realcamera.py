from opticalsimulator.elements.general import Borders, OpticalDevice

try:
    from vimba import Vimba
except ImportError:
    print("can't use vimbacamera")
import numpy as np 
import matplotlib.pyplot as plt 


class VimbaCamera(OpticalDevice):
    def __init__(self, camera_num, exposure_time=1000, borders : Borders = None):
        '''
            You can check camera_num using vimb.get_all_cameras()[0].get_model()
        '''
        self.camera_num = camera_num 
        self.borders=None 
        
        self._vimb = Vimba.get_instance()
        self._vimb.__enter__()
        self._cam = self._vimb.get_all_cameras()[camera_num]
        self._cam.__enter__()

        self.set_exposure_time(exposure_time)
        if borders:
            self.set_borders(borders)

    def get_image(self):
        frame = self._cam.get_frame()
        im = frame.as_numpy_ndarray()[:, :, 0]
        return im 

    def show_image(self):
        im = self.get_image()
        fig, axes = plt.subplots()
        axes.imshow(im)
        fig.show()

    def get_exposure_time(self):
        return self._cam.ExposureTime.get()

    def set_exposure_time(self, exposure_time):
        return self._cam.ExposureTime.set(exposure_time)
       
    def set_borders(self, borders : Borders):
        self._cam.OffsetX.set(borders.min_x)
        self._cam.OffsetY.set(borders.min_y)
        self._cam.Width.set(borders.max_x - borders.min_x )
        self._cam.Height.set(borders.max_y - borders.min_y )

    def get_borders(self) -> Borders: 
        borders = Borders(0, 0, 0, 0)
        borders.min_x = self._cam.OffsetX.get()
        borders.min_y = self._cam.OffsetY.get()
        borders.max_x = borders.min_x + self._cam.Width.get()
        borders.max_y = borders.min_y  + self._cam.Height.get()
        return borders

    def close(self):
        self._cam.__exit__(0,0,0)
        self._vimb.__exit__(0,0,0)
