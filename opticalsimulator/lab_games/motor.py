import numpy as np
from zaber_motion import Library, Units
from zaber_motion.ascii import Connection

from opticalsimulator.simulations.ronen.misc_utils import spiral_motor

Library.enable_device_db_store()

SERIAL_PORT = "COM13"


class ZaberMotors(object):
    MAX_ABS_LOCATION = 300000
    MM_TO_ABS = 20997  # Moving 20997 in absolute moves 1 mm

    def __init__(self, serial_port=SERIAL_PORT, xy=True):

        self.con = Connection.open_serial_port(serial_port)
        self.device_list = self.con.detect_devices()
        self.ax_list = [dev.get_axis(1) for dev in self.device_list]
        self.xy = xy
        if xy:
            self.x_device, self.y_device = self.device_list
            self.x_ax, self.y_ax = self.ax_list

    def move_relative(self, ax, mms):
        # move in mm units
        ax.move_relative(mms, Units.LENGTH_MILLIMETRES)

    def move_x(self, mms):
        if not self.xy:
            raise Exception('this will work only if self.xy ! ')
        self.move_relative(self.x_ax, mms)

    def move_y(self, mms):
        if not self.xy:
            raise Exception('this will work only if self.xy ! ')
        self.move_relative(self.y_ax, mms)

    def home(self):
        for ax in self.ax_list:
            ax.home()

    def get_position(self):
        return [ax.get_position() for ax in self.ax_list]

    def spiral_scan(self, x_pixels, y_pixels, abs_beginning_x=MAX_ABS_LOCATION/2, abs_beginning_y=MAX_ABS_LOCATION/2,
                    pixel_size=0.5):
        # Pixel Size in mm

        self.x_ax.move_absolute(abs_beginning_x)
        self.y_ax.move_absolute(abs_beginning_y)

        for (dx, dy) in spiral_motor(x_pixels, y_pixels):
            cur_x, cur_y = self.get_position()
            next_x = abs_beginning_x + dx*self.MM_TO_ABS
            next_y = abs_beginning_y + dy*self.MM_TO_ABS
            if np.abs(cur_x - next_x) > pixel_size / 10:
                self.x_ax.move_absolute(next_x)
            if np.abs(cur_y - next_y) > pixel_size / 10:
                self.y_ax.move_absolute(next_y)

    def close(self):
        self.con.close()
