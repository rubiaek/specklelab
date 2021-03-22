import numpy as np

from opticallab.projects.ronen.misc_utils import spiral_motor

try:
    import py_thorlabs_ctrl.kinesis
except ImportError:
    raise RuntimeError('cant use thorlabs apt')

SERIAL_PORT = "COM13"


class ZaberMotors(object):
    MAX_ABS_LOCATION = 300000
    MM_TO_ABS = 20997  # Moving 20997 in absolute moves 1 mm

    def __init__(self, serial_port=SERIAL_PORT, xy=True):

        try:
            from zaber_motion import Library, Units
            from zaber_motion.ascii import Connection
            Library.enable_device_db_store()
        except ImportError:
            print("can't use zaber motor")
            raise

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

    def spiral_scan(self, x_pixels, y_pixels, abs_beginning_x=MAX_ABS_LOCATION / 2,
                    abs_beginning_y=MAX_ABS_LOCATION / 2,
                    pixel_size=0.5):
        # Pixel Size in mm

        self.x_ax.move_absolute(abs_beginning_x)
        self.y_ax.move_absolute(abs_beginning_y)

        for (dx, dy) in spiral_motor(x_pixels, y_pixels):
            cur_x, cur_y = self.get_position()
            next_x = abs_beginning_x + dx * self.MM_TO_ABS
            next_y = abs_beginning_y + dy * self.MM_TO_ABS
            if np.abs(cur_x - next_x) > pixel_size / 10:
                self.x_ax.move_absolute(next_x)
            if np.abs(cur_y - next_y) > pixel_size / 10:
                self.y_ax.move_absolute(next_y)

    def close(self):
        self.con.close()


class ThorLabsMotors(object):
    """
    Uses this library to communicate with the motors:
    https://github.com/rwalle/py_thorlabs_ctrl
    Note: I (Alon) changed a little bit the library itself

    All units here are in mm
    """

    _KINESIS_PATH = r'C:\Program Files\Thorlabs\Kinesis'

    def __init__(self):
        py_thorlabs_ctrl.kinesis.init(self._KINESIS_PATH)
        from py_thorlabs_ctrl.kinesis.motor import KCubeDCServo
        from py_thorlabs_ctrl.kinesis.motor import KCubeStepper
        self._KCubeDCServo = KCubeDCServo

        self.x_motor = self._create_motor(26001271, KCubeStepper)
        self.y_motor = self._create_motor(27500306, KCubeDCServo)
        self.z_motor = self._create_motor(27501989, KCubeDCServo)

        self._moving_timeout = 20 * 1000  # In milliseconds

    def _create_motor(self, serial_number, motor_class):
        kcube = motor_class(serial_number)
        kcube.create()
        kcube.enable()
        return kcube

    def move_relative(self, motor, mms):
        """move in mm units"""
        motor.move_relative(float(mms), self._moving_timeout)

    def move_absolute(self, motor, location):
        """Location in mms"""
        # Note: location may be float or numpy.float64, but if it is numpy.float64, the motor doesn't move to the
        # right place. For example, moving to 12.5 will result in moving to 12.0. This is why we have to convert
        # the type here
        motor.move_absolute(float(location), self._moving_timeout)

    def move_x_relative(self, mms):
        self.move_relative(self.x_motor, mms)

    def move_y_relative(self, mms):
        self.move_relative(self.y_motor, mms)

    def move_x_absolute(self, location):
        self.move_absolute(self.x_motor, location)

    def move_y_absolute(self, location):
        self.move_absolute(self.y_motor, location)

    def move_z_absolute(self, location):
        self.move_absolute(self.z_motor, location)

    def close(self):
        for motor in [self.x_motor, self.y_motor, self.z_motor]:
            motor.disconnect()
