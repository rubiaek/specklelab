import logging

import rpyc.lib
from matplotlib import pyplot as plt
from rpyc.utils.server import OneShotServer

from opticalsimulator.simulations.alon.slm.monitorimagewriter import MonitorImageWriter

PIXELS = (1272, 1024)
MONITOR1_POSITION = (10, 30)
MONITOR2_POSITION = (103, 30)


# MONITOR1_POSITION = (1913, -30)
# MONITOR2_POSITION = (3193, -30)
# image_writer1 = MonitorImageWriter(PIXELS[0], PIXELS[1], MONITOR1_POSITION[0], MONITOR1_POSITION[1], 'slm1')
# image_writer2 = MonitorImageWriter(PIXELS[0], PIXELS[1], MONITOR2_POSITION[0], MONITOR2_POSITION[1], 'slm2')


# noinspection PyMethodMayBeStatic
class LabService(rpyc.SlaveService):
    def on_connect(self, conn):
        super(LabService, self).on_connect(conn)
        self.image_writer1 = MonitorImageWriter(PIXELS[0], PIXELS[1], MONITOR1_POSITION[0], MONITOR1_POSITION[1],
                                                'slm1')
        self.image_writer2 = MonitorImageWriter(PIXELS[0], PIXELS[1], MONITOR2_POSITION[0], MONITOR2_POSITION[1],
                                                'slm2')
        self.pause()

    def on_disconnect(self, conn):
        super(LabService, self).on_disconnect(conn)
        self.image_writer1.close()
        self.image_writer2.close()

    def get_monitor1(self):
        return self.image_writer1

    def get_monitor2(self):
        return self.image_writer2

    def pause(self, time=0.05):
        plt.pause(time)


if __name__ == "__main__":

    logging.basicConfig()
    rpyc_logger = logging.getLogger('LAB/18861')
    rpyc_logger.setLevel('DEBUG')
    while True:
        # Using OneShotServer means that matplotlib is running on main thread. Otherwise, things don't work
        t = OneShotServer(LabService, port=18861)
        t.start()
