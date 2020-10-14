import rpyc.lib

from opticalsimulator.simulations.alon.slm.monitorimagewriter import MonitorImageWriter
# import matplotlib as mpl; mpl.use('TkAgg')
PIXELS = (1272, 1024)
MONITOR1_POSITION = (10, 30)
MONITOR2_POSITION = (103, 30)
# MONITOR1_POSITION = (1913, -30)
# MONITOR2_POSITION = (3193, -30)
image_writer1 = MonitorImageWriter(PIXELS[0], PIXELS[1], MONITOR1_POSITION[0], MONITOR1_POSITION[1], 'slm1')
image_writer2 = MonitorImageWriter(PIXELS[0], PIXELS[1], MONITOR2_POSITION[0], MONITOR2_POSITION[1], 'slm2')


# noinspection PyMethodMayBeStatic
class MyService(rpyc.SlaveService):
    def get_monitor1(self):
        return image_writer1

    def get_monitor2(self):
        return image_writer2


if __name__ == "__main__":
    from rpyc.utils.server import ThreadedServer

    rpyc.lib.setup_logger()
    t = ThreadedServer(MyService, port=18861)
    t.start()
