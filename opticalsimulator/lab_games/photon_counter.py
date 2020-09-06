import time
import struct
import serial

import numpy as np


class PhotonCounter(object):
    PKT_LEN = 41
    PKT_PER_SEC = 10

    W = np.zeros((8, 41))
    for j in range(0, 8):
        W[j, j * 5 + 1: (j + 1) * 5] = [1, 128, 16384, 2097152]

    def __init__(self, serial_port='COM1', integration_time=1):
        self.serial_port = serial_port
        self.ser = self.open_serial(serial_port)
        assert integration_time >= 0.2, 'PhotonCounter doesn\'t support integration_time<0.2'
        self.integration_time = integration_time

        # buffer size should place for enough packets in single integration time
        self.buffer_size = (self.PKT_PER_SEC * self.integration_time + 1) * self.PKT_LEN

    def open_serial(self, serial_port):
        ser = serial.Serial(baudrate=19200, timeout=2)
        ser.set_buffer_size(self.buffer_size)
        ser.setPort(self.serial_port)

        ser.open()

        return ser

    def read(self):
        """returns:
        Format of raw: \xff - 40 bytes of pkt - \xff - 40 bytes of pkt etc.
        Format of packet: unsigned int (4 bytes) \x00 unsigned int (4 bytes) \x00 etc.

        data: the data from each channel
        stds: standard deviations of each channel
        actual_exp_time: actual number of data packets read * 0.1 seconds.
        when calculating rate (counts per second), divide D/actual_exp_time.
        they are output seperately to allow correct averaging in calling function.

        To calculate the count per second the calling function should do data/actual_exp_time
        """

        self.ser.flush()
        time.sleep(self.integration_time)
        # This way we read the amount which is logical and only it, but if there isn't enough data we wait till timeout
        # raw = self.ser.read(self.buffer_size)

        # TODO: think more what is best
        # This way we read all, don't wait to timeout, but amount might be smaller or bigger than needed
        raw = self.ser.read_all()
        return self._parse(raw)

    @classmethod
    def _parse(cls, raw, option=3):
        # if less than 1 packet was captured - return zeros
        if len(raw) < 41:
            data = np.zeros(8, 1)
            stds = data
            actual_exp_time = 1
            return data, stds, actual_exp_time

        pkts = raw.split(b'\xff')
        pkts = [pkt for pkt in pkts if len(pkt) == 40]  # Remove bad packets
        pkts = pkts[1:]  # Remove first packet - apparently it tends to be bad (TODO: check this)
        actual_exp_time = len(pkts) * 0.1  # each pkt is 0.1 seconds

        if option == 1 or option == 2:
            all_datas = np.zeros((len(pkts), 8))
            for i, pkt in enumerate(pkts):
                if option == 1:
                    data = cls._pkt_to_data_naive(pkt)  # Return 8-tuple
                else:  # option == 2
                    data = cls._pkt_to_data(pkt)  # Return 8-tuple
                all_datas[i, :] = data
                """
                if np.max([pkt[4], pkt[9], pkt[14], pkt[19], pkt[24], pkt[29], pkt[34], pkt[39]]) > 0:
                    print(f'{i}: wierd')
                """

            final_data = np.sum(all_datas, 0)
            stds = np.std(all_datas, 0)
            return final_data, stds, actual_exp_time

        elif option == 3:
            final_data, stds = cls._all_pkts_to_datas(pkts)
            return final_data, stds, actual_exp_time

    @classmethod
    def _pkt_to_data_naive(cls, pkt):
        # Assuming 4bytes as signed int and 1 byte of padding
        return struct.unpack('<' + 'ix' * 8, pkt)

    @classmethod
    def _pkt_to_data(cls, pkt):
        # Assuming 4 bytes are relevant, and it's byte1*1 + byte2*16384 + byte3*16384 etc.
        arr = np.frombuffer(pkt, dtype=np.byte)
        channels = arr.reshape(8, 5)
        A, _ = np.meshgrid([1, 128, 16384, 2097152, 0], np.arange(8))
        channels = channels * A
        data = np.sum(channels, 1)
        return data

    @classmethod
    def _all_pkts_to_datas(cls, pkts):
        # Copied from matlab - don't understand. Seems to do the same logic as _pkt_to_data,
        # and actually also the same as struct.unpack... Let's leave it for now...
        buff = b'\xff' + b'\xff'.join(pkts)
        arr = np.frombuffer(buff, dtype=np.uint8)
        d_array = np.reshape(arr, (41, len(pkts)), order='F')

        D_0 = cls.W @ d_array  # Matrix multiplication
        D = np.sum(D_0, 1)
        s = np.std(D_0, 1, ddof=1)  # This is the way it was in matlab, and the default behavior of matlab

        return D, s


# This for debugging
# data = open('c:\\temp\\ronen_raw_stream_photon_counter.bin', 'rb').read()
# data = open('c:\\temp\\ronen_raw_stream2.bin', 'rb').read()
# print(PhotonCounter._parse(data, 3))
# print(PhotonCounter._parse(data, 2))
# print(PhotonCounter._parse(data, 1))
