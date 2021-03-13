import numpy as np


class GridScan(object):
    def __init__(self, coincidences: np.ndarray, single1s: np.ndarray, single2s: np.ndarray,
                 xs: np.ndarray, ys: np.ndarray, zs: np.ndarray, integration_time: float):
        self.coincidences = coincidences
        self.single1s = single1s
        self.single2s = single2s
        self.xs = xs
        self.ys = ys
        self.zs = zs
        self.integration_time = integration_time

    def save(self, path):
        with open(path, 'wb') as f:
            np.savez(f,
                     coincidences=self.coincidences,
                     single1s=self.single1s,
                     single2s=self.single2s,
                     xs=self.xs,
                     ys=self.ys,
                     zs=self.zs,
                     integration_time=self.integration_time)


def load_results(path) -> GridScan:
    with open(path, 'rb') as f:
        data = np.load(f, allow_pickle=True)
        scan = GridScan(data['coincidences'],
                        data['single1s'],
                        data['single2s'],
                        data['xs'],
                        data['ys'],
                        data['zs'],
                        data['integration_time'])
    return scan


def create_empty_grid_scan(xs, ys, zs, integration_time):
    coincidence = -1 * np.ones((len(zs), len(ys), len(xs)))
    s1 = -1 * np.ones((len(zs), len(ys), len(xs)))
    s2 = -1 * np.ones((len(zs), len(ys), len(xs)))
    return GridScan(coincidence, s1, s2, xs, ys, zs, integration_time)
