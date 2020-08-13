import matplotlib.axes
import numpy as np

from opticalsimulator.elements.general import FieldGrid, Borders, OpticalDevice


class Camera(OpticalDevice):
    def apply(self, f: FieldGrid):
        self.show(f)

    def show(self, f: FieldGrid):
        raise NotImplementedError()


class BasicCamera(Camera):
    def __init__(self, name, ax: matplotlib.axes.Axes, borders: Borders = None):
        self.name = name
        self.ax = ax
        self.borders = borders

    def show(self, f: FieldGrid):
        intensity = self.get_image(f)
        if self.borders is not None:
            f = self.crop_to_borders(f)

        self.ax.clear()
        self.ax.pcolormesh(f.Xs, f.Ys, intensity, shading='nearest')
        intensity = np.abs(f.Es) ** 2
        self.ax.pcolormesh(f.Xs, f.Ys, intensity, shading='nearest', vmax=1500e7)
        self.ax.set_title(self.name)
        self.ax.figure.show()
        self.ax.figure.canvas.flush_events()

    def get_image(self, f: FieldGrid):
        intensity = np.abs(f.Es) ** 2
        return intensity

    def crop_to_borders(self, field: FieldGrid):
        xs = field.Xs[0, :]
        ys = field.Ys[:, 0]

        min_x_index = np.where(xs > self.borders.min_x)[0][0]
        max_x_index = np.where(xs < self.borders.max_x)[0][-1]
        min_y_index = np.where(ys > self.borders.min_y)[0][0]
        max_y_index = np.where(ys < self.borders.max_y)[0][-1]
        return FieldGrid(field.Xs[min_x_index:max_x_index, min_y_index:max_y_index],
                         field.Ys[min_x_index:max_x_index, min_y_index:max_y_index],
                         field.Es[min_x_index:max_x_index, min_y_index:max_y_index])
