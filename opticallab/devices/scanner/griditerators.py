import itertools


class GridIterator(object):
    def iterate(self) -> (int, int, int):
        raise NotImplementedError()


class SpiralIterator(GridIterator):
    def __init__(self, x_pixels, y_pixels, z_pixels):
        self.x_pixels = x_pixels
        self.y_pixels = y_pixels
        self.z_pixels = z_pixels

    def iterate(self) -> (int, int, int):
        for x, y, z in self._iterate_spiral():
            # Make sure we are inside the boundaries
            if 0 <= x < self.x_pixels and 0 <= y < self.y_pixels:
                yield x, y, z

    def _iterate_spiral(self):
        edge_size = 0
        direction = 0
        for z in range(self.z_pixels):
            x = int(self.x_pixels / 2)
            y = int(self.y_pixels / 2)
            yield x, y, z

            while x >= 0 or y >= 0:
                if direction == 0:
                    edge_size += 1
                    for i in range(edge_size):
                        x += 1
                        yield x, y, z
                elif direction == 1:
                    for i in range(edge_size):
                        y -= 1
                        yield x, y, z
                elif direction == 2:
                    edge_size += 1
                    for i in range(edge_size):
                        x -= 1
                        yield x, y, z
                elif direction == 3:
                    for i in range(edge_size):
                        y += 1
                        yield x, y, z

                direction += 1
                direction = direction % 4


class AxisIterator(GridIterator):
    def __init__(self, x_pixels, y_pixels, z_pixels, order):
        self.x_pixels = x_pixels
        self.y_pixels = y_pixels
        self.z_pixels = z_pixels

        self._maxes = (self.x_pixels, self.y_pixels, self.z_pixels)
        self._starts = [-1, -1, -1]
        self._ends = [-1, -1, -1]
        self._steps = [-1, -1, -1]
        self._axis_order = [-1, -1, -1]

        self._parse_axis_and_direction(order[0:2], 0)
        self._parse_axis_and_direction(order[2:4], 1)
        self._parse_axis_and_direction(order[4:6], 2)

    def _parse_axis_and_direction(self, name_direction_str, ax_order):
        axis_name = name_direction_str[0]
        direction = name_direction_str[1]
        axis_name_to_index = {'x': 0, 'y': 1, 'z': 2}
        axis_index = axis_name_to_index[axis_name]
        self._axis_order[ax_order] = axis_index

        if direction == '+':
            self._starts[axis_index] = 0
            self._ends[axis_index] = self._maxes[axis_index]
            self._steps[axis_index] = 1
        elif direction == '-':
            self._starts[axis_index] = self._maxes[axis_index] - 1
            self._ends[axis_index] = -1
            self._steps[axis_index] = -1
        else:
            raise ValueError(f'Direction can only be +-. Got {direction}')

    def iterate(self) -> (int, int, int):
        ranges = [range(self._starts[i], self._ends[i], self._steps[i]) for i in self._axis_order]
        ranges.reverse()
        for a, b, c in itertools.product(*ranges):
            l = (c, b, a)
            yield l[self._axis_order[0]], l[self._axis_order[1]], l[self._axis_order[2]]
