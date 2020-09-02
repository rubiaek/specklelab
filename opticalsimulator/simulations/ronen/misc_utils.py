import numpy as np


# From https://stackoverflow.com/questions/398299/looping-in-a-spiral/1555236
def spiral_motor(X, Y):
    x = y = 0
    dx = 0
    dy = -1
    for i in range(max(X, Y) ** 2):
        if (-X / 2 < x <= X / 2) and (-Y / 2 < y <= Y / 2):
            yield x, y

        if x == y or (x < 0 and x == -y) or (x > 0 and x == 1 - y):
            dx, dy = -dy, dx
        x, y = x + dx, y + dy


# Same source but slightly different
def spiral(X, Y):
    x = y = 0
    dx = 0
    dy = -1
    for i in range(max(X, Y)**2):
        if (-X/2 < x <= X/2) and (-Y/2 < y <= Y/2):
            xx = (x + round(X / 2 - 0.01)) % X
            yy = (y + round(Y / 2 - 0.01)) % Y

            yield xx, yy

        if x == y or (x < 0 and x == -y) or (x > 0 and x == 1-y):
            dx, dy = -dy, dx
        x, y = x+dx, y+dy


def test_spiral():
    N = 5
    M = 10
    A = np.zeros([N, M])
    q = 1
    for a, b in spiral(N, M):
        A[a, b] = q
        q += 1
        print(A, '\n')


if __name__ == '__main__':
    test_spiral()