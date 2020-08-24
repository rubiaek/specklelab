from opticalsimulator.elements import *
import matplotlib.pyplot as plt
from skimage import filters
from skimage.measure import regionprops
import time


# Results:
# SLM1: (675, 612) +-3
# SLM2: (546, 418) +-5


def get_center_of_mass(image):
    # From https://stackoverflow.com/questions/48888239/finding-the-center-of-mass-in-an-image
    threshold_value = filters.threshold_otsu(image)
    labeled_foreground = (image > threshold_value).astype(int)
    properties = regionprops(labeled_foreground, image)
    center_of_mass = properties[0].centroid
    # weighted_center_of_mass = properties[0].weighted_centroid
    return center_of_mass


def find_center_x(slm, cam):
    fig, ax = plt.subplots()
    ax.set_title('Find Center X')
    # for x in np.linspace(670, 680, 11): # SLM1
    for x in np.linspace(542, 552, 11):  # SLM2
        print(f'x:{x}')
        slm.pi_step(int(x))
        # slm1.pi_step_y(int(x))
        time.sleep(0.5)

        im = cam.get_image()
        row_c, col_c = get_center_of_mass(im)
        row_c = int(row_c)
        col_c = int(col_c)
        width = 8
        row_slice = im[row_c, col_c-width:col_c+width]
        ax.plot(row_slice, label=x)
        fig.show()
    ax.legend()


def find_center_y(slm, cam):
    fig, ax = plt.subplots()
    ax.set_title('Find Center Y')
    # for y in np.linspace(604, 614, 11):  # SLM1
    for y in np.linspace(410, 422, 7):  # SLM2
        print(f'y:{y}')
        slm.pi_step_y(int(y))
        # slm1.pi_step_y(int(y))
        time.sleep(0.5)

        im = cam.get_image()
        row_c, col_c = get_center_of_mass(im)
        row_c = int(row_c)
        col_c = int(col_c)
        width = 8
        col_slice = im[row_c-width:row_c+width, col_c]
        ax.plot(col_slice, label=y)
        fig.show()
    ax.legend()


def centers():
    slm1 = RealSLMDevice(1)
    slm2 = RealSLMDevice(2)
    cam = VimbaCamera(1, exposure_time=150)  # micro-s

    # find_center_x(slm1, cam)
    find_center_y(slm2, cam)


if __name__ == '__main__':
    centers()
    plt.show()
