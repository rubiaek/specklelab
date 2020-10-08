import datetime
import os

import numpy as np
import scipy.special
from matplotlib import pyplot as plt

import opticalsimulator
from opticalsimulator import Borders, VimbaCamera
from opticalsimulator.simulations.alon.randomwalks.general_function_encoder import Encoder
from opticalsimulator.simulations.alon.slm import lcosphasemask, labslm
from opticalsimulator.simulations.alon.slm.labslm import get_slm_device
from opticalsimulator.simulations.alon.slm.monitordevice import MonitorSLMDevice
from opticalsimulator.simulations.alon.slm.simulationdevice import SimulationSLMDevice
from opticalsimulator.simulations.alon.slm.slmcontroller import SLMController

f = 300
wavelength = 400e-6
encoding_method = 0

RESULTS_BASE_DIR = r"C:\Users\Owner\Google Drive\People\Alon"

slm1, grating1, inner_slm1 = None, None, None
slm2, grating2, inner_slm2 = None, None, None
controller1, inner_controller1 = None, None
controller2, inner_controller2 = None, None


def initialize():
    global slm1, grating1, inner_slm1, slm2, grating2, inner_slm2, \
        controller1, inner_controller1, controller2, inner_controller2
    slm1, grating1, inner_slm1 = get_slm_device(1)
    slm2, grating2, inner_slm2 = get_slm_device(2)
    controller1, inner_controller1 = SLMController(grating1), SLMController(inner_slm1)
    controller2, inner_controller2 = SLMController(grating2), SLMController(inner_slm2)

    plt.pause(0.5)
    slm1.restore_position()
    slm2.restore_position()


def put_bessel_on_slm(slm_device, alpha=20, sigma=0.3, d=130e-3, diffraction_angle=np.pi * 3 / 4, general_d=0,
                      global_phase=1.2):
    encoder = Encoder()
    # encoder.should_plot_debug = True
    # encoder.should_plot_phase_mask = True
    encoder.set_diffraction_grating(d, diffraction_angle)
    encoder.set_general_grating(-general_d, diffraction_angle)
    encoder.global_phase = global_phase

    def y_bessel_func(xs, ys): return scipy.special.jv(0, alpha * ys) * np.exp(
        -(xs ** 2 + ys ** 2) / (2 * sigma ** 2))

    encoder.encode_fourier(slm_device, y_bessel_func, encoding_method, f, wavelength)
    slm_device.update()


def put_propagation_pattern(slm_device, distance):
    controller = SLMController(slm_device)
    controller.put_angular_spectrum_method(distance, wavelength, f)


def plot_phase_masks():
    pixel_size_x, pixel_size_y = 12.5e-3, 12.5e-3
    pixels_x = 740 - 640
    pixels_y = 480 - 260
    borders = Borders(0, 0, pixels_x * pixel_size_x, pixels_y * pixel_size_y)
    slm = SimulationSLMDevice(borders, pixels_x, pixels_y)
    put_bessel_on_slm(slm)
    controller = SLMController(slm)
    fig, ax = controller.plot_phase_mask()
    ax.set_title('slm1 phase mask - Bessel Fourier')

    pixels_x = 440 - 340
    pixels_y = 550 - 330
    borders = Borders(0, 0, pixels_x * pixel_size_x, pixels_y * pixel_size_y)
    slm = SimulationSLMDevice(borders, pixels_x, pixels_y)
    put_propagation_pattern(slm, 30)
    controller = SLMController(slm)
    fig, ax = controller.plot_phase_mask()
    ax.set_title('slm2 phase mask - Angular Spectrum Propagation')


def propagate_bessel():
    global encoding_method
    # From what I found, grating doesn't help...

    # Units in mm, as always
    max_distance = 300
    dz = 10
    encoding_method = 1

    exposure_time = 400000  # In micro-sec, which is a lot...

    timestamp = datetime.datetime.now().strftime('%Y_%m_%d_%H_%M_%S')
    results_dir = os.path.join(RESULTS_BASE_DIR, timestamp)
    os.mkdir(results_dir)

    with VimbaCamera(0, exposure_time) as cam:
        # Put the bessel:
        put_bessel_on_slm(inner_slm1, sigma=0.4, alpha=30, d=80e-3, diffraction_angle=np.pi * 4 / 5, global_phase=0)
        assert isinstance(slm1, MonitorSLMDevice)
        assert isinstance(slm2, MonitorSLMDevice)
        phase_mask = slm1.get_lcos_phase_mask()
        phase_mask.save_phase_mask(os.path.join(results_dir, 'slm1_bessel.npz'))

        for z in np.arange(0, max_distance, dz):
            print(f'Propagating z={z}')
            put_propagation_pattern(inner_slm2, z)
            phase_mask = slm2.get_lcos_phase_mask()
            mask_name = f'slm2_prop={int(z)}.npz'
            phase_mask.save_phase_mask(os.path.join(results_dir, mask_name))

            plt.pause(0.5)
            pic_name = f'z={int(z)}.npz'
            cam.save_image(os.path.join(results_dir, pic_name))


def analyze():
    mask = labslm.configs[1]['active_mask_slice']
    slm1_borders = Borders(mask[1].start, mask[0].start, mask[1].stop, mask[0].stop)

    mask = labslm.configs[2]['active_mask_slice']
    slm2_borders = Borders(mask[1].start, mask[0].start, mask[1].stop, mask[0].stop)

    dir1 = '2020_10_08_01_06_29'
    dir2 = '2020_10_08_01_18_35'
    dir3 = '2020_10_08_02_51_04'
    results_dir = os.path.join(opticalsimulator.__path__[0], r'../../Results', dir3)
    results_dir = os.path.abspath(results_dir)
    output_dir = os.path.join(results_dir, 'analyzed')
    if not os.path.exists(output_dir):
        os.mkdir(output_dir)

    def save_slm1_bessel():
        mask = lcosphasemask.load(os.path.join(results_dir, 'slm1_bessel.npz'))
        fig, ax = mask.plot()
        fig.savefig(os.path.join(output_dir, 'slm1_bessel.png'))
        mask.crop(slm1_borders)
        fig, ax = mask.plot()
        fig.savefig(os.path.join(output_dir, 'slm1_bessel-cropped.png'))

    # save_slm1_bessel()

    max_distance = 400
    dz = 2
    relevant_borders = Borders(170, 81, 214, 293)

    zs = np.arange(0, max_distance, dz)

    def save_slm2_masks():
        for z in zs:
            mask_name = f'slm2_prop={int(z)}.npz'
            mask = lcosphasemask.load(os.path.join(results_dir, mask_name))
            fig, ax = mask.plot()
            fig.savefig(os.path.join(output_dir, f'slm2_prop={int(z)}.png'))
            plt.close(fig)
            mask.crop(slm2_borders)
            fig, ax = mask.plot()
            fig.savefig(os.path.join(output_dir, f'slm2_prop={int(z)}-cropped.png'))
            plt.close(fig)

    # save_slm2_masks()

    def save_images():
        image_dir = os.path.join(output_dir, 'images')
        if not os.path.exists(image_dir):
            os.mkdir(image_dir)
        for z in zs:
            image_name = f'z={int(z)}.npz'
            image = np.load(os.path.join(results_dir, image_name))['image']
            fig, ax = plt.subplots()
            im = ax.imshow(image)
            ax.set_title(f'z={int(z)}')
            fig.colorbar(im, ax=ax)
            fig.savefig(os.path.join(image_dir, f'z={int(z)}.png'))
            plt.close(fig)

    # save_images()

    def show_example_image():
        image = np.load(os.path.join(results_dir, 'z=0.npz'))['image']
        fig, ax = plt.subplots()
        im = ax.imshow(image)
        fig.colorbar(im, ax=ax)
        plt.show()

    # show_example_image()

    def show_propagation():
        propagation = np.zeros((len(zs), relevant_borders.height))
        for i, z in enumerate(zs):
            image_name = f'z={int(z)}.npz'
            image = np.load(os.path.join(results_dir, image_name))['image']
            relevant = image[relevant_borders.min_y:relevant_borders.max_y,
                       relevant_borders.min_x:relevant_borders.max_x]
            averaged = np.mean(relevant, axis=1)
            propagation[i, :] = averaged
        fig, ax = plt.subplots()
        ax.set_title('light propagation')
        ax.set_xlabel('pixels')
        ax.set_ylabel('propagation (mm)')
        im = ax.imshow(propagation, origin='lower', aspect='auto',
                       extent=(relevant_borders.min_x, relevant_borders.max_x, zs[0], zs[-1] + dz))
        fig.colorbar(im, ax=ax)
        fig.savefig(os.path.join(output_dir, 'propagation.png'))
        plt.show()

    show_propagation()

    """
    expression = r'^slm2_prop=(\d+)\.npz$'
    for basename in os.listdir('/media/Windows/Users/Alon/Documents/Uni/Amirim/Results/2020_10_08_01_06_29')
        match =re.match(expression, basename)
        if not match:
            continue
        z = match.group(1)
        mask = lcosphasemask.load(os.path.join(results_dir, basename))
        fig, ax = mask.plot()
        fig.savefig(os.path.join(output_dir, 'slm1_bessel.png'))
        mask.crop(slm1_borders)
        fig, ax = mask.plot()
        fig.savefig(os.path.join(output_dir, 'slm1_bessel-cropped.png'))
    """


if __name__ == '__main__':
    analyze()
