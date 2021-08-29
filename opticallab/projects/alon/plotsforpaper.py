import os

import matplotlib
import matplotlib.axes
from matplotlib import pyplot as plt

from opticallab.projects.alon.randomwalks import analyzewalkinlab2, analyzephotonswalk


import os
os.chdir(r'/media/Windows/Users/Alon/Documents/Uni/Amirim/Results')


def plot_blue():
    fig, axes = plt.subplots(2)
    ax = axes[0]

    path = 'Blue/2020-10-14_23-10-44'

    analyzewalkinlab2.results_base_dir = os.getcwd()

    relevant_borders = analyzewalkinlab2.Borders(243, 55, 252, 293)
    # relevant_borders = analyzewalkinlab2.Borders(329, 21, 343, 506)
    analyzer = analyzewalkinlab2.Analyzer(path, 100, 0.25, bessel_alpha=75, bessel_sigma=0.4,
                                          relevant_borders=relevant_borders, z0=6.5)
    analyzer.plot_propagation(axes[0])
    analyzer.plot_theoretical(axes[1])

    ax: matplotlib.axes.Axes = axes[1]
    ax.set_title('simulation')

    axes[0].set_ylabel('z [mm]')
    axes[1].set_ylabel('z [mm]')

    axes[0].set_xlabel('x [mm]')
    axes[1].set_xlabel('x [mm]')

    axes[0].label_outer()
    axes[1].label_outer()

    axes[0].set_title('')
    axes[1].set_title('')

    # analyzer.fit_to_bessel(z=0)
    # analyzer.show_relevant_area(z=0)
    # analyzer.show_example_image(z=6.5)
    # analyzer.save_images()
    # analyzer.save_slm2_masks()
    # analyzer.save_slm1_bessel()
    fig.savefig('Figures/blue.png')
    plt.show()


def plot_red():
    paths = ['2020-11-13_03-22-42', '2020-11-14_17-06-37', '2020-11-13_16-28-30', '2020-11-13_23-23-51',
             '2020-11-14_02-35-45',
             '2020-11-14_13-00-39']
    distances = [0, 85, 162.5, 205, 265, 350]
    output_dir = os.path.join(os.getcwd(), 'ForPaper/Figures')

    integration_time = 120

    light_baseline = 0.06 * integration_time
    analyzer = analyzephotonswalk.Analyzer(paths, distances, 430, output_dir, 80, 0.025, bessel_alpha=30,
                                           bessel_sigma=0.6,
                                           light_baseline=light_baseline)

    fig, axes = plt.subplots(2)
    analyzer.plot_propagation(axes[0])
    analyzer.plot_theoretical(axes[1], fix_to_red=True, additional_prop=40)

    axes[0].set_ylabel('z [mm]')
    axes[1].set_ylabel('z [mm]')

    axes[0].set_xlabel('x [mm]')
    axes[1].set_xlabel('x [mm]')

    axes[0].label_outer()
    axes[1].label_outer()

    axes[0].set_title('')
    axes[1].set_title('')

    fig.savefig('ForPaper/Figures/red.png')

    plt.show()


def main():
    matplotlib.rc('font', size=16)
    # plot_blue()
    plot_red()


if __name__ == '__main__':
    main()
