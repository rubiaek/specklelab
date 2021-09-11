import os

import matplotlib
import matplotlib.axes
from matplotlib import pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from opticallab.projects.alon.randomwalks import analyzewalkinlab2, analyzephotonswalk
from projects.alon.randomwalks import analyzephotonswalk3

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

    _set_labels(axes)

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

    _set_labels(axes)

    in_axis = _create_singles_axis(axes[0])
    analyzer.plot_single_counts(in_axis)

    print(f'mean of singles {analyzer.singles.mean()}, mean of coincidence {analyzer.scan.mean()}')

    fig.savefig('ForPaper/Figures/Fig-red.png')

    plt.show()


def _create_singles_axis(ax)->matplotlib.axes.Axes:
    in_axis: matplotlib.axes.Axes = inset_axes(ax, width="25%", height="25%", loc="lower right", borderpad=0)
    in_axis.tick_params(labelleft=False, left=False, labelbottom=False, bottom=False)
    in_axis.set_title("singles", color="w")
    return in_axis


def _set_labels(axes):
    axes[0].set_ylabel('z [mm]')
    axes[1].set_ylabel('z [mm]')

    axes[0].set_xlabel('x [mm]')
    axes[1].set_xlabel('x [mm]')

    axes[0].label_outer()
    axes[1].label_outer()

    axes[0].set_title('')
    axes[1].set_title('')


def plot_red_with_prop_old():
    # TODO: We need a better measurement
    path = "Bessel3/bessel_with_prop.scan"
    # path = "Bessel4_2021-08-21_00-12-09__bessel4/bessel_with_prop.scan"
    analyzer = analyzephotonswalk3.Analyzer(path, 0.3, y0=11.4675)

    fig, axes = plt.subplots(2)
    analyzer.plot_propagation(axes[0])
    analyzer.plot_theoretical(axes[1])

    _set_labels(axes)

    in_axis = _create_singles_axis(axes[0])
    analyzer.plot_single_counts(in_axis)

    # print(f'mean of singles {analyzer.singles.mean()}, mean of coincidence {analyzer.scan.mean()}')

    fig.savefig('ForPaper/Figures/Fig-red-with-prop.png')

    plt.show()


def main():
    matplotlib.rc('font', size=16)
    # plot_blue()
    plot_red()
    # plot_red_with_prop_old()


if __name__ == '__main__':
    main()
