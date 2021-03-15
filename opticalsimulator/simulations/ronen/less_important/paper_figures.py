import matplotlib.pyplot as plt
import numpy as np

from opticalsimulator import RealSLMDevice
from opticalsimulator.results import FullOptimizerExperimentResult, DynamicDiffuserResult

import matplotlib as mpl


mpl.use('QT5Agg')

FIG3_DATA_PATH = r"C:\ronen\HUJI\Amirim\Paper\Data For Figures\fig3_data.foe"
FIG3_OUT_PATH = r"C:\ronen\HUJI\Amirim\Paper\Lyx Figures\Figure 3 - Speckle pattern.png"

FIG4_DATA_PATH = r"C:\ronen\HUJI\Amirim\Paper\Data For Figures\fig4_data.foe"
FIG4_OUT_PATH = r"C:\ronen\HUJI\Amirim\Paper\Lyx Figures\Figure 4 - Optimization works.png"

FIG5_DATA_PATH = r"C:\ronen\HUJI\Amirim\Paper\Data For Figures\fig4_data.foe"  # Same data as fig4
FIG5_OUT_PATH = r"C:\ronen\HUJI\Amirim\Paper\Lyx Figures\Figure 5 - Second mode.png"

FIG6_DATA_PATH = r"C:\ronen\HUJI\Amirim\Paper\Data For Figures\fig6_data.ddr"
FIG6_OUT_PATH = r"C:\ronen\HUJI\Amirim\Paper\Lyx Figures\Figure 6 - Moving Atmosphere.png"

FIG2_DATA1_PATH = r"C:\ronen\HUJI\Amirim\Paper\Data For Figures\fig2_data1.diffuser"
FIG2_DATA2_PATH = r"C:\ronen\HUJI\Amirim\Paper\Data For Figures\fig2_data2.diffuser"
FIG2_OUT_PATH = r"C:\ronen\HUJI\Amirim\Paper\Lyx Figures\Figure 22 - Diffuser phase masks.png"


def fig3():
    plt.rcParams["figure.figsize"] = (6, 3.8)
    r = FullOptimizerExperimentResult()
    r.loadfrom(FIG3_DATA_PATH)
    fig = r.show_fig3(fig4=False)
    plt.show()

    fig.savefig(FIG3_OUT_PATH)


def fig4():
    plt.rcParams["figure.figsize"] = (6, 6)
    r = FullOptimizerExperimentResult()
    r.loadfrom(FIG4_DATA_PATH)
    fig = r.show_fig3(fig4=True)
    plt.show()

    fig.savefig(FIG4_OUT_PATH)


def fig5():
    plt.rcParams["figure.figsize"] = (6.75, 2.1)
    r = FullOptimizerExperimentResult()
    r.loadfrom(FIG5_DATA_PATH)
    fig = r.show_fig5()
    plt.show()

    fig.savefig(FIG5_OUT_PATH)


def fig6():
    plt.rcParams.update({'font.size': 14})
    plt.rcParams["figure.figsize"] = (9, 5)

    ddr = DynamicDiffuserResult()
    ddr.loadfrom(FIG6_DATA_PATH)
    fig, ax = ddr.show_fig6(conv_rect=True)
    plt.show()

    fig.savefig(FIG6_OUT_PATH)


def create_fig2_data():
    mpl.use('TKAgg')

    slm = RealSLMDevice(10)
    slm.set_diffuser2(1.5e3)
    slm.save_diffuser(slm.phase_grid, FIG2_DATA1_PATH)
    slm.set_kolmogorov(1e-15)
    slm.save_diffuser(slm.phase_grid, FIG2_DATA2_PATH)


def fig2():
    plt.rcParams.update({'font.size': 14})
    plt.rcParams["figure.figsize"] = (8, 2.5)

    fig, axes = plt.subplots(1, 2, constrained_layout=True)
    A1 = np.load(FIG2_DATA1_PATH)['diffuser']
    A2 = np.load(FIG2_DATA2_PATH)['diffuser']

    im1 = axes[0].imshow(A1, cmap='gray')
    im2 = axes[1].imshow(A2, cmap='gray')
    cb1 = fig.colorbar(im1, ax=axes[0])
    cb2 = fig.colorbar(im2, ax=axes[1])
    cb1.set_label("Phase (Rad)")
    cb2.set_label("Phase (Rad)")
    axes[0].set_title('(A) Gaussian')
    axes[1].set_title('(B) Kolmogorov')

    axes[0].get_xaxis().set_visible(False)
    axes[0].get_yaxis().set_visible(False)
    axes[1].get_xaxis().set_visible(False)
    axes[1].get_yaxis().set_visible(False)

    fig.show()

    plt.show()
    fig.savefig(FIG2_OUT_PATH)


if __name__ == "__main__":
    # fig3()
    # fig4()
    # fig5()
    # fig6()
    # create_fig2_data()
    fig2()
