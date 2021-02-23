import matplotlib.pyplot as plt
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


def fig3():
    r = FullOptimizerExperimentResult()
    r.loadfrom(FIG3_DATA_PATH)
    fig = r.show_fig3(fig4=False)
    plt.show()

    fig.savefig(FIG3_OUT_PATH)


def fig4():
    r = FullOptimizerExperimentResult()
    r.loadfrom(FIG4_DATA_PATH)
    fig = r.show_fig3(fig4=True)
    plt.show()

    fig.savefig(FIG4_OUT_PATH)


def fig5():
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


if __name__ == "__main__":
    # fig3()
    # fig4()
    # fig5()
    fig6()
