import matplotlib.pyplot as plt
from opticallab.opticalsimulator import DynamicDiffuserResult

import os
import sys

import matplotlib as mpl
mpl.use('QT5Agg')

path = sys.argv[1]
name = os.path.basename(path)

ddr = DynamicDiffuserResult()
ddr.loadfrom(path)
ddr.show()
plt.show()
