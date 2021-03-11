import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from opticallab.opticalsimulator import show_phase_mask

import matplotlib as mpl
mpl.use('QT5Agg')

path = sys.argv[1]
name = os.path.basename(path)
A = np.load(path)['diffuser']

show_phase_mask(A, title=name)

plt.show()
