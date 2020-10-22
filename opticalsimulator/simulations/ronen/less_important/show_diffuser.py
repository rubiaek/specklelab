import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from opticalsimulator.results import show_diffuser

import matplotlib as mpl
mpl.use('QT5Agg')

path = sys.argv[1]
name = os.path.basename(path)
A = np.load(path)['diffuser']

show_diffuser(A, title=name)

plt.show()
