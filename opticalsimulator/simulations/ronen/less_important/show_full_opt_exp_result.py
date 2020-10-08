import matplotlib.pyplot as plt
from opticalsimulator.results import FullOptimizerExperimentResult

import os
import sys

path = sys.argv[1]
name = os.path.basename(path)

r = FullOptimizerExperimentResult()
r.loadfrom(path)
r.show()
plt.show()
