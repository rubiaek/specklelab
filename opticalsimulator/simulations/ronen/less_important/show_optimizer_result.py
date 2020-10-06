import matplotlib.pyplot as plt
from opticalsimulator.results import OptimizerResult

import os
import sys

path = sys.argv[1]
name = os.path.basename(path)

r = OptimizerResult()
r.loadfrom(path)
r.show()
plt.show()
